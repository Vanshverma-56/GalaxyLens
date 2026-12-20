#!/usr/bin/env python
"""Train the matched Experiment 8 models without accessing test examples."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
import random
import time
import ctypes
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from galaxylens.data import Galaxy10H5Dataset
from galaxylens.labels import CLASS_NAMES
from galaxylens.metrics import summarize_predictions
from galaxylens.model import ARCHITECTURES
from galaxylens.transforms import QualityAugment, build_transform


def peak_process_memory():
    """Return the Windows process peak working set, when available."""
    if platform.system() != 'Windows': return None
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
             'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
             'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    counters = Counters(); counters.cb = ctypes.sizeof(counters)
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = ctypes.c_void_p
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong)
    if get_memory(get_process(), ctypes.byref(counters), counters.cb):
        return counters.PeakWorkingSetSize
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--architecture', required=True, choices=['torchvision_resnet18', 'global_control_resnet18', 'spatial_region_resnet18'])
    parser.add_argument('--run-dir', required=True, help='New per-model report directory')
    parser.add_argument('--checkpoint-dir', required=True, help='New per-model checkpoint directory')
    parser.add_argument('--splits', default='data/splits/split_seed42.json')
    parser.add_argument('--data', default='data/raw/Galaxy10_DECals.h5')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--weight-decay', type=float, default=0.0001)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--benchmark-samples', type=int, default=256)
    parser.add_argument('--resume', default=None, help='Epoch checkpoint produced by this script')
    parser.add_argument('--resume-empty', action='store_true', help='Restart an interrupted run only if it has no checkpoints or epoch reports')
    parser.add_argument('--quality-augmentation', action='store_true', help='Enable the historical quality policy for training only')
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    device = torch.device('cuda')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required for this experiment')
    splits = json.loads(Path(args.splits).read_text(encoding='utf-8'))['indices']
    train_ids = splits['train'][:args.benchmark_samples] if args.benchmark else splits['train']
    # Feasibility measurements use training rows only, even for evaluation-mode timing.
    val_ids = splits['train'][:args.benchmark_samples] if args.benchmark else splits['validation']
    train = Galaxy10H5Dataset(args.data, train_ids, build_transform(training=True, quality_augmentation=args.quality_augmentation))
    val = Galaxy10H5Dataset(args.data, val_ids, build_transform(training=False))
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, generator=generator)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    model = ARCHITECTURES[args.architecture](pretrained=True).to(device)
    if args.architecture != 'torchvision_resnet18' and not args.resume:
        # Recreate the baseline's post-initialization CPU RNG state so that
        # architecture-specific parameter initialization does not change flips.
        torch.set_rng_state(torch.Generator().manual_seed(args.seed).get_state())
        reference = ARCHITECTURES['torchvision_resnet18'](pretrained=True)
        del reference
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    report_dir, checkpoint_dir = Path(args.run_dir), Path(args.checkpoint_dir)
    history, best, best_path, stale, first_epoch = [], -1.0, None, 0, 1
    if args.resume:
        from galaxylens.model import load_checkpoint
        model, saved = load_checkpoint(args.resume, device)
        if saved['architecture'] != args.architecture: raise ValueError('Resume architecture mismatch')
        expected = saved['training_config']
        if expected.get('quality_augmentation', False) != args.quality_augmentation:
            raise ValueError('Resume quality augmentation mismatch')
        if args.quality_augmentation and expected.get('quality_policy_sha256') != hashlib.sha256(inspect.getsource(QualityAugment).encode()).hexdigest():
            raise ValueError('Resume quality policy mismatch')
        for key in ('splits', 'data', 'batch_size', 'seed', 'lr', 'weight_decay', 'patience', 'epochs'):
            if expected[key] != getattr(args, key): raise ValueError(f'Resume configuration mismatch: {key}')
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        torch.set_rng_state(saved['rng_torch'].cpu()); torch.cuda.set_rng_state_all([state.cpu() for state in saved['rng_cuda']])
        random.setstate(saved['rng_python']); generator.set_state(saved['rng_generator'].cpu())
        ns = saved['rng_numpy']; np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
        history, best, best_path, stale = saved['history'], saved['best_validation_macro_f1'], saved['best_checkpoint'], saved['stale']
        first_epoch = saved['epoch'] + 1
    elif not args.benchmark:
        if report_dir.exists() or checkpoint_dir.exists():
            if not args.resume_empty: raise FileExistsError('Experiment directories already exist; use --resume or --resume-empty')
            if (report_dir/'summary.json').exists() or list(report_dir.glob('epoch_*.json')) or list(checkpoint_dir.glob('epoch_*.pt')):
                raise FileExistsError('Cannot restart: checkpoint or epoch output already exists')
            prior_config = report_dir/'config.json'
            if prior_config.exists():
                prior = json.loads(prior_config.read_text(encoding='utf-8'))
                if prior.get('quality_augmentation', False) != args.quality_augmentation:
                    raise ValueError('Existing quality augmentation mismatch')
                for key in ('architecture', 'splits', 'data', 'batch_size', 'seed', 'lr', 'weight_decay', 'patience', 'epochs'):
                    if prior[key] != getattr(args, key): raise ValueError(f'Existing configuration mismatch: {key}')
        report_dir.mkdir(parents=True, exist_ok=True); checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config.update({'pretrained': True, 'optimizer': 'AdamW', 'mixed_precision': False, 'workers': 0,
                   'normalization': {'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]},
                   'image_size': 224, 'augmentation': 'random horizontal and vertical flips',
                   'augmentation_rng_alignment': 'baseline post-initialization CPU RNG state',
                   'selection': 'validation macro F1', 'device': torch.cuda.get_device_name(),
                   'python': platform.python_version(), 'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__)})
    if args.quality_augmentation:
        config['quality_policy_sha256'] = hashlib.sha256(inspect.getsource(QualityAugment).encode()).hexdigest()
    if not args.benchmark and not args.resume and not (report_dir / 'config.json').exists():
        (report_dir / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    for epoch in range(first_epoch, args.epochs + 1):
        torch.cuda.reset_peak_memory_stats(); start = time.perf_counter(); model.train(); total = 0.; seen = 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True); loss = loss_fn(model(x), y); loss.backward(); optimizer.step()
            total += loss.item() * len(y); seen += len(y)
        torch.cuda.synchronize(); train_time = time.perf_counter() - start
        start = time.perf_counter(); model.eval(); ys=[]; pred=[]; val_loss=0.
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                logits=model(x); val_loss += loss_fn(logits, y).item()*len(y)
                ys.extend(y.cpu().tolist()); pred.extend(logits.argmax(1).cpu().tolist())
        torch.cuda.synchronize(); val_time=time.perf_counter()-start
        metrics=summarize_predictions(ys,pred,CLASS_NAMES)
        row={'epoch':epoch,'train_loss':total/seen,'val_loss':val_loss/len(ys),'accuracy':metrics['accuracy'],
             'macro_f1':metrics['macro_f1'],'weighted_f1':metrics['classification_report']['weighted avg']['f1-score'],
             'train_seconds':train_time,'val_seconds':val_time,'train_images_per_second':seen/train_time,
             'val_images_per_second':len(ys)/val_time,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
             'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'peak_process_working_set_bytes':peak_process_memory()}
        history.append(row); print(json.dumps(row), flush=True)
        if args.benchmark:
            print(json.dumps({'estimated_epoch_seconds':train_time*14188/seen+val_time*1774/len(ys), 'parameter_count':sum(p.numel() for p in model.parameters())}), flush=True)
            return
        ckpt_path = checkpoint_dir / f'epoch_{epoch:02d}.pt'
        if ckpt_path.exists(): raise FileExistsError(f'Refusing to overwrite checkpoint {ckpt_path}')
        if metrics['macro_f1'] > best: best, best_path, stale = metrics['macro_f1'], str(ckpt_path), 0
        else: stale += 1
        ns=np.random.get_state()
        payload={'model_state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),
                 'architecture':args.architecture,'class_names':list(CLASS_NAMES),'num_classes':len(CLASS_NAMES),
                 'image_size':224,'normalization':config['normalization'],'training_config':config,'epoch':epoch,
                 'best_validation_macro_f1':best,'best_checkpoint':best_path,'stale':stale,'history':history,
                 'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'rng_python':random.getstate(),
                 'rng_generator':generator.get_state(),'rng_numpy':(ns[0],ns[1].tolist(),ns[2],ns[3],ns[4])}
        torch.save(payload, ckpt_path)
        sha=hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        (report_dir / f'epoch_{epoch:02d}.json').write_text(json.dumps({'row':row,'metrics':metrics,'checkpoint':str(ckpt_path),'sha256':sha},indent=2),encoding='utf-8')
        (report_dir / 'summary.json').write_text(json.dumps({'history':history,'best_validation_macro_f1':best,'best_checkpoint':best_path,'parameter_count':sum(p.numel() for p in model.parameters()),'completed_epochs':epoch},indent=2),encoding='utf-8')
        if stale >= args.patience: break


if __name__ == '__main__':
    main()
