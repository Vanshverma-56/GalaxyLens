#!/usr/bin/env python
"""Experiment 11: offline preflight, short opt-in feasibility, or one matched pilot."""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.models import EfficientNet_B0_Weights
from galaxylens.model import build_efficientnet_b0, efficientnet_weights_path
from galaxylens.transforms import QualityAugment
try:
    from scripts import experiment9b_train as train
    from scripts.experiment9b_data import EpochSampler, IndexedCacheImages, SeededImages
except ModuleNotFoundError:
    import experiment9b_train as train
    from experiment9b_data import EpochSampler, IndexedCacheImages, SeededImages

ARCH = 'torchvision_efficientnet_b0'
REPORT = Path('reports/experiments/experiment11/seed_42/quality_augmented')
CHECKPOINTS = Path('artifacts/checkpoints/experiment11/seed_42/quality_augmented')
SPLIT_SHA = '050566a52760d19d8656d5f78244a7d6b8293ac00ab2412e78089050a982e5e5'
DATASET_SHA = '19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571'
POLICY_SHA = 'addb7702774b67b3dcd1b5c3f55742a71e92886a2fe469acdeab83f36ab00a92'


def preflight(require_weights=False):
    split = Path('data/splits/split_seed42.json')
    if train.digest(split) != SPLIT_SHA:
        raise ValueError('Frozen split checksum mismatch')
    indices = json.loads(split.read_text(encoding='utf-8'))['indices']
    if len(indices['train']) != 14188 or len(indices['validation']) != 1774:
        raise ValueError('Unexpected train/validation split sizes')
    if len(set(indices['train'])) != 14188 or len(set(indices['validation'])) != 1774 or set(indices['train']) & set(indices['validation']):
        raise ValueError('Invalid train/validation split IDs')
    if hashlib.sha256(inspect.getsource(QualityAugment).encode()).hexdigest() != POLICY_SHA:
        raise ValueError('Quality augmentation policy differs from Experiment 9B')
    meta = json.loads(Path('data/cache/cache_complete.json').read_text(encoding='utf-8-sig'))
    if not meta.get('complete') or str(meta.get('source_sha256', '')).lower() != DATASET_SHA:
        raise ValueError('Dataset cache metadata mismatch')
    for path, shape in [('data/cache/galaxy10_images.npy', (17736, 256, 256, 3)), ('data/cache/galaxy10_labels.npy', (17736,))]:
        a = np.load(path, mmap_mode='r', allow_pickle=False)
        if a.shape != shape or a.dtype != np.uint8:
            raise ValueError(f'Invalid cache header: {path}')
        del a
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    path = efficientnet_weights_path()
    weight_hash = train.digest(path) if path.is_file() else None
    if weight_hash and not weight_hash.startswith('7f5810bc'):
        raise ValueError('Cached EfficientNet-B0 weights failed official filename hash check')
    if require_weights and weight_hash is None:
        raise FileNotFoundError(f'Official pretrained weights are missing: {path}; download is not automatic')
    cfg = train.config_for(ARCH, 42, True)
    state = train.inspect_cell(REPORT, CHECKPOINTS, cfg)
    return {'train_indices': indices['train'], 'weights_path': str(path), 'weights_sha256': weight_hash,
            'weights_url': EfficientNet_B0_Weights.IMAGENET1K_V1.url, 'state': state,
            'gpu': torch.cuda.get_device_name(0), 'config': cfg}


def feasibility(plan):
    """Four warmup and 24 timed batches; training split only, no production outputs."""
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.set_num_threads(4)
    ids = plan['train_indices']; ds = SeededImages(IndexedCacheImages(ids), ids, 42, True)
    loader = DataLoader(ds, batch_size=32, sampler=EpochSampler(len(ds), 42), num_workers=4,
                        persistent_workers=True, prefetch_factor=2, pin_memory=True,
                        generator=torch.Generator().manual_seed(42))
    model = build_efficientnet_b0(pretrained=True).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    spec = importlib.util.spec_from_file_location('e9b_resource_sampler', Path('reports/experiments/experiment9b/benchmark_evidence/galaxylens_e9_feasibility.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    sampler = module.Sampler(); sampler.start()
    try:
        t = time.perf_counter(); iterator = iter(loader); first = next(iterator); startup = time.perf_counter()-t
        sampler.pids = [os.getpid()] + [w.pid for w in iterator._workers]
        def step(batch):
            x,y = batch; x=x.cuda(non_blocking=True); y=y.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True); loss=torch.nn.functional.cross_entropy(model(x),y)
            loss.backward(); optimizer.step(); return loss.detach()
        step(first)
        for _ in range(3): step(next(iterator))
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
        losses=torch.zeros((),device='cuda',dtype=torch.float64); seen=0; wait=0.
        for _ in range(24):
            t=time.perf_counter(); batch=next(iterator); wait+=time.perf_counter()-t
            n=len(batch[1]); losses += step(batch).to(torch.float64)*n; seen+=n
        torch.cuda.synchronize(); elapsed=time.perf_counter()-start
        loss=losses.item()/seen
        if not np.isfinite(loss): raise ValueError('Non-finite feasibility loss')
        result={'split':'train','architecture':ARCH,'weights_sha256':plan['weights_sha256'],
                'timestamp_utc':datetime.now(timezone.utc).isoformat(),'warmup_batches':4,'measured_batches':24,
                'measured_images':seen,'seconds':elapsed,'images_per_second':seen/elapsed,
                'estimated_training_epoch_seconds':14188/(seen/elapsed),'data_wait_seconds':wait,
                'first_batch_startup_seconds':startup,'mean_loss':loss,
                'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved()}
    finally:
        sampler.finish()
    result['resource_samples'] = sampler.samples
    result['resource_sample_format'] = ['system_used_bytes','sum_process_working_sets_bytes','system_cpu_percent','gpu_utilization_percent_and_temperature_c']
    result['peak_sampled_system_used_bytes'] = max((s[0] for s in sampler.samples), default=None)
    result['peak_sampled_process_working_sets_bytes'] = max((s[1] for s in sampler.samples), default=None)
    result['resource_note'] = 'Samples are approximate; summed process working sets can double-count shared pages. Null means unavailable.'
    output=Path('data/cache/verification/experiment11_feasibility')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True,exist_ok=False)
    with (output/'results.json').open('x',encoding='utf-8') as f: json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2),flush=True); print('FEASIBILITY COMPLETE:',output,flush=True)


def run_pilot(plan):
    if plan['state']['action'] != 'complete':
        cmd=[sys.executable,'-u','scripts/experiment9b_train.py','--architecture',ARCH,'--seed','42',
             '--quality','--report',str(REPORT),'--checkpoints',str(CHECKPOINTS)]
        subprocess.run(cmd,check=True)
    state=train.inspect_cell(REPORT,CHECKPOINTS,train.config_for(ARCH,42,True))
    if state['action']!='complete': raise RuntimeError('Pilot has not completed')
    selected=json.loads((REPORT/f"epoch_{state['best_epoch']:02}.json").read_text(encoding='utf-8'))
    historical=json.loads(Path('reports/experiments/experiment9b/factorial_results.json').read_text(encoding='utf-8'))
    comparison={'split':'validation','seed':42,'efficientnet':{'checkpoint':state['selected'],
       'sha256':state['selected_sha256'],'epoch':state['best_epoch'],'metrics':selected['metrics']},
       'controls':{name:historical['cells']['42'][name]['on'] for name in ('baseline','spatial_region')},
       'note':'One seed only; architecture, ImageNet initialization and native stochastic regularization differ. Experiment 10 is a multi-model multi-view exploratory reference, not a matched single-model control.'}
    path=REPORT/'comparison.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=comparison: raise ValueError('Existing comparison conflicts with selected checkpoint')
    else:
        with path.open('x',encoding='utf-8') as f:json.dump(comparison,f,indent=2)
    print('PILOT COMPLETE:',path,flush=True)


def main():
    parser=argparse.ArgumentParser(); group=parser.add_mutually_exclusive_group()
    group.add_argument('--plan-only',action='store_true'); group.add_argument('--feasibility',action='store_true')
    args=parser.parse_args(); plan=preflight(require_weights=not args.plan_only)
    shown={k:v for k,v in plan.items() if k!='train_indices'}
    print(json.dumps(shown,indent=2),flush=True)
    if args.plan_only:
        print('PLAN ONLY: no training, dataset inference or download.',flush=True)
    elif args.feasibility: feasibility(plan)
    else: run_pilot(plan)


if __name__=='__main__': main()
