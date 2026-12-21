#!/usr/bin/env python
"""Train one isolated Experiment 9B cell; checkpoint at completed epochs only."""
import argparse
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader
from galaxylens.labels import CLASS_NAMES
from galaxylens.metrics import summarize_predictions
from galaxylens.model import ARCHITECTURES, load_checkpoint, efficientnet_weights_path
from galaxylens.transforms import build_transform
try:
    from scripts.experiment9b_data import EpochSampler, IndexedCacheImages, SeededImages
    from scripts.train_experiment8 import peak_process_memory
except ModuleNotFoundError:
    from experiment9b_data import EpochSampler, IndexedCacheImages, SeededImages
    from train_experiment8 import peak_process_memory


def config_for(architecture, seed, quality):
    config = {'protocol':'experiment9b-v1','architecture':architecture,'seed':seed,'quality_augmentation':quality,
            'splits':'data/splits/split_seed42.json','data':'data/raw/Galaxy10_DECals.h5', 'batch_size':32,
            'epochs':12,'patience':4,'lr':0.0003,'weight_decay':0.0001,'pretrained':True,'optimizer':'AdamW',
            'mixed_precision':False,'workers':4,'persistent_workers':True,'prefetch_factor':2,'pin_memory':True,
            'non_blocking':True,'sampler':'sha256(seed,epoch,shuffle)-randperm-v1',
            'augmentation_rng':'sha256(seed,epoch,global-index,augmentation)-v1',
            'normalization':{'mean':[.485,.456,.406],'std':[.229,.224,.225]},'image_size':224,
            'selection':'validation macro F1','quality_policy_sha256':'addb7702774b67b3dcd1b5c3f55742a71e92886a2fe469acdeab83f36ab00a92',
            'python':platform.python_version(),'torch':str(torch.__version__),'torchvision':str(torchvision.__version__)}
    if architecture == 'torchvision_efficientnet_b0':
        path = efficientnet_weights_path()
        config.update(protocol='experiment11-v1', initialization='EfficientNet_B0_Weights.IMAGENET1K_V1',
                      initialization_sha256=digest(path) if path.is_file() else None,
                      preprocessing='experiment9b resize 224 bilinear; no center crop')
    return config


def digest(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def accumulate_loss(total, loss, size):
    return total + loss.detach().to(torch.float64)*size


def inspect_cell(report, checkpoints, expected):
    report, checkpoints = Path(report), Path(checkpoints)
    cfg, summary = report/'config.json', report/'summary.json'
    if cfg.exists() and json.loads(cfg.read_text(encoding='utf-8')) != expected:
        raise ValueError(f'Incompatible configuration: {cfg}')
    if not summary.exists():
        if list(report.glob('epoch_*.json')) or list(checkpoints.glob('epoch_*.pt')):
            raise RuntimeError(f'Ambiguous partial run: {report}')
        return {'action':'new' if not cfg.exists() else 'resume-empty'}
    if not cfg.exists(): raise RuntimeError('Summary without configuration')
    data = json.loads(summary.read_text(encoding='utf-8')); history=data['history']; count=data['completed_epochs']
    if count != len(history) or not 1 <= count <= 12 or [r['epoch'] for r in history] != list(range(1,count+1)):
        raise ValueError('Invalid epoch history')
    best=-1.; stale=0; best_epoch=None
    for row in history:
        epoch=row['epoch']; record=json.loads((report/f'epoch_{epoch:02}.json').read_text(encoding='utf-8'))
        path=checkpoints/f'epoch_{epoch:02}.pt'
        if row != record['row'] or Path(record['checkpoint']).resolve()!=path.resolve() or not path.is_file() or digest(path)!=record['sha256']:
            raise ValueError(f'Checkpoint or epoch record mismatch: {path}')
        if row['macro_f1']>best: best,stale,best_epoch=row['macro_f1'],0,epoch
        else: stale+=1
        if stale>=4 and epoch != count: raise ValueError('History continued past early stopping')
    for p in list(report.glob('epoch_*.json'))+list(checkpoints.glob('epoch_*.pt')):
        if int(p.stem.split('_')[-1])>count: raise RuntimeError(f'Orphaned output: {p}')
    selected=checkpoints/f'epoch_{best_epoch:02}.pt'
    if data['best_validation_macro_f1'] != best or Path(data['best_checkpoint']).resolve()!=selected.resolve():
        raise ValueError('Best checkpoint mismatch')
    return {'action':'complete' if count==12 or stale>=4 else 'resume', 'completed_epochs':count,
            'latest':str(checkpoints/f'epoch_{count:02}.pt'),'selected':str(selected),
            'selected_sha256':digest(selected),'best_epoch':best_epoch}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--architecture',required=True,choices=['torchvision_resnet18','spatial_region_resnet18','torchvision_efficientnet_b0'])
    p.add_argument('--seed',required=True,type=int,choices=[42,43,44]);p.add_argument('--quality',action='store_true')
    p.add_argument('--report',required=True);p.add_argument('--checkpoints',required=True);args=p.parse_args()
    cfg=config_for(args.architecture,args.seed,args.quality);report=Path(args.report); ckdir=Path(args.checkpoints)
    plan=inspect_cell(report,ckdir,cfg)
    if plan['action']=='complete': print('Already complete:',report,flush=True);return
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.set_num_threads(4)
    split=json.loads(Path(cfg['splits']).read_text(encoding='utf-8'))['indices']
    base=IndexedCacheImages(split['train'])
    train=SeededImages(base,split['train'],args.seed,args.quality); sampler=EpochSampler(len(train),args.seed)
    # A dedicated generator prevents worker initialization from consuming model RNG.
    loader=DataLoader(train,batch_size=32,sampler=sampler,num_workers=cfg['workers'],persistent_workers=True,prefetch_factor=2,
                      pin_memory=True,generator=torch.Generator().manual_seed(args.seed))
    val=IndexedCacheImages(split['validation'],build_transform(training=False))
    val_loader=DataLoader(val,batch_size=32,shuffle=False,num_workers=0,pin_memory=True)
    model=ARCHITECTURES[args.architecture](pretrained=True).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    history=[];best=-1.;best_path=None;stale=0;first=1
    if plan['action']=='resume':
        model,saved=load_checkpoint(plan['latest'],torch.device('cuda'))
        if saved.get('training_config')!=cfg or saved.get('sampler_protocol')!=cfg['sampler']: raise ValueError('Resume configuration mismatch')
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']);optimizer.load_state_dict(saved['optimizer_state_dict'])
        torch.set_rng_state(saved['rng_torch'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in saved['rng_cuda']])
        random.setstate(saved['rng_python']);ns=saved['rng_numpy'];np.random.set_state((ns[0],np.asarray(ns[1],dtype=np.uint32),ns[2],ns[3],ns[4]))
        history=saved['history'];best=saved['best_validation_macro_f1'];best_path=saved['best_checkpoint'];stale=saved['stale'];first=saved['epoch']+1
    report.mkdir(parents=True,exist_ok=True);ckdir.mkdir(parents=True,exist_ok=True)
    if not (report/'config.json').exists():
        with (report/'config.json').open('x',encoding='utf-8') as f: json.dump(cfg,f,indent=2)
    for epoch in range(first,13):
        sampler.epoch=epoch;model.train();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        total=torch.zeros((),device='cuda',dtype=torch.float64);seen=0
        for x,y in loader:
            x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(x),y);loss.backward();optimizer.step()
            total=accumulate_loss(total,loss,len(y));seen+=len(y)
        train_loss=total.item()/seen;train_time=time.perf_counter()-start
        model.eval();start=time.perf_counter();ys=[];pred=[];vl=0.
        with torch.no_grad():
            for x,y in val_loader:
                x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);logits=model(x)
                vl+=torch.nn.functional.cross_entropy(logits,y).item()*len(y)
                ys.extend(y.cpu().tolist());pred.extend(logits.argmax(1).cpu().tolist())
        torch.cuda.synchronize();val_time=time.perf_counter()-start;metrics=summarize_predictions(ys,pred,CLASS_NAMES)
        row={'epoch':epoch,'train_loss':train_loss,'val_loss':vl/len(ys),'accuracy':metrics['accuracy'],
             'macro_f1':metrics['macro_f1'],'weighted_f1':metrics['classification_report']['weighted avg']['f1-score'],
             'train_seconds':train_time,'val_seconds':val_time,'train_images_per_second':seen/train_time,
             'val_images_per_second':len(ys)/val_time,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
             'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'peak_process_working_set_bytes':peak_process_memory()}
        history.append(row);print(json.dumps(row),flush=True);path=ckdir/f'epoch_{epoch:02}.pt'
        if path.exists() or (report/f'epoch_{epoch:02}.json').exists(): raise FileExistsError(path)
        if row['macro_f1']>best:best,best_path,stale=row['macro_f1'],str(path),0
        else:stale+=1
        ns=np.random.get_state();payload={'model_state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),
          'architecture':args.architecture,'class_names':list(CLASS_NAMES),'num_classes':len(CLASS_NAMES),
          'training_config':cfg,'sampler_protocol':cfg['sampler'],'epoch':epoch,'best_validation_macro_f1':best,
          'best_checkpoint':best_path,'stale':stale,'history':history,'rng_torch':torch.get_rng_state(),
          'rng_cuda':torch.cuda.get_rng_state_all(),'rng_python':random.getstate(),
          'rng_numpy':(ns[0],ns[1].tolist(),ns[2],ns[3],ns[4])}
        with path.open('xb') as f: torch.save(payload,f)
        record={'row':row,'metrics':metrics,'checkpoint':str(path),'sha256':digest(path)}
        with (report/f'epoch_{epoch:02}.json').open('x',encoding='utf-8') as f:json.dump(record,f,indent=2)
        summary={'history':history,'best_validation_macro_f1':best,'best_checkpoint':best_path,
                 'parameter_count':sum(p.numel() for p in model.parameters()),'completed_epochs':epoch}
        (report/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        if stale>=4:break


if __name__=='__main__':main()
