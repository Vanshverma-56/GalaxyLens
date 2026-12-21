#!/usr/bin/env python
"""Validation-only EfficientNet multi-seed ensemble, with verified saved views."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from galaxylens.experiment10 import MODES, average_probabilities, infer_probabilities
from galaxylens.labels import CLASS_NAMES
from galaxylens.model import load_checkpoint
from galaxylens.transforms import build_transform
try:
    from scripts import experiment10 as e10
    from scripts.experiment9b_data import IndexedCacheImages
except ModuleNotFoundError:
    import experiment10 as e10
    from experiment9b_data import IndexedCacheImages

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/experiments/experiment11_multiseed_ensemble'
OLD10=ROOT/'reports/experiments/experiment10/results.json'
OLD11=ROOT/'reports/experiments/experiment11_ensemble/results.json'
COMPARISON=ROOT/'reports/experiments/experiment11_multiseed/comparison.json'
SEEDS=(42,43,44)
GROUPS={**{f'efficientnet_{s}':[f'efficientnet_{s}'] for s in SEEDS},
        'efficientnet_three':[f'efficientnet_{s}' for s in SEEDS],
        'efficientnet_srf_six':[f'efficientnet_{s}' for s in SEEDS]+[f'spatial_region_{s}' for s in SEEDS],
        'seed42_pair':['efficientnet_42','spatial_region_42']}


def saved_result(r, size, name, mode):
    if r['members'] != [name] or r['view_count'] != MODES[mode] or r['prediction_coverage'] != 1.0 or r['n_predictions'] != size:
        raise ValueError('Saved member metadata mismatch')
    p=average_probabilities([r['probabilities']])
    if p.shape!=(size,10) or not np.array_equal(p.argmax(1),r['predictions']): raise ValueError('Saved predictions mismatch')
    return p


def preflight():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    ids=e10.validation_indices(); old10=e10.read_json(OLD10); old11=e10.read_json(OLD11); comp=e10.read_json(COMPARISON)
    if comp.get('split')!='validation' or old10.get('split')!='validation' or old11.get('split')!='validation': raise ValueError('Validation split required')
    if old10.get('split_sha256')!=e10.SPLIT_SHA or old10['validation_indices']!=ids or old11['validation_indices']!=ids or old10['labels']!=old11['labels']:
        raise ValueError('Saved validation IDs or labels mismatch')
    if tuple(old10['class_names'])!=CLASS_NAMES or tuple(old11['class_names'])!=CLASS_NAMES: raise ValueError('Class ordering mismatch')
    if old11['experiment10_source_sha256']!=e10.sha(OLD10): raise ValueError('Experiment 10 source hash mismatch')
    labels=np.asarray(old10['labels']);
    if labels.shape!=(len(ids),) or (labels<0).any() or (labels>=10).any(): raise ValueError('Invalid validation labels')
    source10={(r['mode'],r['name']):r for r in old10['results']};source11={(r['mode'],r['name']):r for r in old11['results']}
    if len(source10)!=len(old10['results']) or len(source11)!=len(old11['results']): raise ValueError('Duplicate saved result')
    records={r['name']:r for r in old10['selected_checkpoints']}; selected={}
    for seed in SEEDS:
        cell=comp['cells'][str(seed)]['efficientnet']; path=(ROOT/cell['checkpoint']).resolve()
        if not path.is_relative_to((ROOT/'artifacts/checkpoints/experiment11').resolve()) or e10.sha(path)!=cell['sha256']: raise ValueError('EfficientNet hash/path mismatch')
        summary=e10.read_json(ROOT/f'reports/experiments/experiment11/seed_{seed}/quality_augmented/summary.json'); best=max(summary['history'],key=lambda r:r['macro_f1'])
        if best['epoch']!=cell['epoch'] or best['macro_f1']!=summary['best_validation_macro_f1'] or (ROOT/summary['best_checkpoint']).resolve()!=path: raise ValueError('EfficientNet selection mismatch')
        model,ckpt=load_checkpoint(str(path),torch.device('cpu')); config=ckpt.get('training_config',{})
        if ckpt.get('architecture')!='torchvision_efficientnet_b0' or ckpt.get('epoch')!=cell['epoch'] or config.get('seed')!=seed or config.get('quality_augmentation') is not True or config.get('image_size')!=224 or config.get('normalization')!={'mean':[.485,.456,.406],'std':[.229,.224,.225]}: raise ValueError('EfficientNet metadata mismatch')
        del model,ckpt
        selected[str(seed)]={'path':str(path),'sha256':cell['sha256'],'epoch':cell['epoch']}
        srf=comp['cells'][str(seed)]['spatial_region']; name=f'spatial_region_{seed}'
        if records[name]['sha256']!=srf['sha256'] or e10.sha(ROOT/srf['checkpoint'])!=srf['sha256']: raise ValueError('SRF provenance mismatch')
        for mode in MODES: saved_result(source10[(mode,name)],len(ids),name,mode)
    if old11['checkpoint_sha256']!=selected['42']['sha256']: raise ValueError('Seed 42 saved checkpoint mismatch')
    for mode in MODES:
        saved_result(source11[(mode,'efficientnet')],len(ids),'efficientnet',mode)
        pair=source11[(mode,'efficientnet_srf')]
        expected=average_probabilities([source11[(mode,'efficientnet')]['probabilities'],source10[(mode,'spatial_region_42')]['probabilities']])
        if pair['members']!=['efficientnet','spatial_region_42'] or not np.allclose(expected,pair['probabilities'],rtol=1e-12,atol=1e-12): raise ValueError('Saved seed-42 pair mismatch')
    return ids,labels,source10,source11,selected


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan-only',action='store_true');args=parser.parse_args()
    if OUT.exists(): raise FileExistsError(f'Refusing to overwrite {OUT}')
    ids,labels,old10,old11,selected=preflight()
    sources={'experiment10_sha256':e10.sha(OLD10),'experiment11_ensemble_sha256':e10.sha(OLD11),'comparison_sha256':e10.sha(COMPARISON)}
    print('Verified checkpoints:',json.dumps(selected),'validation:',len(ids),flush=True)
    print('Plan: six groups x three views; only EfficientNet seeds 43 and 44 require inference.',flush=True)
    if args.plan_only: print('PLAN ONLY: no inference or training.',flush=True);return
    OUT.mkdir(parents=True,exist_ok=False)
    loader=DataLoader(IndexedCacheImages(ids,build_transform(training=False)),batch_size=32,shuffle=False,num_workers=0,pin_memory=True)
    probabilities={};times={}
    for mode in MODES:
        r=old11[(mode,'efficientnet')];probabilities[(mode,'efficientnet_42')]=r['probabilities'];times[(mode,'efficientnet_42')]=r['inference_seconds']
        for seed in SEEDS:
            name=f'spatial_region_{seed}';r=old10[(mode,name)];probabilities[(mode,name)]=r['probabilities'];times[(mode,name)]=r['inference_seconds']
    for seed in (43,44):
        if e10.sha(Path(selected[str(seed)]['path']))!=selected[str(seed)]['sha256']: raise ValueError('Checkpoint changed since preflight')
        model,_=load_checkpoint(selected[str(seed)]['path'],torch.device('cuda'))
        for mode in MODES:
            p,y,t=infer_probabilities(model,loader,torch.device('cuda'),mode)
            if not np.array_equal(y,labels): raise ValueError('Validation label order mismatch')
            probabilities[(mode,f'efficientnet_{seed}')]=p;times[(mode,f'efficientnet_{seed}')]=t
        del model;torch.cuda.empty_cache()
    results=e10.evaluate_results(probabilities,labels,times,GROUPS)
    output={'split':'validation','validation_indices':ids,'labels':labels.tolist(),'class_names':list(CLASS_NAMES),
            'selected_checkpoints':selected,'source_hashes':sources,'results':results,'view_comparisons':e10.view_comparisons(results),
            'note':'Exploratory repeatedly examined validation. Ensemble times are sums of separately measured sequential passes plus fusion, not directly measured ensemble wall time.'}
    with (OUT/'results.json').open('x',encoding='utf-8') as f:json.dump(output,f,indent=2,allow_nan=False)
    print('COMPLETE:',OUT,flush=True)


if __name__=='__main__':main()
