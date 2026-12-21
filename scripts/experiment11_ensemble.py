#!/usr/bin/env python
"""Exploratory validation-only EfficientNet and saved Experiment 10 probability fusion."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from galaxylens.experiment10 import MODES, infer_probabilities
from galaxylens.labels import CLASS_NAMES
from galaxylens.model import load_checkpoint
from galaxylens.transforms import build_transform
try:
    from scripts import experiment10 as e10
    from scripts.experiment9b_data import IndexedCacheImages
except ModuleNotFoundError:
    import experiment10 as e10
    from experiment9b_data import IndexedCacheImages

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/experiments/experiment11_ensemble'
SOURCE = ROOT/'reports/experiments/experiment10/results.json'
CHECKPOINT = ROOT/'artifacts/checkpoints/experiment11/seed_42/quality_augmented/epoch_08.pt'
EXPECTED = '7776698e40bc1d5a62263311f7f53a2262fdb1a8d8dc255d794339b0c59bca9c'
GROUPS = {'efficientnet':['efficientnet'], 'efficientnet_baseline':['efficientnet','baseline_42'],
          'efficientnet_srf':['efficientnet','spatial_region_42'],
          'efficientnet_baseline_srf':['efficientnet','baseline_42','spatial_region_42']}


def validate_source(data, ids):
    if data.get('split') != 'validation' or data.get('split_sha256') != e10.SPLIT_SHA or data.get('validation_indices') != ids or tuple(data.get('class_names', [])) != CLASS_NAMES:
        raise ValueError('Experiment 10 split, class ordering or validation IDs mismatch')
    labels = np.asarray(data['labels'])
    if labels.shape != (len(ids),) or (labels < 0).any() or (labels >= 10).any(): raise ValueError('Invalid labels')
    lookup = {(r['mode'],r['name']):r for r in data['results']}
    if len(lookup) != len(data['results']): raise ValueError('Duplicate saved results')
    records = {r['name']:r for r in data['selected_checkpoints']}
    expected = {'baseline_42':'9ffd18fc18663221b00481782624a53e71ac279c3299421542f07fd9c658b690',
                'spatial_region_42':'84f9d6d8a3f18f25ec3ef70102f04247375b5b6255461d97f29e1b3937c9ee39'}
    if any(records.get(name,{}).get('sha256') != digest for name,digest in expected.items()): raise ValueError('Saved checkpoint provenance mismatch')
    for mode in MODES:
        for name in ('baseline_42','spatial_region_42'):
            r = lookup[(mode,name)]
            if r['members'] != [name] or r['view_count'] != MODES[mode] or r['prediction_coverage'] != 1.0: raise ValueError('Incompatible saved probabilities')
            p = e10.average_probabilities([r['probabilities']])
            if p.shape != (len(ids),10) or not np.array_equal(p.argmax(1),r['predictions']): raise ValueError('Invalid saved predictions')
    return lookup, labels


def preflight():
    ids=e10.validation_indices()
    if e10.sha(CHECKPOINT)!=EXPECTED: raise ValueError('EfficientNet checkpoint hash mismatch')
    model, ckpt=load_checkpoint(str(CHECKPOINT),torch.device('cpu'))
    config=ckpt.get('training_config',{})
    if ckpt.get('architecture')!='torchvision_efficientnet_b0' or ckpt.get('epoch')!=8 or config.get('seed')!=42 or config.get('quality_augmentation') is not True or config.get('image_size')!=224 or config.get('normalization')!={'mean':[.485,.456,.406],'std':[.229,.224,.225]}: raise ValueError('Checkpoint metadata mismatch')
    del model,ckpt
    summary=e10.read_json(ROOT/'reports/experiments/experiment11/seed_42/quality_augmented/summary.json')
    best=max(summary['history'],key=lambda x:x['macro_f1'])
    if best['epoch']!=8 or best['macro_f1']!=summary['best_validation_macro_f1'] or (ROOT/summary['best_checkpoint']).resolve()!=CHECKPOINT.resolve(): raise ValueError('Selected checkpoint mismatch')
    data=e10.read_json(SOURCE); lookup,labels=validate_source(data,ids)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    return ids,lookup,labels


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan-only',action='store_true');args=parser.parse_args()
    if OUT.exists(): raise FileExistsError(f'Refusing to overwrite {OUT}')
    ids,lookup,reference=preflight()
    print('Verified selected EfficientNet checkpoint:',EXPECTED,'validation samples:',len(ids),flush=True)
    print('Plan: four groups x three views = 12 results; reused seed-42 Experiment 10 probabilities.',flush=True)
    if args.plan_only: print('PLAN ONLY: no inference or training.',flush=True);return
    OUT.mkdir(parents=True,exist_ok=False)
    dataset=IndexedCacheImages(ids,build_transform(training=False))
    loader=DataLoader(dataset,batch_size=32,shuffle=False,num_workers=0,pin_memory=True)
    model,_=load_checkpoint(str(CHECKPOINT),torch.device('cuda'))
    probabilities={}; measured={}
    for mode in MODES:
        p,labels,seconds=infer_probabilities(model,loader,torch.device('cuda'),mode)
        if not np.array_equal(labels,reference): raise ValueError('Validation labels/order mismatch')
        probabilities[(mode,'efficientnet')]=p; measured[(mode,'efficientnet')]=seconds
        for name in ('baseline_42','spatial_region_42'):
            r=lookup[(mode,name)];probabilities[(mode,name)]=r['probabilities'];measured[(mode,name)]=r['inference_seconds']
    results=e10.evaluate_results(probabilities,reference,measured,GROUPS)
    output={'split':'validation','validation_indices':ids,'labels':reference.tolist(),'class_names':list(CLASS_NAMES),
            'efficientnet_checkpoint':str(CHECKPOINT),'checkpoint_sha256':EXPECTED,'experiment10_source_sha256':e10.sha(SOURCE),
            'results':results,'view_comparisons':e10.view_comparisons(results),
            'note':'Exploratory repeatedly examined validation. Ensemble times sum separately measured passes plus fusion; not direct ensemble wall time.'}
    with (OUT/'results.json').open('x',encoding='utf-8') as f:json.dump(output,f,indent=2,allow_nan=False)
    print('COMPLETE:',OUT,flush=True)


if __name__=='__main__':main()
