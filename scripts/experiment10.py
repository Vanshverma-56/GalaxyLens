#!/usr/bin/env python
"""Validation-only sequential ensemble and test-time view evaluation."""
import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from galaxylens.experiment10 import MODES, average_probabilities, infer_probabilities
from galaxylens.labels import CLASS_NAMES
from galaxylens.metrics import summarize_predictions
from galaxylens.model import load_checkpoint
from galaxylens.transforms import build_transform
try:
    from scripts.experiment9b_data import IndexedCacheImages
except ModuleNotFoundError:
    from experiment9b_data import IndexedCacheImages

ROOT=Path(__file__).resolve().parents[1]
SPLIT=ROOT/'data/splits/split_seed42.json'
SPLIT_SHA='050566a52760d19d8656d5f78244a7d6b8293ac00ab2412e78089050a982e5e5'
DATASET_SHA='19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571'
SOURCE=ROOT/'reports/experiments/experiment9b/factorial_results.json'
OUT=ROOT/'reports/experiments/experiment10'
SEEDS=(42,43,44); ARCHES={'baseline':'torchvision_resnet18','spatial_region':'spatial_region_resnet18'}


def read_json(path):
    with path.open(encoding='utf-8-sig') as f:return json.load(f)


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def validation_indices():
    if sha(SPLIT)!=SPLIT_SHA:raise ValueError('Frozen split SHA-256 mismatch')
    ids=read_json(SPLIT)['indices']['validation']
    if len(ids)!=1774 or len(set(ids))!=1774 or any(not isinstance(i,int) or i<0 or i>=17736 for i in ids):
        raise ValueError('Invalid validation indices')
    return ids


def preflight():
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required for the standalone runner')
    ids=validation_indices()
    meta=read_json(ROOT/'data/cache/cache_complete.json')
    if not meta.get('complete') or meta.get('num_images')!=17736 or str(meta.get('source_sha256','')).lower()!=DATASET_SHA:
        raise ValueError('Dataset cache metadata mismatch')
    images=np.load(ROOT/'data/cache/galaxy10_images.npy',mmap_mode='r',allow_pickle=False)
    labels=np.load(ROOT/'data/cache/galaxy10_labels.npy',mmap_mode='r',allow_pickle=False)
    if images.shape!=(17736,256,256,3) or images.dtype!=np.uint8 or labels.shape!=(17736,) or labels.dtype!=np.uint8:
        raise ValueError('Dataset cache shape or dtype mismatch')
    del images,labels
    data=read_json(SOURCE)
    if data.get('split')!='validation':raise ValueError('9B source results are not validation')
    selected=[]
    for seed in SEEDS:
        for name,architecture in ARCHES.items():
            record=data['cells'][str(seed)][name]['on']; rel=Path(record['checkpoint'])
            path=(ROOT/rel).resolve(); expected_root=(ROOT/'artifacts/checkpoints/experiment9b').resolve()
            if not path.is_relative_to(expected_root) or not path.is_file():raise ValueError(f'Unexpected or missing checkpoint: {path}')
            if sha(path)!=record['sha256']:raise ValueError(f'Checkpoint SHA-256 mismatch: {path}')
            model,ckpt=load_checkpoint(str(path),torch.device('cpu'))
            config=ckpt.get('training_config',{})
            if (ckpt.get('architecture')!=architecture or config.get('seed')!=seed or
                config.get('quality_augmentation') is not True or ckpt.get('epoch')!=record['epoch'] or
                config.get('image_size')!=224 or config.get('normalization')!={'mean':[.485,.456,.406],'std':[.229,.224,.225]}):
                raise ValueError(f'Checkpoint metadata mismatch: {path}')
            del model,ckpt
            run=ROOT/'reports/experiments/experiment9b'/f'seed_{seed}'/name/'quality_augmented'
            summary=read_json(run/'summary.json');history=summary['history']
            best=max(history,key=lambda row:row['macro_f1'])
            if (best['epoch']!=record['epoch'] or best['macro_f1']!=summary['best_validation_macro_f1'] or
                (ROOT/summary['best_checkpoint']).resolve()!=path):raise ValueError(f'Selected checkpoint mismatch: {run}')
            selected.append({'name':f'{name}_{seed}','model':name,'seed':seed,'architecture':architecture,
                             'checkpoint':str(rel),'sha256':record['sha256'],'epoch':record['epoch']})
    return ids,selected


def group_definitions():
    baseline=[f'baseline_{s}' for s in SEEDS];srf=[f'spatial_region_{s}' for s in SEEDS]
    return {**{name:[name] for name in baseline+srf},'baseline_ensemble':baseline,
            'srf_ensemble':srf,'all_six_ensemble':baseline+srf}


def evaluate_results(probabilities, labels, measured, members, modes=MODES):
    """Combine retained member probabilities and compute validation scores."""
    results=[]
    for mode in modes:
        for name,group in members.items():
            start=time.perf_counter(); p=average_probabilities([probabilities[(mode,n)] for n in group]);fusion=time.perf_counter()-start
            if len(p)!=len(labels):raise ValueError('Prediction count does not match validation labels')
            pred=p.argmax(axis=1);metrics=summarize_predictions(labels,pred,CLASS_NAMES)
            member_seconds={n:measured[(mode,n)] for n in group}
            results.append({'name':name,'mode':mode,'members':group,'view_count':MODES[mode],
                'metrics':metrics,'n_predictions':len(pred),'prediction_coverage':len(pred)/len(labels),
                'predictions':pred.tolist(),'probabilities':p.tolist(),
                'member_inference_seconds':member_seconds,'fusion_seconds':fusion,
                'inference_seconds':sum(member_seconds.values())+fusion,
                'timing_note':'For an ensemble this is the sum of measured standalone sequential member passes plus measured fusion; model loading is excluded.'})
    return results


def comparisons(results):
    lookup={(r['mode'],r['name']):r for r in results};rows=[]
    for result in results:
        if len(result['members'])==1:continue
        for name in result['members']:
            single=lookup[(result['mode'],name)]
            rows.append({'ensemble':result['name'],'mode':result['mode'],'constituent':name,
              'accuracy_delta':result['metrics']['accuracy']-single['metrics']['accuracy'],
              'macro_f1_delta':result['metrics']['macro_f1']-single['metrics']['macro_f1'],
              'weighted_f1_delta':result['metrics']['classification_report']['weighted avg']['f1-score']-single['metrics']['classification_report']['weighted avg']['f1-score']})
    return rows


def view_comparisons(results):
    lookup={(r['mode'],r['name']):r for r in results};rows=[]
    for result in results:
        if result['mode']=='identity':continue
        baseline=lookup[('identity',result['name'])]
        rows.append({'name':result['name'],'mode':result['mode'],'reference_mode':'identity',
          'accuracy_delta':result['metrics']['accuracy']-baseline['metrics']['accuracy'],
          'macro_f1_delta':result['metrics']['macro_f1']-baseline['metrics']['macro_f1'],
          'weighted_f1_delta':result['metrics']['classification_report']['weighted avg']['f1-score']-baseline['metrics']['classification_report']['weighted avg']['f1-score'],
          'inference_seconds_delta':result['inference_seconds']-baseline['inference_seconds']})
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan-only',action='store_true');args=p.parse_args()
    if OUT.exists():raise FileExistsError(f'Refusing to overwrite existing Experiment 10 directory: {OUT}')
    ids,selected=preflight()
    print('Validation indices:',len(ids),'GPU:',torch.cuda.get_device_name(0),flush=True)
    for item in selected:print(item['name'],'epoch',item['epoch'],'SHA-256',item['sha256'],flush=True)
    print('Plan: (6 individuals + 3 ensembles) x (identity / 4 rotations / 8 dihedral views) = 27 results',flush=True)
    if args.plan_only:print('PLAN ONLY: no dataset inference or training performed.',flush=True);return
    OUT.mkdir(parents=True,exist_ok=False)
    started=datetime.now(timezone.utc).isoformat()
    with (OUT/'run_started.json').open('x',encoding='utf-8') as f:
        json.dump({'started_utc':started,'split':'validation','selected':selected},f,indent=2)
    dataset=IndexedCacheImages(ids,build_transform(training=False));loader=DataLoader(dataset,batch_size=32,shuffle=False,num_workers=0,pin_memory=True)
    probabilities={};measured={};reference_labels=None;load_times={}
    device=torch.device('cuda')
    for item in selected:
        path=(ROOT/item['checkpoint']).resolve()
        if sha(path)!=item['sha256']:raise ValueError(f'Checkpoint changed after preflight: {path}')
        t=time.perf_counter();model,checkpoint=load_checkpoint(str(path),torch.device('cpu'));del checkpoint
        model.to(device);torch.cuda.synchronize(device);load_times[item['name']]=time.perf_counter()-t
        for mode in MODES:
            print('EVALUATING',item['name'],mode,flush=True)
            prob,labels,elapsed=infer_probabilities(model,loader,device,mode)
            if len(labels)!=len(ids) or np.any(labels<0) or np.any(labels>=10):raise ValueError('Incomplete or invalid predictions')
            if reference_labels is None:reference_labels=labels
            elif not np.array_equal(reference_labels,labels):raise ValueError('Validation ordering/labels changed between passes')
            probabilities[(mode,item['name'])]=prob;measured[(mode,item['name'])]=elapsed
        del model;torch.cuda.empty_cache()
    results=evaluate_results(probabilities,reference_labels,measured,group_definitions());comparison=comparisons(results);view_comparison=view_comparisons(results)
    output={'experiment':'10','split':'validation','split_sha256':SPLIT_SHA,'dataset_sha256_recorded':DATASET_SHA,
        'started_utc':started,'completed_utc':datetime.now(timezone.utc).isoformat(),'class_names':list(CLASS_NAMES),
        'validation_indices':ids,'labels':reference_labels.tolist(),'selected_checkpoints':selected,'model_load_seconds':load_times,
        'batch_size':32,'workers':0,'device':torch.cuda.get_device_name(0),'results':results,'comparisons':comparison,'view_comparisons':view_comparison,
        'note':'All samples receive predictions; no abstention. Validation has been repeatedly examined and is not external validation.'}
    with (OUT/'results.json').open('x',encoding='utf-8') as f:json.dump(output,f,indent=2,allow_nan=False)
    with (OUT/'summary.csv').open('x',encoding='utf-8',newline='') as f:
        fields=['name','mode','view_count','accuracy','macro_f1','weighted_f1','n_predictions','prediction_coverage','inference_seconds']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in results:w.writerow({'name':r['name'],'mode':r['mode'],'view_count':r['view_count'],
          'accuracy':r['metrics']['accuracy'],'macro_f1':r['metrics']['macro_f1'],
          'weighted_f1':r['metrics']['classification_report']['weighted avg']['f1-score'],
          'n_predictions':r['n_predictions'],'prediction_coverage':r['prediction_coverage'],'inference_seconds':r['inference_seconds']})
    with (OUT/'comparisons.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(comparison[0]));w.writeheader();w.writerows(comparison)
    with (OUT/'view_comparisons.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(view_comparison[0]));w.writeheader();w.writerows(view_comparison)
    print('EXPERIMENT 10 COMPLETE:',OUT,flush=True)


if __name__=='__main__':main()
