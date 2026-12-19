#!/usr/bin/env python
"""Validation-only comparison and regional interventions for Experiment 8."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from galaxylens.data import Galaxy10H5Dataset
from galaxylens.labels import CLASS_NAMES
from galaxylens.metrics import summarize_predictions
from galaxylens.model import load_checkpoint
from galaxylens.transforms import build_transform


def main():
    root = Path('reports/experiments/experiment8')
    names = ('baseline', 'global_control', 'spatial_region')
    split = json.loads(Path('data/splits/split_seed42.json').read_text(encoding='utf-8'))
    indices = split['indices']['validation']
    loader = DataLoader(Galaxy10H5Dataset('data/raw/Galaxy10_DECals.h5', indices, build_transform(training=False)),
                        batch_size=32, shuffle=False, num_workers=0)
    device = torch.device('cuda'); torch.set_num_threads(4)
    comparisons = {}; ablations = {}; clean_predictions = None
    for name in names:
        summary = json.loads((root / name / 'summary.json').read_text(encoding='utf-8'))
        path = Path(summary['best_checkpoint'])
        model, ckpt = load_checkpoint(path, device)
        def predict(ablate=()):
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter(); ys=[]; ps=[]
            with torch.no_grad():
                for x, y in loader:
                    x=x.to(device)
                    logits = model(x, ablate_regions=ablate) if ablate else model(x)
                    ys.extend(y.tolist()); ps.extend(logits.argmax(1).cpu().tolist())
            torch.cuda.synchronize(); elapsed=time.perf_counter()-start
            return np.asarray(ys), np.asarray(ps), {'seconds':elapsed,'images_per_second':len(ys)/elapsed,
                    'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
        y, pred, perf = predict()
        metrics = summarize_predictions(y, pred, CLASS_NAMES)
        with path.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
        comparisons[name] = {'checkpoint':str(path),'sha256':sha,'best_epoch':ckpt['epoch'],
                             'parameter_count':summary['parameter_count'],'training_seconds':sum(r['train_seconds']+r['val_seconds'] for r in summary['history']),
                             'inference':perf,'metrics':metrics}
        print('validation',name,metrics['accuracy'],metrics['macro_f1'],flush=True)
        if name == 'spatial_region':
            clean_predictions=pred
            for label, regions in [('central',(0,)),('inner',(1,)),('outer',(2,)),('all',(0,1,2))]:
                yy, pp, pp_perf = predict(regions)
                assert np.array_equal(yy,y)
                m=summarize_predictions(yy,pp,CLASS_NAMES)
                transition=np.zeros((10,10),dtype=int)
                np.add.at(transition,(clean_predictions,pp),1)
                ablations[label]={'metrics':m,'prediction_changes':int(np.sum(clean_predictions!=pp)),
                                  'prediction_transition_matrix':transition.tolist(),
                                  'accuracy_change':m['accuracy']-metrics['accuracy'],
                                  'macro_f1_change':m['macro_f1']-metrics['macro_f1'],'inference':pp_perf}
                print('ablation',label,ablations[label]['prediction_changes'],m['macro_f1'],flush=True)
        del model
    historical=json.loads(Path('reports/experiments/residual_multiscale/validation_comparison.json').read_text(encoding='utf-8'))
    comparisons['historical_context']={k:historical[k] for k in ('Baseline ResNet-18','Experiment 7 - Residual Multi-scale')}
    comparison_path = root/'model_comparison.json'
    if comparison_path.exists():
        previous = json.loads(comparison_path.read_text(encoding='utf-8'))
        for name in names:
            if previous[name]['sha256'] != comparisons[name]['sha256'] or previous[name]['metrics'] != comparisons[name]['metrics']:
                raise ValueError(f'Existing comparison does not match current checkpoint or predictions: {name}')
        comparisons = previous
    else:
        comparison_path.write_text(json.dumps(comparisons,indent=2),encoding='utf-8')
    ablation_path = root/'regional_ablation.json'
    ablation_output = {'split':'validation','intervention':'Zeroing regional vectors may create distribution shift; it does not establish causal explanation.','conditions':ablations}
    if ablation_path.exists():
        previous = json.loads(ablation_path.read_text(encoding='utf-8'))
        for label in ablations:
            if previous['conditions'][label]['prediction_transition_matrix'] != ablations[label]['prediction_transition_matrix']:
                raise ValueError(f'Existing ablation predictions differ: {label}')
    else:
        ablation_path.write_text(json.dumps(ablation_output,indent=2),encoding='utf-8')
    for name in names:
        target = root/name/'validation_robustness.json'
        if target.exists():
            previous = json.loads(target.read_text(encoding='utf-8'))
            if previous.get('split') != 'validation' or previous.get('seed') != 2026 or previous.get('checkpoint') != comparisons[name]['checkpoint'] or len(previous.get('conditions', [])) != 13:
                raise ValueError(f'Existing robustness result is incompatible: {target}')
            print('reusing completed robustness',name,flush=True)
            continue
        command=[sys.executable,'-u','scripts/robustness_eval.py','--checkpoint',comparisons[name]['checkpoint'],
                 '--split','validation','--seed','2026','--batch-size','32','--workers','0','--device','cuda',
                 '--out',str(target)]
        print('robustness',name,flush=True)
        subprocess.run(command,check=True,env=os.environ.copy())
    robustness={name:json.loads((root/name/'validation_robustness.json').read_text(encoding='utf-8')) for name in names}
    combined = root/'robustness_comparison.json'
    if combined.exists():
        if json.loads(combined.read_text(encoding='utf-8')) != robustness:
            raise ValueError('Existing robustness comparison differs; refusing to overwrite')
    else:
        combined.write_text(json.dumps(robustness,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
