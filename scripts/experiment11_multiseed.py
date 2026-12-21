#!/usr/bin/env python
"""Run the two additional EfficientNet seeds sequentially; compare saved validation results."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
try:
    from scripts import experiment11 as pilot, experiment9b_train as train
except ModuleNotFoundError:
    import experiment11 as pilot
    import experiment9b_train as train

SEEDS = (42,43,44)
OUTPUT = Path('reports/experiments/experiment11_multiseed/comparison.json')


def paths(seed):
    return (Path(f'reports/experiments/experiment11/seed_{seed}/quality_augmented'),
            Path(f'artifacts/checkpoints/experiment11/seed_{seed}/quality_augmented'))


def configurations():
    configs = {s:train.config_for(pilot.ARCH,s,True) for s in SEEDS}
    reference = {k:v for k,v in configs[42].items() if k != 'seed'}
    if any({k:v for k,v in c.items() if k != 'seed'} != reference for c in configs.values()):
        raise ValueError('Training settings differ across seeds')
    return configs


def statistics_for(values):
    return {'per_seed':dict(zip(map(str,SEEDS),values)), 'mean':statistics.mean(values),
            'sample_stddev':statistics.stdev(values)}


def validate_controls(configs):
    saved=json.loads(Path('reports/experiments/experiment9b/factorial_results.json').read_text(encoding='utf-8'))
    if saved.get('split')!='validation': raise ValueError('Controls are not validation results')
    keys=('seed','quality_augmentation','splits','batch_size','epochs','patience','lr','weight_decay',
          'pretrained','optimizer','mixed_precision','workers','persistent_workers','prefetch_factor',
          'pin_memory','non_blocking','sampler','augmentation_rng','normalization','image_size',
          'selection','quality_policy_sha256')
    for seed in SEEDS:
        for name,arch in [('baseline','torchvision_resnet18'),('spatial_region','spatial_region_resnet18')]:
            directory=Path(f'reports/experiments/experiment9b/seed_{seed}/{name}/quality_augmented')
            cfg=json.loads((directory/'config.json').read_text(encoding='utf-8'))
            if cfg.get('architecture')!=arch or any(cfg.get(k)!=configs[seed][k] for k in keys):
                raise ValueError(f'Unmatched control configuration: {name} seed {seed}')
            cell=saved['cells'][str(seed)][name]['on']
            if train.digest(cell['checkpoint'])!=cell['sha256']:
                raise ValueError(f'Control checkpoint hash mismatch: {name} seed {seed}')


def compare(cells):
    models=('efficientnet','baseline','spatial_region')
    metrics=('accuracy','macro_f1','weighted_f1')
    summary={name:{metric:statistics_for([cells[str(s)][name][metric] for s in SEEDS])
                   for metric in metrics} for name in models}
    pairs={name:{metric:statistics_for([cells[str(s)]['efficientnet'][metric]-cells[str(s)][name][metric] for s in SEEDS])
                  for metric in metrics} for name in ('baseline','spatial_region')}
    classes=[k for k,v in cells['42']['efficientnet']['per_class'].items() if isinstance(v,dict) and k not in ('macro avg','weighted avg')]
    per_class={cls:{model:{metric:statistics_for([cells[str(s)][model]['per_class'][cls][metric] for s in SEEDS])
                            for metric in ('precision','recall','f1-score')} for model in models} for cls in classes}
    per_class_pairs={cls:{model:{metric:statistics_for([cells[str(s)]['efficientnet']['per_class'][cls][metric]-cells[str(s)][model]['per_class'][cls][metric] for s in SEEDS])
                                  for metric in ('precision','recall','f1-score')} for model in ('baseline','spatial_region')} for cls in classes}
    return {'split':'validation','seeds':list(SEEDS),'cells':cells,'summary':summary,'efficientnet_minus_control':pairs,
            'per_class_summary':per_class,'per_class_efficientnet_minus_control':per_class_pairs,
            'note':'Exploratory three-seed comparisons; validation has been repeatedly examined. No significance or independent generalization is established.'}


def collect(states):
    historical=json.loads(Path('reports/experiments/experiment9b/factorial_results.json').read_text(encoding='utf-8'))
    if historical.get('split')!='validation': raise ValueError('Controls are not validation results')
    cells={}
    for seed in SEEDS:
        state=states[seed];report,_=paths(seed)
        row=json.loads((report/f"epoch_{state['best_epoch']:02}.json").read_text(encoding='utf-8'))
        m=row['metrics']; cells[str(seed)]={'efficientnet':{'accuracy':m['accuracy'],'macro_f1':m['macro_f1'],
          'weighted_f1':m['classification_report']['weighted avg']['f1-score'],'per_class':m['classification_report'],
          'confusion_matrix':m['confusion_matrix'],'checkpoint':state['selected'],'sha256':state['selected_sha256'],'epoch':state['best_epoch']}}
        for name in ('baseline','spatial_region'):
            control=historical['cells'][str(seed)][name]['on']
            path=Path(f'reports/experiments/experiment9b/seed_{seed}/{name}/quality_augmented')/f"epoch_{control['epoch']:02}.json"
            record=json.loads(path.read_text(encoding='utf-8'))
            if record['sha256']!=control['sha256'] or train.digest(control['checkpoint'])!=control['sha256']:
                raise ValueError(f'Control checkpoint integrity mismatch: {name} seed {seed}')
            cm=record['metrics']; cells[str(seed)][name]={'accuracy':cm['accuracy'],'macro_f1':cm['macro_f1'],
              'weighted_f1':cm['classification_report']['weighted avg']['f1-score'],'per_class':cm['classification_report'],
              'confusion_matrix':cm['confusion_matrix'],'checkpoint':control['checkpoint'],'sha256':control['sha256'],'epoch':control['epoch']}
    return compare(cells)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan-only',action='store_true');args=parser.parse_args()
    pilot.preflight(require_weights=True); configs=configurations(); validate_controls(configs)
    states={s:train.inspect_cell(*paths(s),configs[s]) for s in SEEDS}
    if states[42]['action']!='complete': raise RuntimeError('Seed 42 pilot must be complete and verified')
    for seed in SEEDS: print('seed',seed,states[seed]['action'],flush=True)
    if args.plan_only: print('PLAN ONLY: no training or inference.',flush=True);return
    for seed in (43,44):
        report,checkpoints=paths(seed)
        if states[seed]['action']!='complete':
            subprocess.run([sys.executable,'-u','scripts/experiment9b_train.py','--architecture',pilot.ARCH,
                '--seed',str(seed),'--quality','--report',str(report),'--checkpoints',str(checkpoints)],check=True)
        states[seed]=train.inspect_cell(report,checkpoints,configs[seed])
        if states[seed]['action']!='complete': raise RuntimeError(f'Seed {seed} incomplete')
    result=collect(states)
    if OUTPUT.exists():
        if json.loads(OUTPUT.read_text(encoding='utf-8'))!=result: raise ValueError('Existing comparison conflicts')
    else:
        OUTPUT.parent.mkdir(parents=True,exist_ok=True)
        with OUTPUT.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print('MULTISEED COMPLETE:',OUTPUT,flush=True)


if __name__=='__main__':main()
