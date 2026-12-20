#!/usr/bin/env python
"""Plan/run twelve matched Experiment 9B cells sequentially, validation only."""
import argparse
import hashlib
import inspect
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path

try:
    from scripts import experiment8b as common, experiment9 as e9, experiment9b_train as train
except ModuleNotFoundError:
    import experiment8b as common
    import experiment9 as e9
    import experiment9b_train as train
from galaxylens.transforms import QualityAugment

ROOT=Path('reports/experiments/experiment9b'); CKPTS=Path('artifacts/checkpoints/experiment9b')
MODELS={'baseline':'torchvision_resnet18','spatial_region':'spatial_region_resnet18'}
SEEDS=(42,43,44)


def paths(seed,model,quality):
    name='quality_augmented' if quality else 'unaugmented'
    return ROOT/f'seed_{seed}'/model/name, CKPTS/f'seed_{seed}'/model/name


def cell(seed,model,quality):
    report,ckpt=paths(seed,model,quality)
    return train.inspect_cell(report,ckpt,train.config_for(MODELS[model],seed,quality))


def run(*args):
    cmd=[sys.executable,'-u',*map(str,args)];print('RUN',*cmd,flush=True);subprocess.run(cmd,check=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan-only',action='store_true');args=p.parse_args()
    if platform.python_version()!='3.11.9':raise RuntimeError('Python version differs from frozen protocol')
    if hashlib.sha256(inspect.getsource(QualityAugment).encode()).hexdigest()!=e9.QUALITY_POLICY_SHA256:
        raise RuntimeError('Historical quality policy changed')
    common.preflight()
    for seed in SEEDS:
        for model in MODELS:
            for quality in (False,True):
                state=cell(seed,model,quality); report,_=paths(seed,model,quality)
                cfg=train.config_for(MODELS[model],seed,quality)
                print(seed,model,'quality',quality,state['action'],'workers',cfg['workers'],
                      'persistent',cfg['persistent_workers'],'prefetch',cfg['prefetch_factor'],flush=True)
                robust=report/'validation_robustness.json'
                if robust.exists():
                    if state['action']!='complete':raise RuntimeError('Robustness exists for incomplete run')
                    common.validate_robustness(robust,state['selected'])
                general=report/'generalization.json'
                if general.exists():
                    if state['action']!='complete':raise RuntimeError('Generalization exists for incomplete run')
                    e9.generalization_valid(general,state)
    if args.plan_only: print('PLAN COMPLETE: no training or inference performed.',flush=True);return
    for seed in SEEDS:
        for model,arch in MODELS.items():
            for quality in (False,True):
                state=cell(seed,model,quality);report,ckpt=paths(seed,model,quality)
                if state['action']!='complete':
                    cmd=['scripts/experiment9b_train.py','--architecture',arch,'--seed',seed,'--report',report,'--checkpoints',ckpt]
                    if quality:cmd+=['--quality']
                    run(*cmd)
                state=cell(seed,model,quality)
                if state['action']!='complete':raise RuntimeError('Training did not finish')
                robust=report/'validation_robustness.json'
                if not robust.exists():run('scripts/robustness_eval.py','--checkpoint',state['selected'],'--split','validation',
                                            '--seed',2026,'--batch-size',32,'--workers',0,'--device','cuda','--out',robust)
                common.validate_robustness(robust,state['selected'])
                general=report/'generalization.json'
                if not general.exists():run('scripts/experiment9_generalization.py','--checkpoint',state['selected'],'--out',general)
                e9.generalization_valid(general,state)
    cells={}; epoch_rows=[]; condition_rows=[]
    for seed in SEEDS:
        cells[str(seed)]={}
        for model in MODELS:
            cells[str(seed)][model]={}
            for quality in (False,True):
                mode='on' if quality else 'off';state=cell(seed,model,quality); report,_=paths(seed,model,quality)
                robust=common.validate_robustness(report/'validation_robustness.json',state['selected'])
                general=e9.generalization_valid(report/'generalization.json',state)
                best=common.read_json(report/f"epoch_{state['best_epoch']:02}.json")
                cells[str(seed)][model][mode]={'checkpoint':state['selected'],'sha256':state['selected_sha256'],
                  'epoch':state['best_epoch'],'clean_accuracy':robust['conditions'][0]['accuracy'],
                  'clean_macro_f1':robust['conditions'][0]['macro_f1'],
                  'clean_weighted_f1':best['metrics']['classification_report']['weighted avg']['f1-score'],
                  'mean_corrupted_macro_f1':statistics.mean(r['macro_f1'] for r in robust['conditions'][1:]),
                  'jpeg_macro_f1':general['conditions'][0]['macro_f1'], 'gamma_macro_f1':general['conditions'][1]['macro_f1'],
                  'generalization_source':str(report/'generalization.json'),
                  'parameter_count':common.read_json(report/'summary.json')['parameter_count'],
                  'robustness_source':str(report/'validation_robustness.json'),
                  'prediction_distributions':{f"{r['condition']}_{r['severity']}":[sum(r['confusion_matrix'][i][j] for i in range(10)) for j in range(10)] for r in robust['conditions']}}
                for r in robust['conditions']:
                    condition_rows.append({'seed':seed,'model':model,'augmentation':mode,'condition':r['condition'],
                                           'severity':r['severity'],'accuracy':r['accuracy'],'macro_f1':r['macro_f1']})
                for row in common.read_json(report/'summary.json')['history']:
                    record=common.read_json(report/f"epoch_{row['epoch']:02}.json")
                    epoch_rows.append({'seed':seed,'model':model,'augmentation':mode,**row,'checkpoint':record['checkpoint'],
                                       'sha256':record['sha256'],'checkpoint_bytes':Path(record['checkpoint']).stat().st_size,
                                       'selected':row['epoch']==state['best_epoch']})
    effects={};stats={}
    for metric in ('clean_accuracy','clean_macro_f1','clean_weighted_f1','mean_corrupted_macro_f1','jpeg_macro_f1','gamma_macro_f1'):
        values={str(s):{m:{a:cells[str(s)][m][a][metric] for a in ('off','on')} for m in MODELS} for s in SEEDS}
        effects[metric]=e9.factorial(values)
        stats[metric]={m:{a:e9.summary([values[str(s)][m][a] for s in SEEDS]) for a in ('off','on')} for m in MODELS}
    output={'split':'validation','cells':cells,'factorial_effects':effects,'cell_statistics':stats,
      'clean_preservation_rule':'mean paired clean macro F1 change >= -0.01 for each architecture',
      'criteria':{m:{'clean_preserved':effects['clean_macro_f1'][key]['mean']>=-0.01,
                     'robustness_improved':effects['mean_corrupted_macro_f1'][key]['mean']>0}
                  for m,key in [('baseline','baseline_augmentation'),('spatial_region','srf_augmentation')]},
      'note':'Three seeds are descriptive; no statistical significance or external validity is established.'}
    common.write_once(ROOT/'factorial_results.json',json.dumps(output,indent=2)+'\n')
    common.write_once(ROOT/'epoch_metrics.csv',e9.csv_text(epoch_rows))
    common.write_once(ROOT/'robustness_metrics.csv',e9.csv_text(condition_rows))
    common.write_once(ROOT/'README.md','# Experiment 9B results\n\nValidation-only results and original per-run JSON are preserved here. See docs/experiment9b_protocol.md.\n')
    print('EXPERIMENT 9B COMPLETE: all twelve cells and validation reports verified.',flush=True)


if __name__=='__main__':main()
