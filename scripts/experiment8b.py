#!/usr/bin/env python
"""Plan or run the validation-only Experiment 8B multi-seed extension."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path
from galaxylens.labels import CLASS_NAMES

ROOT = Path('reports/experiments/experiment8b')
CHECKPOINTS = Path('artifacts/checkpoints/experiment8b')
NAMES = {'baseline':'torchvision_resnet18', 'global_control':'global_control_resnet18',
         'spatial_region':'spatial_region_resnet18'}
SEEDS = (42, 43, 44)
SPLIT_HASH = '050566a52760d19d8656d5f78244a7d6b8293ac00ab2412e78089050a982e5e5'
WEIGHTS_HASH = 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
DATASET_HASH = '19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571'
CONDITIONS = [('clean',0)] + [(kind, level) for kind in ('blur','resolution','noise','brightness') for level in (1,2,3)]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def directories(seed, name):
    if seed == 42:
        return Path('reports/experiments/experiment8')/name, Path('artifacts/checkpoints/experiment8')/name
    return ROOT/f'seed_{seed}'/name, CHECKPOINTS/f'seed_{seed}'/name


def inspect_run(seed, name, *, report_paths=None, quality_augmentation=False):
    """Validate every completed epoch and identify the safe resume point."""
    report, checkpoint_dir = report_paths if report_paths is not None else directories(seed,name)
    summary_path = report/'summary.json'
    if not summary_path.exists():
        if seed == 42 and report_paths is None: raise FileNotFoundError(summary_path)
        if list(report.glob('epoch_*.json')) or list(checkpoint_dir.glob('epoch_*.pt')):
            raise RuntimeError(f'Ambiguous partial run without summary: {report}')
        return {'action':'resume-empty' if report.exists() or checkpoint_dir.exists() else 'new'}
    summary=read_json(summary_path); config=read_json(report/'config.json'); history=summary['history']
    expected={'architecture':NAMES[name], 'seed':seed, 'splits':'data/splits/split_seed42.json',
              'data':'data/raw/Galaxy10_DECals.h5','batch_size':32,'epochs':12,'patience':4,
              'lr':0.0003,'weight_decay':0.0001,'pretrained':True,'optimizer':'AdamW',
              'mixed_precision':False,'workers':0,'image_size':224,
              'normalization':{'mean':[0.485,0.456,0.406],'std':[0.229,0.224,0.225]},
              'augmentation':'random horizontal and vertical flips','selection':'validation macro F1'}
    for key, value in expected.items():
        if config.get(key) != value: raise ValueError(f'{report}: incompatible {key}')
    if config.get('quality_augmentation', False) != quality_augmentation:
        raise ValueError(f'{report}: incompatible quality_augmentation')
    count=summary['completed_epochs']
    if count != len(history) or not 1 <= count <= 12 or [x['epoch'] for x in history] != list(range(1,count+1)):
        raise ValueError(f'Invalid history: {report}')
    best, stale, best_epoch = -1.0, 0, None
    for row in history:
        epoch=row['epoch']; record=read_json(report/f'epoch_{epoch:02}.json'); path=checkpoint_dir/f'epoch_{epoch:02}.pt'
        if row != record['row'] or Path(record['checkpoint']).resolve()!=path.resolve() or not path.is_file() or sha(path)!=record['sha256']:
            raise ValueError(f'Checkpoint or report mismatch: {path}')
        if row['macro_f1'] > best: best,stale,best_epoch=row['macro_f1'],0,epoch
        else: stale+=1
    for path in list(report.glob('epoch_*.json'))+list(checkpoint_dir.glob('epoch_*.pt')):
        if int(path.stem.split('_')[-1]) > count: raise ValueError(f'Unexpected later epoch file: {path}')
    selected=checkpoint_dir/f'epoch_{best_epoch:02}.pt'
    if summary['best_validation_macro_f1'] != best or Path(summary['best_checkpoint']).resolve()!=selected.resolve():
        raise ValueError(f'Best checkpoint mismatch: {report}')
    if seed==42 and report_paths is None and count!=12 and stale<4: raise ValueError('Seed 42 historical run incomplete')
    return {'action':'complete' if count==12 or stale>=4 else 'resume', 'completed_epochs':count,
            'latest':str(checkpoint_dir/f'epoch_{count:02}.pt'),'selected':str(selected),
            'selected_sha256':sha(selected),'best_epoch':best_epoch,'best_validation_macro_f1':best}


def validate_robustness(path, checkpoint):
    data=read_json(path)
    if data.get('split')!='validation' or data.get('seed')!=2026 or Path(data['checkpoint']).resolve()!=Path(checkpoint).resolve():
        raise ValueError(f'Incompatible robustness metadata: {path}')
    rows=data['conditions']
    if [(r['condition'],r['severity']) for r in rows]!=CONDITIONS: raise ValueError(f'Incomplete robustness conditions: {path}')
    for row in rows:
        matrix=row['confusion_matrix']
        if len(matrix)!=10 or any(len(r)!=10 for r in matrix) or sum(map(sum,matrix))!=1774:
            raise ValueError(f'Invalid confusion matrix: {path}')
        if abs(sum(matrix[i][i] for i in range(10))/1774-row['accuracy'])>1e-12:
            raise ValueError(f'Inconsistent accuracy: {path}')
        f1=[]
        for i in range(10):
            denominator=sum(matrix[i])+sum(matrix[j][i] for j in range(10))
            f1.append(2*matrix[i][i]/denominator if denominator else 0.0)
        if abs(statistics.mean(f1)-row['macro_f1'])>1e-12: raise ValueError(f'Inconsistent macro F1: {path}')
    return data


def build_comparison(per_seed):
    """Aggregate per-seed primary metrics and paired differences without significance claims."""
    results={}; pairs={}
    for name in NAMES:
        rows=[per_seed[str(seed)][name] for seed in SEEDS]
        results[name]={}
        for metric in ('clean_macro_f1','mean_corrupted_macro_f1'):
            values=[row[metric] for row in rows]
            results[name][metric]={'per_seed':dict(zip(map(str,SEEDS),values)), 'mean':statistics.mean(values),
                                   'sample_stddev':statistics.stdev(values)}
    for left,right in [('spatial_region','global_control'),('spatial_region','baseline'),('global_control','baseline')]:
        key=f'{left}_minus_{right}'; pairs[key]={}
        for metric in ('clean_macro_f1','mean_corrupted_macro_f1'):
            values=[per_seed[str(seed)][left][metric]-per_seed[str(seed)][right][metric] for seed in SEEDS]
            pairs[key][metric]={'per_seed':dict(zip(map(str,SEEDS),values)), 'mean':statistics.mean(values),
                                'sample_stddev':statistics.stdev(values)}
    return {'class_names':list(CLASS_NAMES),'per_seed':per_seed,'models':results,'paired_differences':pairs,
            'interpretation':'Three seeds are exploratory; these summaries do not establish statistical significance.'}


def validate_ablation(seed, plan):
    if seed == 42:
        root = Path('reports/experiments/experiment8')
        data = read_json(root/'regional_ablation.json')
        reference = read_json(root/'model_comparison.json')['spatial_region']
        if reference['sha256'] != plan['selected_sha256'] or Path(reference['checkpoint']).resolve() != Path(plan['selected']).resolve():
            raise ValueError('Seed-42 ablation reference checkpoint mismatch')
    else:
        report, _ = directories(seed,'spatial_region')
        data = read_json(report/'regional_ablation.json')
        if data.get('seed') != seed or data.get('checkpoint_sha256') != plan['selected_sha256']:
            raise ValueError(f'Incompatible ablation checkpoint for seed {seed}')
    if data.get('split') != 'validation' or set(data.get('conditions',{})) != {'central','inner','outer','all'}:
        raise ValueError(f'Incomplete validation ablation for seed {seed}')
    for name, item in data['conditions'].items():
        matrix=item['prediction_transition_matrix']
        if len(matrix)!=10 or any(len(row)!=10 for row in matrix) or sum(map(sum,matrix))!=1774:
            raise ValueError(f'Invalid ablation transitions for seed {seed}, {name}')
        if sum(map(sum,matrix))-sum(matrix[i][i] for i in range(10)) != item['prediction_changes']:
            raise ValueError(f'Invalid ablation change count for seed {seed}, {name}')
    return data


def write_once(path, content):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_text(encoding='utf-8') != content: raise FileExistsError(f'Existing output differs: {path}')
        return
    with path.open('x',encoding='utf-8') as f: f.write(content)


def preflight():
    import numpy as np
    import torch, torchvision
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
    if str(torch.__version__)!='2.11.0+cu128' or str(torchvision.__version__)!='0.26.0+cu128':
        raise RuntimeError('PyTorch/torchvision versions differ from the matched protocol')
    for path in ('data/raw/Galaxy10_DECals.h5','data/cache/galaxy10_images.npy','data/cache/galaxy10_labels.npy','data/cache/cache_complete.json'):
        if not Path(path).is_file(): raise FileNotFoundError(path)
    if sha('data/raw/Galaxy10_DECals.h5') != DATASET_HASH: raise ValueError('Dataset checksum mismatch')
    meta=read_json('data/cache/cache_complete.json')
    if not meta.get('complete') or meta.get('num_images')!=17736 or meta.get('image_shape')!=[256,256,3] or str(meta.get('source_sha256','')).lower()!=DATASET_HASH:
        raise ValueError('Cache metadata mismatch')
    images=np.load('data/cache/galaxy10_images.npy',mmap_mode='r',allow_pickle=False)
    labels=np.load('data/cache/galaxy10_labels.npy',mmap_mode='r',allow_pickle=False)
    if images.shape!=(17736,256,256,3) or images.dtype!=np.uint8 or labels.shape!=(17736,) or labels.dtype!=np.uint8:
        raise ValueError('Cache array shape or dtype mismatch')
    del images, labels
    if sha('data/splits/split_seed42.json') != SPLIT_HASH: raise ValueError('Frozen split checksum mismatch')
    weights=Path(torch.hub.get_dir())/'checkpoints/resnet18-f37072fd.pth'
    if not weights.is_file() or sha(weights)!=WEIGHTS_HASH: raise ValueError('Official cached initialization missing or checksum mismatch')
    print('Environment verified:',torch.cuda.get_device_name(0),'dataset, split and initialization hashes and cache headers match',flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--plan-only',action='store_true'); args=parser.parse_args()
    preflight()
    plans={(seed,name):inspect_run(seed,name) for seed in SEEDS for name in NAMES}
    for (seed,name), plan in plans.items():
        print('seed',seed,name,plan['action'],'completed epochs',plan.get('completed_epochs',0),flush=True)
        if plan['action']=='complete':
            report,_=directories(seed,name)
            robust=report/'validation_robustness.json'
            if robust.exists(): validate_robustness(robust,plan['selected'])
            elif seed==42: raise FileNotFoundError(robust)
    validate_ablation(42,plans[(42,'spatial_region')])
    for seed in (43,44):
        report,_=directories(seed,'spatial_region')
        if (report/'regional_ablation.json').exists():
            if plans[(seed,'spatial_region')]['action']!='complete': raise ValueError(f'Ablation exists for incomplete run: {seed}')
            validate_ablation(seed,plans[(seed,'spatial_region')])
    if args.plan_only:
        print('Plan only: no training or evaluation started.',flush=True); return
    for seed in (43,44):
        for name, architecture in NAMES.items():
            plan=inspect_run(seed,name); report, ckdir=directories(seed,name)
            if plan['action']!='complete':
                command=[sys.executable,'-u','scripts/train_experiment8.py','--architecture',architecture,
                         '--run-dir',str(report),'--checkpoint-dir',str(ckdir),'--seed',str(seed),
                         '--batch-size','32','--epochs','12','--patience','4']
                if plan['action']=='resume': command+=['--resume',plan['latest']]
                elif plan['action']=='resume-empty': command+=['--resume-empty']
                print('TRAIN',seed,name,flush=True); subprocess.run(command,check=True)
            plan=inspect_run(seed,name)
            if plan['action']!='complete': raise RuntimeError(f'Training did not complete: {seed} {name}')
            robust=report/'validation_robustness.json'
            if not robust.exists():
                command=[sys.executable,'-u','scripts/robustness_eval.py','--checkpoint',plan['selected'],
                         '--split','validation','--seed','2026','--batch-size','32','--workers','0',
                         '--device','cuda','--out',str(robust)]
                print('ROBUSTNESS',seed,name,flush=True); subprocess.run(command,check=True)
            validate_robustness(robust,plan['selected'])
            if name=='spatial_region':
                ablation=report/'regional_ablation.json'
                if not ablation.exists():
                    print('ABLATION',seed,name,flush=True)
                    subprocess.run([sys.executable,'-u','scripts/experiment8b_ablation.py','--checkpoint',plan['selected'],'--out',str(ablation)],check=True)
                validate_ablation(seed,plan)
    per_seed={}
    for seed in SEEDS:
        per_seed[str(seed)]={}
        for name in NAMES:
            plan=inspect_run(seed,name); report,_=directories(seed,name)
            data=validate_robustness(report/'validation_robustness.json',plan['selected'])
            rows=data['conditions']; distributions={}
            for row in rows:
                matrix=row['confusion_matrix']; counts=[sum(matrix[i][j] for i in range(10)) for j in range(10)]
                distributions[f"{row['condition']}_{row['severity']}"]=counts
            per_seed[str(seed)][name]={'checkpoint':plan['selected'],'sha256':plan['selected_sha256'],
                'best_epoch':plan['best_epoch'],'clean_macro_f1':rows[0]['macro_f1'],
                'mean_corrupted_macro_f1':statistics.mean(row['macro_f1'] for row in rows[1:]),
                'condition_metrics':{f"{row['condition']}_{row['severity']}":{'accuracy':row['accuracy'],'macro_f1':row['macro_f1']} for row in rows},
                'prediction_counts_by_condition':distributions}
    result=build_comparison(per_seed)
    result['spatial_region_ablation']={}
    for seed in SEEDS:
        data=validate_ablation(seed,inspect_run(seed,'spatial_region'))
        result['spatial_region_ablation'][str(seed)]={name:{key:item[key] for key in ('prediction_changes','accuracy_change','macro_f1_change')} for name,item in data['conditions'].items()}
    write_once(ROOT/'comparison.json',json.dumps(result,indent=2)+'\n')
    lines=['# Experiment 8B: validation-only multi-seed comparison','','Three seeds are exploratory; no statistical significance is established. No test split was used.','',
           '| Model | Clean macro F1 mean ± sample SD | Mean over 12 corruptions ± sample SD |','|---|---:|---:|']
    for name in NAMES:
        c=result['models'][name]['clean_macro_f1']; r=result['models'][name]['mean_corrupted_macro_f1']
        lines.append(f"| {name} | {c['mean']:.6f} ± {c['sample_stddev']:.6f} | {r['mean']:.6f} ± {r['sample_stddev']:.6f} |")
    lines+=['','| Seed | Model | Clean macro F1 | Mean corrupted macro F1 | Resolution-3 predictions in class 8 |','|---:|---|---:|---:|---:|']
    for seed in SEEDS:
        for name in NAMES:
            row=per_seed[str(seed)][name]
            lines.append(f"| {seed} | {name} | {row['clean_macro_f1']:.6f} | {row['mean_corrupted_macro_f1']:.6f} | {row['prediction_counts_by_condition']['resolution_3'][8]} / 1774 |")
    lines+=['','| Paired comparison | Metric | Seed 42 | Seed 43 | Seed 44 | Mean | Sample SD |','|---|---|---:|---:|---:|---:|---:|']
    for pair, metrics in result['paired_differences'].items():
        for metric, values in metrics.items():
            v=values['per_seed']; lines.append(f"| {pair} | {metric} | {v['42']:.6f} | {v['43']:.6f} | {v['44']:.6f} | {values['mean']:.6f} | {values['sample_stddev']:.6f} |")
    lines+=['','| Seed | Zeroed region | Changed predictions | Macro F1 change |','|---:|---|---:|---:|']
    for seed, conditions in result['spatial_region_ablation'].items():
        for name, value in conditions.items(): lines.append(f"| {seed} | {name} | {value['prediction_changes']} | {value['macro_f1_change']:+.6f} |")
    lines+=['','Class 8 is Edge-on Galaxies without Bulge. Full predicted-class counts and all condition metrics are in `comparison.json`; full ablation transitions are in the original seed-42 report and the seed-specific directories. Region zeroing may induce distribution shift and does not establish causality. Synthetic corruptions do not establish cross-survey generalization.']
    write_once(ROOT/'README.md','\n'.join(lines)+'\n')
    print('Experiment 8B complete:',ROOT,flush=True)


if __name__ == '__main__': main()
