#!/usr/bin/env python
"""Create lossless tabular indexes of saved Experiment 9B JSON; no model/data access."""
import csv
import hashlib
import json
import re
from datetime import datetime
from decimal import Decimal
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/experiments/experiment9b'
OUT=REPORT/'consolidated'
SEEDS=(42,43,44); MODELS=('baseline','spatial_region'); MODES=('off','on')


def load(path):
    with path.open(encoding='utf-8-sig') as f:return json.load(f,parse_float=Decimal)


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write_csv(name,rows):
    if not rows:raise ValueError(f'No rows: {name}')
    keys=list(rows[0])
    if any(list(row)!=keys for row in rows):raise ValueError(f'Inconsistent columns: {name}')
    with (OUT/name).open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)
    with (OUT/name).open(newline='',encoding='utf-8') as f:actual=list(csv.DictReader(f))
    expected=[{k:'' if row[k] is None else str(row[k]) for k in keys} for row in rows]
    if actual!=expected:raise ValueError(f'CSV round-trip failed: {name}')


def main():
    if OUT.exists():raise FileExistsError(f'Refusing to overwrite {OUT}')
    f=load(REPORT/'factorial_results.json');cells=f['cells']
    with (REPORT/'epoch_metrics.csv').open(encoding='utf-8',newline='') as stream: epoch_csv=list(csv.DictReader(stream))
    with (REPORT/'robustness_metrics.csv').open(encoding='utf-8',newline='') as stream: robust_csv=list(csv.DictReader(stream))
    selected=[];classes=[];matrices=[];predictions=[];general=[];runs=[];indices=[];stats=[];effects=[]
    epoch_count=0;robust_count=0;general_count=0
    def add_details(seed,model,mode,scope,condition,severity,epoch,source,report,matrix):
        names=[name for name in report if name not in ('accuracy','macro avg','weighted avg')]
        if len(names)!=10 or len(matrix)!=10 or any(len(row)!=10 for row in matrix):raise ValueError(f'Invalid matrix/report: {source}')
        prefix={'seed':seed,'model':model,'augmentation':mode,'scope':scope,'condition':condition,
                'severity':severity,'epoch':epoch,'split':'validation','source_file':source}
        for name,data in report.items():
            if not isinstance(data,dict):continue
            classes.append({**prefix,'class_or_average':name,'precision':data['precision'],'recall':data['recall'],
                            'f1':data['f1-score'],'support':data['support']})
        for i,name in enumerate(names):
            for j,predicted in enumerate(names):
                matrices.append({**prefix,'true_class_id':i,'true_class':name,'predicted_class_id':j,
                                 'predicted_class':predicted,'count':matrix[i][j]})
        for j,name in enumerate(names):
            predictions.append({**prefix,'class_id':j,'class_name':name,
                                'predicted_count':sum(matrix[i][j] for i in range(10)),
                                'total_count':sum(map(sum,matrix)),'derivation':'confusion matrix column sum'})
    for seed in SEEDS:
        for model in MODELS:
            for mode in MODES:
                cell=cells[str(seed)][model][mode];run=REPORT/f'seed_{seed}'/model/('unaugmented' if mode=='off' else 'quality_augmented')
                config=load(run/'config.json');summary=load(run/'summary.json');history=summary['history'];best=-1;stale=0;best_epoch=None
                for row in history:
                    epoch=row['epoch'];path=run/f'epoch_{epoch:02}.json';rec=load(path)
                    if rec['row']!=row:raise ValueError(f'History mismatch: {path}')
                    expected=[r for r in epoch_csv if int(r['seed'])==seed and r['model']==model and r['augmentation']==mode and int(r['epoch'])==epoch]
                    if len(expected)!=1 or expected[0]['sha256']!=rec['sha256']:raise ValueError(f'Epoch CSV mismatch: {path}')
                    for key,value in row.items():
                        if Decimal(expected[0][key])!=Decimal(value):raise ValueError(f'Epoch field mismatch: {path} {key}')
                    if row['macro_f1']>best:best=row['macro_f1'];best_epoch=epoch;stale=0
                    else:stale+=1
                    metrics=rec['metrics'];add_details(seed,model,mode,'epoch_validation','clean',0,epoch,str(path.relative_to(ROOT)).replace('\\','/'),metrics['classification_report'],metrics['confusion_matrix']);epoch_count+=1
                if best_epoch!=cell['epoch'] or best!=summary['best_validation_macro_f1']:raise ValueError(f'Selection mismatch: {run}')
                best_record=load(run/f'epoch_{best_epoch:02}.json');metrics=best_record['metrics'];macro=metrics['classification_report']['macro avg'];row=best_record['row']
                selected.append({'seed':seed,'model':model,'augmentation':mode,'split':'validation','selected_epoch':best_epoch,
                    'completed_epochs':len(history),'accuracy':row['accuracy'],'macro_precision':macro['precision'],
                    'macro_recall':macro['recall'],'macro_f1':row['macro_f1'],'weighted_f1':row['weighted_f1'],
                    'mean_corrupted_macro_f1':cell['mean_corrupted_macro_f1'],'checkpoint':best_record['checkpoint'],
                    'checkpoint_sha256':best_record['sha256'],'parameter_count':cell['parameter_count'],
                    'source_file':str((run/f'epoch_{best_epoch:02}.json').relative_to(ROOT)).replace('\\','/')})
                stop=('patience_and_budget' if stale>=4 and len(history)==12 else 'patience' if stale>=4 else 'epoch_budget' if len(history)==12 else 'incomplete')
                runs.append({'seed':seed,'model':model,'augmentation':mode,'split':'validation','completed_epochs':len(history),
                    'selected_epoch':best_epoch,'stale_epochs_at_end':stale,'patience_epochs':4,'max_epochs':12,
                    'stop_condition_derived':stop,'training_seconds':sum(r['train_seconds'] for r in history),
                    'validation_seconds':sum(r['val_seconds'] for r in history),'wall_start':'','wall_end':'',
                    'summary_file':str((run/'summary.json').relative_to(ROOT)).replace('\\','/')})
                indices.append({'seed':seed,'model':model,'augmentation':mode,'config_path':str((run/'config.json').relative_to(ROOT)).replace('\\','/'),
                                'config_sha256':sha(run/'config.json'),'checkpoint':best_record['checkpoint'],'checkpoint_sha256':best_record['sha256'],
                                'architecture':config['architecture'],'selected_epoch':best_epoch,'parameter_count':cell['parameter_count']})
                robust=load(run/'validation_robustness.json');
                if robust['split']!='validation' or len(robust['conditions'])!=13:raise ValueError(f'Invalid robustness: {run}')
                for item in robust['conditions']:
                    kind=item['condition'];sev=item['severity'];matching=[r for r in robust_csv if int(r['seed'])==seed and r['model']==model and r['augmentation']==mode and r['condition']==kind and int(r['severity'])==sev]
                    if len(matching)!=1 or Decimal(matching[0]['accuracy'])!=item['accuracy'] or Decimal(matching[0]['macro_f1'])!=item['macro_f1']:raise ValueError(f'Robustness CSV mismatch: {run} {kind} {sev}')
                    add_details(seed,model,mode,'robustness',kind,sev,best_epoch,str((run/'validation_robustness.json').relative_to(ROOT)).replace('\\','/'),item['per_class'],item['confusion_matrix']);robust_count+=1
                gen=load(run/'generalization.json')
                if gen['split']!='validation' or gen['checkpoint_sha256']!=best_record['sha256'] or len(gen['conditions'])!=2:raise ValueError(f'Invalid generalization: {run}')
                for item in gen['conditions']:
                    source=str((run/'generalization.json').relative_to(ROOT)).replace('\\','/');kind=item['condition']
                    general.append({'seed':seed,'model':model,'augmentation':mode,'split':'validation','condition':kind,'parameter':item['value'],
                                    'n_samples':item['n_samples'],'accuracy':item['accuracy'],'macro_f1':item['macro_f1'],'source_file':source})
                    add_details(seed,model,mode,'generalization',kind,item['value'],best_epoch,source,item['classification_report'],item['confusion_matrix']);general_count+=1
    for metric,models in f['cell_statistics'].items():
        for model,modes in models.items():
            for mode,item in modes.items():
                for seed,value in item['per_seed'].items():stats.append({'metric':metric,'model':model,'augmentation':mode,'seed':seed,
                    'value':value,'mean':item['mean'],'sample_stddev':item['sample_stddev'],'n_seeds':3,'source_file':'reports/experiments/experiment9b/factorial_results.json'})
    for metric,pairs in f['factorial_effects'].items():
        for effect,item in pairs.items():
            for seed,value in item['per_seed'].items():effects.append({'metric':metric,'effect':effect,'seed':seed,'difference':value,
                'mean_difference':item['mean'],'sample_stddev':item['sample_stddev'],'n_seeds':3,'source_file':'reports/experiments/experiment9b/factorial_results.json'})
    assert (epoch_count,robust_count,general_count)==(143,156,24)
    OUT.mkdir(parents=True)
    for name,rows in [('selected_checkpoint_metrics.csv',selected),('per_class_metrics.csv',classes),('confusion_matrices.csv',matrices),
                      ('prediction_distributions.csv',predictions),('generalization_metrics.csv',general),('multiseed_statistics.csv',stats),
                      ('factorial_effects.csv',effects),('execution_timeline.csv',runs),('run_index.csv',indices)]:write_csv(name,rows)
    log=ROOT/'data/cache/verification/experiment9b_runs/run_20261220_215513_053.log'
    lines=log.read_text(encoding='utf-8-sig').splitlines()
    def timestamp(line):
        match=re.match(r'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]',line)
        if not match:raise ValueError('Missing execution log timestamp')
        return datetime.strptime(match.group(1),'%Y-%m-%d %H:%M:%S')
    start=timestamp(lines[0]);end=timestamp(lines[-1])
    if 'EXPERIMENT 9B COMPLETE' not in lines[-1]:raise ValueError('Missing completion marker')
    timeline={'source_log':str(log.relative_to(ROOT)).replace('\\','/'),'start_local':start.isoformat(),
              'end_local':end.isoformat(),'timezone':'Asia/Calcutta (environment; log has no UTC offset)',
              'wall_seconds':int((end-start).total_seconds()),'start_and_end_precision':'one second',
              'per_run_wall_timestamps':None,'note':'Raw execution logs remain Git-ignored and are included in the local backup.'}
    with (OUT/'production_timeline.json').open('x',encoding='utf-8') as stream:json.dump(timeline,stream,indent=2)
    config=load(REPORT/'seed_42/baseline/unaugmented/config.json')
    hardware=next(line for line in lines if line.startswith('Environment verified: '))
    gpu=hardware.removeprefix('Environment verified: ').split(' dataset, split and initialization hashes')[0]
    protocol=load(ROOT/'reports/experiments/experiment8/protocol.json')
    environment={'source_config':'reports/experiments/experiment9b/seed_42/baseline/unaugmented/config.json',
                 'source_log':str(log.relative_to(ROOT)).replace('\\','/'),
                 'python':config['python'],'torch':config['torch'],'torchvision':config['torchvision'],
                 'gpu_from_log':gpu,'dataset_sha256_recorded':protocol['dataset_sha256'],
                 'split_sha256_recorded':protocol['split_sha256'],'source_dataset_hash':'reports/experiments/experiment8/protocol.json',
                 'operating_system':'Windows 11 (user environment; not separately recorded in per-run config)',
                 'per_run_configurations':'consolidated/run_index.csv',
                 'note':'No production GPU utilization, temperature, total system RAM, paging or disk telemetry was recorded.'}
    with (OUT/'environment.json').open('x',encoding='utf-8') as stream:json.dump(environment,stream,indent=2)
    verify={'epoch_records_checked':epoch_count,'robustness_conditions_checked':robust_count,'generalization_conditions_checked':general_count,
            'row_counts':{'selected_checkpoint_metrics':len(selected),'per_class_metrics':len(classes),'confusion_matrices':len(matrices),
                          'prediction_distributions':len(predictions),'generalization_metrics':len(general),'multiseed_statistics':len(stats),
                          'factorial_effects':len(effects),'execution_timeline':len(runs),'run_index':len(indices)},
            'limitations':['CSV exports index authoritative JSON; missing production resource telemetry is not estimated.',
                           'Per-run wall timestamps were not recorded; epoch durations are saved.',
                           'Original checkpoint bytes and source data are not loaded by this script.']}
    with (OUT/'generation_verification.json').open('x',encoding='utf-8') as stream:json.dump(verify,stream,indent=2)
    print(json.dumps(verify,indent=2))


if __name__=='__main__':main()
