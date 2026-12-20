#!/usr/bin/env python
"""Consolidate saved Experiment 8/8B records; never train or run inference."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from galaxylens.labels import CLASS_NAMES

ROOT = Path('reports/experiments/experiment8b/consolidated')
EXPERIMENTS = ((42, Path('reports/experiments/experiment8')),
               (43, Path('reports/experiments/experiment8b/seed_43')),
               (44, Path('reports/experiments/experiment8b/seed_44')))
MODELS = ('baseline', 'global_control', 'spatial_region')
DATASET_SHA = '19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571'
SPLIT_SHA = '050566a52760d19d8656d5f78244a7d6b8293ac00ab2412e78089050a982e5e5'


def load(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return json.load(f, parse_float=Decimal)


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def write_csv(name, rows):
    if not rows: raise ValueError(f'No rows for {name}')
    keys = list(rows[0])
    if any(list(row) != keys for row in rows): raise ValueError(f'Inconsistent schema: {name}')
    path = ROOT/name
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    with path.open(encoding='utf-8', newline='') as f:
        actual = list(csv.DictReader(f))
    expected = [{k: '' if v is None else str(v) for k, v in row.items()} for row in rows]
    if actual != expected: raise ValueError(f'CSV round-trip mismatch: {name}')
    return keys


def numeric_leaves(value, pointer=''):
    if isinstance(value, dict):
        for k, v in value.items():
            escaped = str(k).replace('~','~0').replace('/','~1')
            yield from numeric_leaves(v, pointer+'/'+escaped)
    elif isinstance(value, list):
        for i, v in enumerate(value): yield from numeric_leaves(v, pointer+'/'+str(i))
    elif isinstance(value, (int, Decimal)) and not isinstance(value, bool):
        yield pointer, value


def main():
    if ROOT.exists(): raise FileExistsError(f'Refusing to overwrite existing output: {ROOT}')
    if sha('data/splits/split_seed42.json') != SPLIT_SHA: raise ValueError('Frozen split checksum mismatch')
    protocol = load('reports/experiments/experiment8/protocol.json')
    if protocol['dataset_sha256'].lower() != DATASET_SHA or protocol['split_sha256'] != SPLIT_SHA:
        raise ValueError('Recorded dataset or split hash mismatch')
    epoch_rows=[]; selected_rows=[]; per_class=[]; matrix_rows=[]; distribution=[]; robustness=[]; ablations=[]; efficiency=[]
    manifest=[]; configs={}; missing=[]; anomalies=[]

    def metrics_records(metrics, *, experiment, seed, model, scope, condition, severity, epoch, source):
        common={'experiment':experiment,'seed':seed,'model':model,'scope':scope,'condition':condition,
                'severity':severity,'epoch':epoch,'source_file':str(source).replace('\\','/')}
        for label, values in metrics.get('classification_report', metrics.get('per_class', {})).items():
            if isinstance(values, dict):
                per_class.append({**common,'class_or_average':label,'precision':values.get('precision'),
                                  'recall':values.get('recall'),'f1':values.get('f1-score'),'support':values.get('support')})
        if 'confusion_matrix' in metrics:
            matrix=metrics['confusion_matrix']
            if len(matrix)!=10 or any(len(row)!=10 for row in matrix): raise ValueError(f'Invalid matrix: {source}')
            for i, row in enumerate(matrix):
                for j, count in enumerate(row):
                    matrix_rows.append({**common,'matrix_kind':'true_vs_predicted','row_class_id':i,
                                        'row_class':CLASS_NAMES[i],'column_class_id':j,'column_class':CLASS_NAMES[j],'count':count})
            total=sum(map(sum,matrix))
            for j, label in enumerate(CLASS_NAMES):
                count=sum(row[j] for row in matrix)
                distribution.append({**common,'class_id':j,'class_name':label,'predicted_count':count,
                                     'total_count':total,'derivation':'column sum of saved confusion matrix'})
                if scope=='robustness' and condition=='resolution' and severity==3 and count > Decimal('0.9')*total:
                    anomalies.append({'experiment':experiment,'seed':seed,'model':model,'condition':'resolution_3',
                                      'class_id':j,'predicted_count':count,'total_count':total,
                                      'note':'More than 90% of predictions in one class; cause not determined.'})

    for seed, base in EXPERIMENTS:
        experiment='experiment8' if seed==42 else 'experiment8b'
        for model in MODELS:
            report=base/model; cfg=load(report/'config.json'); summary=load(report/'summary.json'); history=summary['history']
            configs[f'{experiment}/seed_{seed}/{model}']=cfg
            if cfg['seed']!=seed or len(history)!=summary['completed_epochs']: raise ValueError(f'Invalid configuration/history: {report}')
            selected=Path(summary['best_checkpoint']); best_epoch=max(history,key=lambda r:r['macro_f1'])['epoch']
            if selected.stem != f'epoch_{best_epoch:02}' or summary['best_validation_macro_f1'] != history[best_epoch-1]['macro_f1']:
                raise ValueError(f'Selection mismatch: {report}')
            if len(history)<cfg['epochs'] and len(history)-best_epoch < cfg['patience']:
                raise ValueError(f'Incomplete run without early-stopping evidence: {report}')
            stop_reason='early_stopping' if len(history)<cfg['epochs'] else 'epoch_budget'
            for row in history:
                epoch=row['epoch']; source=report/f'epoch_{epoch:02}.json'; record=load(source)
                if record['row'] != row: raise ValueError(f'History mismatch: {source}')
                checkpoint=Path(record['checkpoint'])
                if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
                digest=sha(checkpoint)
                if digest != record['sha256']: raise ValueError(f'Checkpoint hash mismatch: {checkpoint}')
                item={'experiment':experiment,'seed':seed,'model':model,'architecture':cfg['architecture'],'epoch':epoch,
                      'train_loss':row.get('train_loss'),'validation_loss':row.get('val_loss'),'validation_accuracy':row.get('accuracy'),
                      'macro_f1':row.get('macro_f1'),'weighted_f1':row.get('weighted_f1'),
                      'train_seconds':row.get('train_seconds'),'validation_seconds':row.get('val_seconds'),
                      'train_images_per_second':row.get('train_images_per_second'),'validation_images_per_second':row.get('val_images_per_second'),
                      'peak_allocated_bytes':row.get('peak_allocated_bytes'),'peak_reserved_bytes':row.get('peak_reserved_bytes'),
                      'peak_process_working_set_bytes':row.get('peak_process_working_set_bytes'),'optimizer':cfg.get('optimizer'),
                      'learning_rate':cfg.get('lr'),'weight_decay':cfg.get('weight_decay'),'batch_size':cfg.get('batch_size'),
                      'early_stopping_patience_epochs':cfg.get('patience'),'planned_epochs':cfg.get('epochs'),
                      'completed_epochs':len(history),'stop_reason_derived':stop_reason,'selection_metric':cfg.get('selection'),
                      'is_selected':epoch==best_epoch,'parameter_count':summary['parameter_count'],
                      'checkpoint_path':str(checkpoint).replace('\\','/'),'checkpoint_size_bytes':checkpoint.stat().st_size,
                      'checkpoint_sha256':digest,'source_epoch_json':str(source).replace('\\','/')}
                for key,value in item.items():
                    if value is None: missing.append({'source':str(source),'field':key})
                epoch_rows.append(item)
                if epoch==best_epoch: selected_rows.append(item.copy())
                manifest.append({'experiment':experiment,'seed':seed,'model':model,'architecture':cfg['architecture'],'epoch':epoch,
                                 'selected':epoch==best_epoch,'path':item['checkpoint_path'],'size_bytes':item['checkpoint_size_bytes'],
                                 'sha256':digest,'source_epoch_json':item['source_epoch_json']})
                efficiency.append({k:item[k] for k in ('experiment','seed','model','epoch','train_seconds','validation_seconds',
                    'train_images_per_second','validation_images_per_second','peak_allocated_bytes','peak_reserved_bytes',
                    'peak_process_working_set_bytes','parameter_count','source_epoch_json')})
                metrics_records(record['metrics'],experiment=experiment,seed=seed,model=model,scope='epoch_validation',condition='',severity='',epoch=epoch,source=source)
            robust_path=report/'validation_robustness.json'; rob=load(robust_path)
            if rob['split']!='validation' or len(rob['conditions'])!=13: raise ValueError(f'Invalid robustness report: {robust_path}')
            for entry in rob['conditions']:
                matrix=entry['confusion_matrix']; n=sum(map(sum,matrix)); diag=sum(matrix[i][i] for i in range(10))
                if n!=1774 or abs(Decimal(diag)/Decimal(n)-entry['accuracy']) > Decimal('1e-12'):
                    raise ValueError(f'Robustness accuracy inconsistent: {robust_path}')
                robustness.append({'experiment':experiment,'seed':seed,'model':model,'condition':entry['condition'],'severity':entry['severity'],
                                   'n_samples':entry['n_samples'],'accuracy':entry['accuracy'],'macro_f1':entry['macro_f1'],
                                   'corruption_seed':rob['seed'],'checkpoint_path':item['checkpoint_path'] if best_epoch==epoch else str(selected).replace('\\','/'),
                                   'source_file':str(robust_path).replace('\\','/')})
                metrics_records(entry,experiment=experiment,seed=seed,model=model,scope='robustness',condition=entry['condition'],severity=entry['severity'],epoch=best_epoch,source=robust_path)
            if model=='spatial_region':
                apath=Path('reports/experiments/experiment8/regional_ablation.json') if seed==42 else report/'regional_ablation.json'
                a=load(apath)
                for region, entry in a['conditions'].items():
                    m=entry['metrics']; perf=entry.get('inference',{})
                    ablations.append({'experiment':experiment,'seed':seed,'model':model,'region_zeroed':region,
                                      'accuracy':m['accuracy'],'macro_f1':m['macro_f1'],
                                      'weighted_f1':m['classification_report']['weighted avg']['f1-score'],
                                      'prediction_changes':entry['prediction_changes'],'accuracy_change':entry['accuracy_change'],
                                      'macro_f1_change':entry['macro_f1_change'],'inference_seconds':perf.get('seconds'),
                                      'inference_images_per_second':perf.get('images_per_second'),
                                      'peak_allocated_bytes':perf.get('peak_allocated_bytes'),'peak_reserved_bytes':perf.get('peak_reserved_bytes'),
                                      'source_file':str(apath).replace('\\','/')})
                    if not perf: missing.append({'source':str(apath),'field':'ablation inference timing and GPU memory'})
                    metrics_records(m,experiment=experiment,seed=seed,model=model,scope='ablation',condition=region,severity='',epoch=best_epoch,source=apath)
                    trans=entry['prediction_transition_matrix']; total=sum(map(sum,trans))
                    if total!=1774 or total-sum(trans[i][i] for i in range(10))!=entry['prediction_changes']:
                        raise ValueError(f'Ablation transition mismatch: {apath} {region}')
                    common={'experiment':experiment,'seed':seed,'model':model,'scope':'ablation','condition':region,
                            'severity':'','epoch':best_epoch,'source_file':str(apath).replace('\\','/')}
                    for i, row in enumerate(trans):
                        for j, count in enumerate(row):
                            matrix_rows.append({**common,'matrix_kind':'prediction_before_vs_after','row_class_id':i,
                                                'row_class':CLASS_NAMES[i],'column_class_id':j,'column_class':CLASS_NAMES[j],'count':count})

    if len(epoch_rows)!=104 or len([x for x in epoch_rows if x['seed']!=42])!=68: raise ValueError('Unexpected epoch count')
    comparison=load('reports/experiments/experiment8b/comparison.json'); stats=[]; paired=[]
    for model, metrics in comparison['models'].items():
        for metric, value in metrics.items():
            for seed, score in value['per_seed'].items():
                stats.append({'model':model,'metric':metric,'seed':seed,'value':score,'mean':value['mean'],
                              'sample_stddev':value['sample_stddev'],'source_file':'reports/experiments/experiment8b/comparison.json'})
    for pair, metrics in comparison['paired_differences'].items():
        for metric, value in metrics.items():
            for seed, score in value['per_seed'].items():
                paired.append({'comparison':pair,'metric':metric,'seed':seed,'difference':score,'mean_difference':value['mean'],
                               'sample_stddev':value['sample_stddev'],'source_file':'reports/experiments/experiment8b/comparison.json'})

    source_files=sorted(set(Path('reports/experiments/experiment8').rglob('*.json')) |
                        {p for p in Path('reports/experiments/experiment8b').rglob('*.json') if ROOT not in p.parents})
    all_numeric=[]; source_manifest=[]
    for path in source_files:
        data=load(path); source=str(path).replace('\\','/'); source_manifest.append({'path':source,'size_bytes':path.stat().st_size,'sha256':sha(path)})
        for pointer, value in numeric_leaves(data): all_numeric.append({'source_file':source,'json_pointer':pointer,'value':value})

    log_rows=[]; log_lines=[]
    for group in ('experiment8_runs','experiment8b_runs'):
        for path in sorted((Path('data/cache/verification')/group).glob('*.log')):
            content=path.read_text(encoding='utf-8-sig',errors='strict'); lines=content.splitlines()
            timestamps=re.findall(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]',content)
            terminal=any(re.search(r'Plan complete|completed\. No commits|STOPPED:',line,re.I) for line in lines)
            start=timestamps[0] if timestamps else None; end=timestamps[-1] if timestamps and terminal else None
            duration=(datetime.fromisoformat(end)-datetime.fromisoformat(start)).total_seconds() if start and end else None
            if not terminal: missing.append({'source':str(path),'field':'execution terminal timestamp / outcome'})
            log_rows.append({'log_group':group,'source_file':str(path).replace('\\','/'),'size_bytes':path.stat().st_size,
                             'sha256':sha(path),'first_timestamp_local':start,'terminal_timestamp_local':end,
                             'observed_duration_seconds':duration,'terminal_event_observed':terminal})
            for i,line in enumerate(lines,1):
                log_lines.append({'source_file':str(path).replace('\\','/'),'line_number':i,'raw_line':line})
                if re.search(r'(?i)warning|traceback|exception|\bfail(?:ed|ure)?\b|\bstopped:',line):
                    anomalies.append({'source':str(path).replace('\\','/'),'line_number':i,'log_line':line})
    if not log_rows: raise ValueError('No execution logs found')
    ROOT.mkdir(parents=True)
    tables={'all_epoch_metrics.csv':epoch_rows,'selected_checkpoint_metrics.csv':selected_rows,
            'per_class_metrics.csv':per_class,'confusion_matrices.csv':matrix_rows,
            'robustness_metrics.csv':robustness,'regional_ablation_metrics.csv':ablations,
            'computational_efficiency.csv':efficiency,'prediction_distributions.csv':distribution,
            'multiseed_statistics.csv':stats,'paired_comparisons.csv':paired,'all_numeric_values.csv':all_numeric,
            'execution_logs.csv':log_rows,'log_lines.csv':log_lines}
    schemas={name:write_csv(name,rows) for name,rows in tables.items()}
    for name, obj in [('checkpoint_manifest.json',manifest),('source_manifest.json',source_manifest),
                      ('environment.json',{'dataset_sha256_recorded':DATASET_SHA,'split_sha256_verified':SPLIT_SHA,
                          'training_configs':configs,'protocol':protocol,'log_timestamps_timezone':'Asia/Calcutta (user environment; no offset in log)',
                          'note':'Only values recorded in the source configurations are attributed to the training runs.'}),
                      ('verification_report.json',{'epoch_count':len(epoch_rows),'historical_seed42_epochs':36,'new_seed43_44_epochs':68,
                          'checkpoint_count':len(manifest),'json_source_count':len(source_files),'log_count':len(log_rows),
                          'table_row_counts':{k:len(v) for k,v in tables.items()},'checkpoint_hash_mismatches':0,
                          'missing_values':missing,'anomalies':anomalies,'limitations':['JSON is authoritative; derived distributions are column sums.',
                          'Per-model wall-clock start/end times were not recorded; only whole-log timestamps are available.',
                          'No inference or training was run during consolidation.']})]:
        with (ROOT/name).open('x',encoding='utf-8') as f:
            json.dump(obj,f,indent=2,default=lambda v: str(v) if isinstance(v,Decimal) else TypeError(type(v)))
    descriptions={'experiment':'experiment8 for seed 42; experiment8b for seeds 43 and 44',
                  'seed':'training random seed; frozen split is unchanged','model':'baseline, global_control, or spatial_region',
                  'architecture':'checkpoint architecture identifier','epoch':'one-based completed epoch',
                  'train_loss':'mean training cross-entropy loss','validation_loss':'mean validation cross-entropy loss',
                  'validation_accuracy':'validation accuracy as a proportion','accuracy':'accuracy as a proportion',
                  'macro_f1':'unweighted mean class F1, proportion','weighted_f1':'support-weighted class F1, proportion',
                  'train_seconds':'training loop duration in seconds','validation_seconds':'validation loop duration in seconds',
                  'train_images_per_second':'training samples divided by training loop seconds',
                  'validation_images_per_second':'validation samples divided by validation loop seconds',
                  'peak_allocated_bytes':'peak allocated CUDA memory in bytes','peak_reserved_bytes':'peak reserved CUDA memory in bytes',
                  'peak_process_working_set_bytes':'peak process working set in bytes',
                  'checkpoint_path':'repository-relative checkpoint path','checkpoint_size_bytes':'actual checkpoint size in bytes',
                  'checkpoint_sha256':'SHA-256 of actual checkpoint, checked against epoch JSON',
                  'source_file':'repository-relative source record path','source_epoch_json':'authoritative per-epoch JSON path',
                  'json_pointer':'RFC 6901 pointer to a numeric source value','value':'unrounded source numeric value',
                  'scope':'epoch_validation, robustness, or ablation','condition':'corruption or region-zeroing condition',
                  'severity':'corruption severity, clean is 0; empty for other scopes',
                  'class_or_average':'original class name, macro avg, or weighted avg',
                  'precision':'class precision as a proportion','recall':'class recall as a proportion',
                  'f1':'class F1 as a proportion','support':'number of true examples',
                  'prediction_changes':'count of changed predictions after feature zeroing',
                  'accuracy_change':'ablated minus clean accuracy, proportion','macro_f1_change':'ablated minus clean macro F1, proportion',
                  'sample_stddev':'sample standard deviation across three seeds (n-1 denominator)',
                  'difference':'left model minus right model for the same seed',
                  'mean_difference':'mean of same-seed paired differences',
                  'stop_reason_derived':'derived from completed epochs vs configured budget; see limitations',
                  'first_timestamp_local':'first recorded timestamp in user local time; offset not recorded',
                  'terminal_timestamp_local':'last timestamp only if explicit completion/stop is present',
                  'observed_duration_seconds':'difference between first and terminal timestamps, seconds',
                  'raw_line':'full unmodified decoded line of the original log'}
    lines=['# Data dictionary','','Original JSON reports remain authoritative; no values were rounded for these machine-readable exports. Empty cells mean missing or not applicable, never zero. All timestamps are local time without an offset in the source. CSV values use decimal source representations; matrices and distributions identify whether values are source counts or derived column sums.','',
           '`clean_macro_f1` is validation macro F1 under the clean condition. `mean_corrupted_macro_f1` is the equally weighted arithmetic mean of macro F1 across the 12 non-clean corruption conditions. Paired differences subtract the right-hand model from the left-hand model for the same seed. Sample standard deviation uses n-1. These are proportions; multiply by 100 for percentage points. Feature-zeroing is an intervention that can introduce distribution shift and does not establish causality.','']
    for name, keys in schemas.items():
        lines += [f'## {name}','','| Column | Meaning / unit |','|---|---|']
        for key in keys:
            description=descriptions.get(key, {'optimizer':'optimizer name from configuration','learning_rate':'configured learning rate',
                'weight_decay':'configured optimizer weight decay','batch_size':'training batch size','parameter_count':'trainable parameter count',
                'early_stopping_patience_epochs':'configured patience in epochs','planned_epochs':'maximum configured epochs',
                'completed_epochs':'number of recorded epochs','selection_metric':'checkpoint selection rule',
                'is_selected':'whether epoch is the selected checkpoint','checkpoint_size_bytes':'checkpoint size in bytes',
                'matrix_kind':'row/column meaning of the saved count matrix','row_class_id':'row class index 0–9',
                'row_class':'row class name','column_class_id':'column class index 0–9','column_class':'column class name',
                'count':'number of examples in matrix cell','class_id':'class index 0–9','class_name':'class name',
                'predicted_count':'number predicted as this class','total_count':'number of examples',
                'derivation':'method used to derive this distribution','n_samples':'number of validation samples',
                'corruption_seed':'base corruption seed; dataset index added by evaluator','region_zeroed':'zeroed spatial feature group',
                'inference_seconds':'ablated inference duration in seconds if recorded','inference_images_per_second':'ablated inference throughput if recorded',
                'metric':'name of primary comparison metric','mean':'mean across the three seeds','comparison':'left_minus_right paired model name',
                'log_group':'source execution-log directory','size_bytes':'source file size in bytes','sha256':'SHA-256 of source log',
                'terminal_event_observed':'whether an explicit terminal message was found','line_number':'one-based original log line number'}.get(key))
            if description is None: raise ValueError(f'Undocumented column: {name} {key}')
            lines.append(f'| `{key}` | {description} |')
        lines.append('')
    (ROOT/'DATA_DICTIONARY.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'epoch_count':len(epoch_rows),'historical':36,'new':68,'tables':{k:len(v) for k,v in tables.items()},
                      'missing_values':len(missing),'anomalies':len(anomalies)},indent=2),flush=True)


if __name__ == '__main__': main()
