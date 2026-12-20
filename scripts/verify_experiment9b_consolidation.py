#!/usr/bin/env python
"""Independently compare all 9B tabular records to authoritative JSON sources."""
import argparse
import csv
import hashlib
import json
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/experiments/experiment9b'; OUT=REPORT/'consolidated'


@lru_cache(maxsize=None)
def load(path):
    with (ROOT/path).open(encoding='utf-8-sig') as f:return json.load(f,parse_float=Decimal)


def table(name):
    with (OUT/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def source(row):
    data=load(row['source_file']);scope=row['scope']
    if scope=='epoch_validation':return data['metrics']['classification_report'],data['metrics']['confusion_matrix']
    if scope=='robustness':
        items=[x for x in data['conditions'] if x['condition']==row['condition'] and str(x['severity'])==row['severity']]
        assert len(items)==1;return items[0]['per_class'],items[0]['confusion_matrix']
    if scope=='generalization':
        items=[x for x in data['conditions'] if x['condition']==row['condition'] and str(x['value'])==row['severity']]
        assert len(items)==1;return items[0]['classification_report'],items[0]['confusion_matrix']
    raise ValueError('Unexpected scope '+scope)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--backup-manifest');args=parser.parse_args()
    selected=table('selected_checkpoint_metrics.csv');cl=table('per_class_metrics.csv');mat=table('confusion_matrices.csv')
    pred=table('prediction_distributions.csv');gen=table('generalization_metrics.csv');stats=table('multiseed_statistics.csv')
    effects=table('factorial_effects.csv');runs=table('execution_timeline.csv');index=table('run_index.csv')
    assert [len(x) for x in (selected,cl,mat,pred,gen,stats,effects,runs,index)]==[12,3564,32300,3230,24,72,126,12,12]
    seen=set()
    for r in cl:
        report,_=source(r);name=r['class_or_average'];v=report[name]
        key=(r['source_file'],r['scope'],r['condition'],r['severity'],r['class_or_average'])
        assert key not in seen;seen.add(key)
        for col,original in [('precision','precision'),('recall','recall'),('f1','f1-score'),('support','support')]:assert Decimal(r[col])==v[original],key
    seen=set()
    for r in mat:
        report,matrix=source(r);names=[x for x in report if x not in ('accuracy','macro avg','weighted avg')]
        i,j=int(r['true_class_id']),int(r['predicted_class_id']);assert names[i]==r['true_class'] and names[j]==r['predicted_class'] and matrix[i][j]==int(r['count'])
        key=(r['source_file'],r['scope'],r['condition'],r['severity'],i,j);assert key not in seen;seen.add(key)
    seen=set()
    for r in pred:
        report,matrix=source(r);names=[x for x in report if x not in ('accuracy','macro avg','weighted avg')];j=int(r['class_id'])
        assert names[j]==r['class_name'] and int(r['predicted_count'])==sum(row[j] for row in matrix) and int(r['total_count'])==sum(map(sum,matrix))
        key=(r['source_file'],r['scope'],r['condition'],r['severity'],j);assert key not in seen;seen.add(key)
    for r in gen:
        data=load(r['source_file']);item=next(x for x in data['conditions'] if x['condition']==r['condition'])
        for k in ('parameter','accuracy','macro_f1'):
            assert Decimal(r[k])==item['value' if k=='parameter' else k]
        assert int(r['n_samples'])==item['n_samples'] and data['split']==r['split']=='validation'
    f=load('reports/experiments/experiment9b/factorial_results.json')
    for r in stats:
        a=f['cell_statistics'][r['metric']][r['model']][r['augmentation']]
        for column,key in [('value','per_seed'),('mean','mean'),('sample_stddev','sample_stddev')]:
            expected=a[key][r['seed']] if key=='per_seed' else a[key];assert Decimal(r[column])==expected
    for r in effects:
        a=f['factorial_effects'][r['metric']][r['effect']]
        assert Decimal(r['difference'])==a['per_seed'][r['seed']] and Decimal(r['mean_difference'])==a['mean'] and Decimal(r['sample_stddev'])==a['sample_stddev']
    for metric,models in f['cell_statistics'].items():
        for model,modes in models.items():
            for mode,a in modes.items():
                values=[f['cells'][seed][model][mode][metric] for seed in ('42','43','44')]
                mean=sum(values)/3;sd=(sum((v-mean)**2 for v in values)/2).sqrt()
                assert abs(mean-a['mean'])<Decimal('1e-14') and abs(sd-a['sample_stddev'])<Decimal('1e-14')
        for seed in ('42','43','44'):
            b0=f['cells'][seed]['baseline']['off'][metric];b1=f['cells'][seed]['baseline']['on'][metric]
            s0=f['cells'][seed]['spatial_region']['off'][metric];s1=f['cells'][seed]['spatial_region']['on'][metric]
            calculated={'augmentation':((b1-b0)+(s1-s0))/2,'architecture':((s0-b0)+(s1-b1))/2,
                        'interaction':(s1-s0)-(b1-b0),'baseline_augmentation':b1-b0,'srf_augmentation':s1-s0,
                        'unaugmented_architecture':s0-b0,'augmented_architecture':s1-b1}
            for effect,value in calculated.items():assert abs(value-f['factorial_effects'][metric][effect]['per_seed'][seed])<Decimal('1e-14')
    with (REPORT/'epoch_metrics.csv').open(encoding='utf-8',newline='') as stream:epochs=list(csv.DictReader(stream))
    assert len(epochs)==143
    for r in epochs:
        folder=REPORT/f"seed_{r['seed']}"/r['model']/('quality_augmented' if r['augmentation']=='on' else 'unaugmented')
        rec=load(str((folder/f"epoch_{int(r['epoch']):02}.json").relative_to(ROOT)).replace('\\','/'))
        for key,value in rec['row'].items():assert Decimal(r[key])==Decimal(value)
        assert r['sha256']==rec['sha256'] and r['checkpoint']==rec['checkpoint']
    for r in selected:
        data=load(r['source_file']);score=data['metrics']['classification_report']['macro avg'];row=data['row']
        for col,key in [('accuracy','accuracy'),('macro_f1','macro_f1'),('weighted_f1','weighted_f1')]:assert Decimal(r[col])==row[key]
        assert Decimal(r['macro_precision'])==score['precision'] and Decimal(r['macro_recall'])==score['recall'] and r['checkpoint_sha256']==data['sha256']
    for r in runs:
        history=load(r['summary_file'])['history'];assert sum(x['train_seconds'] for x in history)==Decimal(r['training_seconds'])
        assert sum(x['val_seconds'] for x in history)==Decimal(r['validation_seconds']) and len(history)==int(r['completed_epochs'])
    for r in index:
        with (ROOT/r['config_path']).open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==r['config_sha256']
    if args.backup_manifest:
        backup=json.loads(Path(args.backup_manifest).read_text(encoding='utf-8'))
        digests={x['relative_path']:x['sha256'] for x in backup['files']}
        for r in selected:
            assert digests[r['checkpoint'].replace('\\','/')]==r['checkpoint_sha256']
    result={'independent_comparison':'passed','epoch_rows':len(epochs),'selected_rows':len(selected),'per_class_rows':len(cl),'matrix_cells':len(mat),
            'prediction_distribution_rows':len(pred),'generalization_rows':len(gen),'statistics_rows':len(stats),
            'effect_rows':len(effects),'run_rows':len(runs),'index_rows':len(index),
            'selected_hashes_compared_to_independently_verified_backup':bool(args.backup_manifest)}
    path=OUT/'independent_verification.json'
    with path.open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
