#!/usr/bin/env python
"""Verify and report existing Experiment 11 records without model inference."""
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/experiments/experiment11'


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    multi=read(ROOT/'reports/experiments/experiment11_multiseed/comparison.json')
    ens=read(ROOT/'reports/experiments/experiment11_multiseed_ensemble/results.json')
    old10=ROOT/'reports/experiments/experiment10/results.json'; old11=ROOT/'reports/experiments/experiment11_ensemble/results.json'
    ten=read(old10);eleven=read(old11); split=ROOT/'data/splits/split_seed42.json'
    assert digest(split)=='050566a52760d19d8656d5f78244a7d6b8293ac00ab2412e78089050a982e5e5'
    assert ens['split']==multi['split']=='validation' and ens['validation_indices']==read(split)['indices']['validation']==ten['validation_indices']==eleven['validation_indices']
    assert ens['labels']==ten['labels']==eleven['labels'] and len(set(ens['validation_indices']))==1774
    assert ens['source_hashes']=={'experiment10_sha256':digest(old10),'experiment11_ensemble_sha256':digest(old11),
                                  'comparison_sha256':digest(ROOT/'reports/experiments/experiment11_multiseed/comparison.json')}
    for seed in (42,43,44):
        directory=REPORT/f'seed_{seed}/quality_augmented';summary=read(directory/'summary.json');history=summary['history']
        best=max(history,key=lambda x:x['macro_f1']);cell=multi['cells'][str(seed)]['efficientnet']
        assert len(history)==summary['completed_epochs'] and best['epoch']==cell['epoch'] and best['macro_f1']==summary['best_validation_macro_f1']
        for row in history:
            rec=read(directory/f"epoch_{row['epoch']:02}.json");assert rec['row']==row and digest(ROOT/rec['checkpoint'])==rec['sha256']
        for name in ('efficientnet','baseline','spatial_region'):
            r=multi['cells'][str(seed)][name];assert digest(ROOT/r['checkpoint'])==r['sha256']
            source=directory if name=='efficientnet' else ROOT/f'reports/experiments/experiment9b/seed_{seed}/{name}/quality_augmented'
            record=read(source/f"epoch_{r['epoch']:02}.json");m=record['metrics']
            assert record['sha256']==r['sha256'] and r['accuracy']==m['accuracy'] and r['macro_f1']==m['macro_f1'] and r['per_class']==m['classification_report'] and r['confusion_matrix']==m['confusion_matrix']
    lookup={(r['mode'],r['name']):r for r in ens['results']}; base={(r['mode'],r['name']):r for r in ten['results']}; previous={(r['mode'],r['name']):r for r in eleven['results']}
    assert len(lookup)==len(ens['results'])==18
    labels=np.array(ens['labels'])
    for (mode,name),r in lookup.items():
        p=np.array(r['probabilities']);pred=np.array(r['predictions']);m=r['metrics'];assert p.shape==(1774,10) and np.isfinite(p).all() and np.allclose(p.sum(1),1) and np.array_equal(p.argmax(1),pred) and r['n_predictions']==1774 and r['prediction_coverage']==1
        vals=[lookup[(mode,n)]['probabilities'] if n.startswith('efficientnet_') else base[(mode,n)]['probabilities'] for n in r['members']]
        assert np.allclose(p,np.mean(vals,axis=0),rtol=1e-12,atol=1e-12)
        assert abs(accuracy_score(labels,pred)-m['accuracy'])<1e-12 and abs(f1_score(labels,pred,average='macro')-m['macro_f1'])<1e-12 and abs(f1_score(labels,pred,average='weighted')-m['classification_report']['weighted avg']['f1-score'])<1e-12
        assert np.array_equal(confusion_matrix(labels,pred,labels=range(10)),m['confusion_matrix'])
    for mode in ('identity','rotations4','dihedral8'):
        assert np.allclose(lookup[(mode,'seed42_pair')]['probabilities'],previous[(mode,'efficientnet_srf')]['probabilities'],rtol=1e-12,atol=1e-12)
    for model in ('efficientnet','baseline','spatial_region'):
        for metric in ('accuracy','macro_f1','weighted_f1'):
            vals=[multi['cells'][str(s)][model][metric] for s in (42,43,44)];out=multi['summary'][model][metric]
            assert abs(statistics.mean(vals)-out['mean'])<1e-12 and abs(statistics.stdev(vals)-out['sample_stddev'])<1e-12
    figdir=REPORT/'figures';figdir.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','svg'):fig.savefig(figdir/f'{name}.{ext}',dpi=170,bbox_inches='tight')
        plt.close(fig)
    models=('efficientnet','baseline','spatial_region');x=np.arange(3)
    fig,ax=plt.subplots(figsize=(8,5))
    for i,model in enumerate(models):
        vals=[100*multi['cells'][str(s)][model]['macro_f1'] for s in (42,43,44)]
        ax.errorbar(i,statistics.mean(vals),yerr=statistics.stdev(vals),fmt='o',capsize=5,color='C0');ax.scatter([i-.12,i,i+.12],vals,color='C1',zorder=3)
    ax.set_xticks(x,['EfficientNet','9B baseline','9B SRF']);ax.set_ylabel('Validation macro F1 (%)');ax.set_title('Selected checkpoints: seeds 42, 43, 44\nPoints = seeds; bars = sample SD');ax.grid(axis='y',alpha=.2);save(fig,'seed_comparison')
    groups=('efficientnet_42','efficientnet_43','efficientnet_44','efficientnet_three','efficientnet_srf_six','seed42_pair'); modes=('identity','rotations4','dihedral8');x=np.arange(len(groups))
    fig,ax=plt.subplots(figsize=(11,5))
    for i,mode in enumerate(modes):ax.bar(x+(i-1)*.25,[100*lookup[(mode,g)]['metrics']['macro_f1'] for g in groups],width=.25,label=mode)
    ax.set_xticks(x,groups,rotation=25,ha='right');ax.set_ylabel('Validation macro F1 (%)');ax.set_ylim(75,90);ax.legend();ax.set_title('Ensembles and test-time views: exploratory validation');save(fig,'ensemble_macro_f1')
    best=lookup[('rotations4','efficientnet_three')];fig,ax=plt.subplots(figsize=(9,6));classes=ens['class_names']; values=[100*best['metrics']['classification_report'][c]['f1-score'] for c in classes]
    ax.barh(range(10),values);ax.set_yticks(range(10),classes);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Validation F1 (%)');ax.set_title('Three EfficientNets, four rotations: per-class F1');save(fig,'per_class_f1')
    fig,ax=plt.subplots(figsize=(8,5))
    for mode in modes:
        rows=[lookup[(mode,g)] for g in groups];ax.scatter([r['inference_seconds'] for r in rows],[100*r['metrics']['macro_f1'] for r in rows],label=mode)
    ax.set_xlabel('Sequential composed inference time (s)');ax.set_ylabel('Validation macro F1 (%)');ax.set_title('Performance and inference cost');ax.legend();ax.grid(alpha=.2);save(fig,'cost_tradeoff')
    rows=['# Experiment 11: EfficientNet-B0 multi-seed and ensembles','','**Exploratory validation results.** The frozen validation split has been repeatedly examined, and the historical test split is not an untouched holdout. No independent external generalization or statistical significance is established.','','## Training protocol and selected checkpoints','','Three seeds use the Experiment 9B frozen splits, quality augmentation, 224-pixel normalization, batch 32, FP32, AdamW and validation macro-F1 selection. Architectures, pretrained recipes and native regularization differ; matched seed labels do not imply identical random draws.','','| Seed | Epoch | Accuracy % | Macro F1 % | Weighted F1 % | SHA-256 |','|---:|---:|---:|---:|---:|---|']
    for s in (42,43,44):
        r=multi['cells'][str(s)]['efficientnet'];rows.append(f"| {s} | {r['epoch']} | {100*r['accuracy']:.4f} | {100*r['macro_f1']:.4f} | {100*r['weighted_f1']:.4f} | `{r['sha256']}` |")
    rows+=['','## Matched control comparisons','','Differences are EfficientNet minus the seed-matched quality-augmented control, in percentage points. SD uses n-1.','','| Control | Metric | Seed 42 | Seed 43 | Seed 44 | Mean | Sample SD |','|---|---|---:|---:|---:|---:|---:|']
    for model in ('baseline','spatial_region'):
        for metric in ('accuracy','macro_f1','weighted_f1'):
            z=multi['efficientnet_minus_control'][model][metric];rows.append(f"| {model} | {metric} | {100*z['per_seed']['42']:+.4f} | {100*z['per_seed']['43']:+.4f} | {100*z['per_seed']['44']:+.4f} | {100*z['mean']:+.4f} | {100*z['sample_stddev']:.4f} |")
    rows+=['','All paired differences were positive for every seed and metric. This descriptive result does not prove an architecture-only effect.','','## Ensemble and view results','','| Configuration | Views | Accuracy % | Macro F1 % | Weighted F1 % | Inference seconds |','|---|---:|---:|---:|---:|---:|']
    for r in ens['results']:
        m=r['metrics'];rows.append(f"| {r['name']} | {r['view_count']} | {100*m['accuracy']:.4f} | {100*m['macro_f1']:.4f} | {100*m['classification_report']['weighted avg']['f1-score']:.4f} | {r['inference_seconds']:.3f} |")
    rows+=['','The three-EfficientNet ensemble with four rotations reached **87.3732% accuracy and 85.0551% macro F1**, the strongest observed configuration. It is an exploratory result on repeatedly examined validation, not an untouched test result. The earlier seed-42 EfficientNet/SRF pair with eight views scored 86.5840% and 84.2570%; it differs in model composition, count and views.','','## Per-class performance','','Best configuration precision, recall and F1; support counts validation images.','','| Class | Precision % | Recall % | F1 % | Support |','|---|---:|---:|---:|---:|']
    for cls in classes:
        v=best['metrics']['classification_report'][cls];rows.append(f"| {cls} | {100*v['precision']:.2f} | {100*v['recall']:.2f} | {100*v['f1-score']:.2f} | {int(v['support'])} |")
    rows+=['','Disturbed recall is 46.30%; tight and loose spiral F1 remain below barred spiral F1. Full-precision per-class reports, confusion matrices, probabilities and predictions are in the [ensemble source](../experiment11_multiseed_ensemble/results.json); all three-seed statistics and source reports are in the [multi-seed comparison](../experiment11_multiseed/comparison.json).','','## Computation and limitations','','Seed 42/43/44 training-loop durations were 1180.44/882.94/721.24 seconds. Peak recorded GPU allocation and reservation were 2.74/3.15 GiB. Main-process working sets exclude worker processes; production GPU utilization, temperature, system RAM and paging were not comprehensively recorded. The seed-42 run slowed considerably; its cause is not established.','','Ensemble times sum separately measured sequential member passes plus fusion and exclude checkpoint loading; they are not directly measured ensemble wall times. Saved members were timed in different runs. Synthetic view transformations and this single repeatedly examined dataset do not establish survey robustness, calibration or statistical significance.','','Figures: [seed comparison](figures/seed_comparison.png), [ensemble views](figures/ensemble_macro_f1.png), [per-class F1](figures/per_class_f1.png), and [cost tradeoff](figures/cost_tradeoff.png), each also available as SVG. Regenerate and verify from existing records with `python scripts/report_experiment11.py`; selected checkpoint files must be available for hash checks.']
    (REPORT/'SCIENTIFIC_REPORT.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    print('Verified 36 epoch checkpoints, selected controls, 18 probability averages and classification metrics; wrote report and four PNG/SVG figures.')


if __name__=='__main__':main()
