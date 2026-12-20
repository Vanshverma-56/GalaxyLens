"""Render Experiment 8/8B validation figures from the preserved CSV exports.

Run from the repository root: python scripts/visualize_experiment8b.py
No model, dataset, checkpoint, or network access is required.
"""
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'reports/experiments/experiment8b/consolidated'
OUT = ROOT / 'reports/experiments/experiment8b/figures'
MODELS = ('baseline', 'global_control', 'spatial_region')
LABEL = {'baseline': 'Baseline', 'global_control': 'Global control', 'spatial_region': 'SRF'}
COLORS = {'baseline': '#2866a5', 'global_control': '#c06b21', 'spatial_region': '#8c409c'}
SEEDS = (42, 43, 44)

def read(name):
    with (DATA / (name + '.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def save(fig, name):
    fig.tight_layout()
    for suffix in ('png', 'svg'):
        fig.savefig(OUT / f'{name}.{suffix}', dpi=220, bbox_inches='tight')
    plt.close(fig)

def row(rows, **keys):
    matches = [r for r in rows if all(str(r[k]) == str(v) for k, v in keys.items())]
    if len(matches) != 1:
        raise ValueError(f'Expected one row for {keys}, found {len(matches)}')
    return matches[0]

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'figure.dpi': 120})
    epochs, selected = read('all_epoch_metrics'), read('selected_checkpoint_metrics')
    robust, ablation = read('robustness_metrics'), read('regional_ablation_metrics')
    classes, predictions = read('per_class_metrics'), read('prediction_distributions')
    for metrics, name, title in [(['train_loss', 'validation_loss'], 'loss_curves', 'Training and validation loss'),
                                  (['validation_accuracy', 'macro_f1'], 'validation_curves', 'Validation accuracy and macro F1')]:
        fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
        for i, metric in enumerate(metrics):
            for j, model in enumerate(MODELS):
                ax = axes[i, j]
                for seed in SEEDS:
                    rs = sorted((r for r in epochs if r['model'] == model and int(r['seed']) == seed), key=lambda r: int(r['epoch']))
                    ax.plot([int(r['epoch']) for r in rs], [float(r[metric]) for r in rs], marker='.', label=f'Seed {seed}')
                ax.set_title(LABEL[model]); ax.set_ylabel(metric.replace('_', ' ').title()); ax.set_xlabel('Epoch')
                ax.grid(alpha=.2)
        axes[0, 0].legend(); fig.suptitle(title + ' | frozen validation split')
        save(fig, name)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric in zip(axes, ('validation_accuracy', 'macro_f1', 'weighted_f1')):
        for i, model in enumerate(MODELS):
            vals = [float(row(selected, model=model, seed=seed)[metric]) for seed in SEEDS]
            ax.errorbar(i, mean(vals), yerr=stdev(vals), fmt='o', capsize=5, color=COLORS[model])
            ax.scatter([i-.12, i, i+.12], vals, marker='x', color=COLORS[model], zorder=3)
        ax.set_xticks(range(3), [LABEL[m] for m in MODELS], rotation=15); ax.set_title(metric.replace('_', ' ').title()); ax.grid(axis='y', alpha=.2)
    fig.suptitle('Clean validation: mean ± sample SD; crosses show seeds'); save(fig, 'clean_multiseed')
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    for ax, condition in zip(axes.flat, ('blur', 'resolution', 'noise', 'brightness')):
        for model in MODELS:
            for seed in SEEDS:
                clean = float(row(robust, model=model, seed=seed, condition='clean', severity=0)['macro_f1'])
                vals = [clean] + [float(row(robust, model=model, seed=seed, condition=condition, severity=s)['macro_f1']) for s in (1,2,3)]
                ax.plot(range(4), vals, color=COLORS[model], alpha=.36, linewidth=1)
            vals = [mean(float(row(robust, model=model, seed=seed, condition=c, severity=s)['macro_f1']) for seed in SEEDS) for c,s in [('clean',0)]+[(condition,i) for i in (1,2,3)]]
            ax.plot(range(4), vals, color=COLORS[model], marker='o', label=LABEL[model], linewidth=2)
        ax.set_title(condition.title()); ax.set_xticks(range(4), ['Clean','1','2','3']); ax.set_xlabel('Severity'); ax.set_ylabel('Validation macro F1'); ax.grid(alpha=.2)
    axes[0,0].legend(); fig.suptitle('Corruption curves: mean (bold), individual seeds (faint)'); save(fig, 'robustness_curves')
    fig, ax = plt.subplots(figsize=(7,4))
    for i, model in enumerate(MODELS):
        vals = [mean(float(r['macro_f1']) for r in robust if r['model']==model and int(r['seed'])==seed and r['condition']!='clean') for seed in SEEDS]
        ax.errorbar(i, mean(vals), yerr=stdev(vals), fmt='o', capsize=5, color=COLORS[model]); ax.scatter([i-.12,i,i+.12],vals,marker='x',color=COLORS[model])
    ax.set_xticks(range(3), [LABEL[m] for m in MODELS]); ax.set_ylabel('Mean macro F1 across 12 corruptions'); ax.set_title('Validation robustness: mean ± sample SD; crosses = seeds'); ax.grid(axis='y',alpha=.2); save(fig, 'mean_corrupted_f1')
    selected_class = []
    for model in MODELS:
        for seed in SEEDS:
            ep = row(selected, model=model, seed=seed)['epoch']
            selected_class.append([r for r in classes if r['model']==model and int(r['seed'])==seed and r['scope']=='epoch_validation' and r['epoch']==ep and r['class_or_average'] not in ('macro avg','weighted avg')])
    names = [r['class_or_average'] for r in selected_class[0]]
    matrix = np.array([[float(row(rs, class_or_average=n)['f1']) for n in names] for rs in selected_class])
    fig, ax = plt.subplots(figsize=(13,5)); im=ax.imshow(matrix, vmin=0, vmax=1, cmap='viridis', aspect='auto'); ax.set_yticks(range(9),[f'{LABEL[m]} · {s}' for m in MODELS for s in SEEDS]); ax.set_xticks(range(len(names)),names,rotation=55,ha='right'); fig.colorbar(im,ax=ax,label='Class F1'); ax.set_title('Selected checkpoint per-class validation F1'); save(fig,'per_class_f1')
    fig, ax = plt.subplots(figsize=(8,4)); x=np.arange(4)
    for i, seed in enumerate(SEEDS):
        values=[float(row(ablation,seed=seed,region_zeroed=r)['macro_f1_change']) for r in ('central','inner','outer','all')]
        ax.bar(x+(i-1)*.24,values,width=.24,label=f'Seed {seed}')
    ax.set_xticks(x,['Central','Inner','Outer','All']); ax.set_ylabel('Change in validation macro F1'); ax.set_title('Feature-zeroing intervention (distribution shift possible)'); ax.legend(); ax.grid(axis='y',alpha=.2); save(fig,'regional_ablation')
    fig, axes=plt.subplots(3,3,figsize=(13,8),sharey=True)
    for i,model in enumerate(MODELS):
        for j,seed in enumerate(SEEDS):
            rs=sorted([r for r in predictions if r['model']==model and int(r['seed'])==seed and r['scope']=='robustness' and r['condition']=='resolution' and r['severity']=='3'],key=lambda r:int(r['class_id']))
            if len(rs)!=10: raise ValueError('Missing resolution-3 prediction distribution')
            axes[i,j].bar(range(10),[int(r['predicted_count']) for r in rs],color=COLORS[model]); axes[i,j].set_title(f'{LABEL[model]} · seed {seed}'); axes[i,j].set_xticks(range(10)); axes[i,j].set_xlabel('Predicted class ID'); axes[i,j].set_ylabel('Count / 1774')
    fig.suptitle('Severe resolution: validation prediction distributions'); save(fig,'resolution3_predictions')
    fig, axes=plt.subplots(1,5,figsize=(19,4))
    for i,model in enumerate(MODELS):
        for j,metric in enumerate(('train_images_per_second','validation_images_per_second','peak_allocated_bytes','peak_reserved_bytes','peak_process_working_set_bytes')):
            vals=[mean(float(r[metric]) for r in epochs if r['model']==model and int(r['seed'])==seed)/(2**30 if metric.endswith('bytes') else 1) for seed in SEEDS]
            axes[j].scatter([i-.12,i,i+.12],vals,color=COLORS[model]); axes[j].errorbar(i,mean(vals),yerr=stdev(vals),fmt='_',capsize=4,color='black')
    for ax,title in zip(axes,('Train images/s','Validation images/s','Peak allocated VRAM (GiB)','Peak reserved VRAM (GiB)','Peak process working set (GiB)')):
        ax.set_title(title); ax.set_xticks(range(3),[LABEL[m] for m in MODELS],rotation=15); ax.grid(axis='y',alpha=.2)
    fig.suptitle('Per-run epoch means: individual seeds, mean ± sample SD'); save(fig,'computational_efficiency')
    fig, ax=plt.subplots(figsize=(7,4))
    for model in MODELS:
        rs=[row(selected,model=model,seed=s) for s in SEEDS]; x=int(rs[0]['parameter_count'])/1e6; vals=[float(r['macro_f1']) for r in rs]
        ax.scatter([x]*3,vals,label=LABEL[model],color=COLORS[model],marker={'baseline':'o','global_control':'s','spatial_region':'^'}[model]); ax.errorbar(x,mean(vals),yerr=stdev(vals),color=COLORS[model],capsize=4)
    ax.set_xlabel('Trainable parameters (millions)'); ax.set_ylabel('Clean validation macro F1'); ax.set_title('Parameter count and validation performance'); ax.legend(); ax.grid(alpha=.2); save(fig,'parameter_performance')

if __name__ == '__main__':
    main()
