#!/usr/bin/env python
"""Audit and visualize the saved Experiment 10 results; never run inference."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/experiments/experiment10'


def main():
    data = json.loads((OUT / 'results.json').read_text(encoding='utf-8'))
    starts = json.loads((OUT / 'run_started.json').read_text(encoding='utf-8'))
    assert data['split'] == 'validation' and data['selected_checkpoints'] == starts['selected']
    labels = np.asarray(data['labels'])
    assert len(labels) == len(set(data['validation_indices'])) == 1774
    selected = data['selected_checkpoints']
    assert len(selected) == 6 and len({r['name'] for r in selected}) == 6
    for row in selected:
        with (ROOT / row['checkpoint']).open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == row['sha256']
    modes = ['identity', 'rotations4', 'dihedral8']
    names = [r['name'] for r in selected] + ['baseline_ensemble', 'srf_ensemble', 'all_six_ensemble']
    lookup = {(r['mode'], r['name']): r for r in data['results']}
    assert len(data['results']) == len(lookup) == 27 and set(lookup) == {(m, n) for m in modes for n in names}
    for (mode, name), r in lookup.items():
        prob, pred = np.asarray(r['probabilities']), np.asarray(r['predictions'])
        assert prob.shape == (1774, 10) and np.isfinite(prob).all()
        assert np.allclose(prob.sum(axis=1), 1) and np.array_equal(prob.argmax(axis=1), pred)
        assert r['n_predictions'] == 1774 and r['prediction_coverage'] == 1.0
        assert abs(accuracy_score(labels, pred) - r['metrics']['accuracy']) < 1e-12
        assert abs(f1_score(labels, pred, average='macro') - r['metrics']['macro_f1']) < 1e-12
        assert abs(f1_score(labels, pred, average='weighted') - r['metrics']['classification_report']['weighted avg']['f1-score']) < 1e-12
        assert np.array_equal(confusion_matrix(labels, pred, labels=range(10)), r['metrics']['confusion_matrix'])
        if len(r['members']) > 1:
            mean = np.mean([lookup[(mode, n)]['probabilities'] for n in r['members']], axis=0)
            assert np.allclose(prob, mean, rtol=1e-12, atol=1e-12)

    figdir = OUT / 'figures'
    figdir.mkdir(exist_ok=True)
    def save(fig, name):
        fig.tight_layout()
        for ext in ('png', 'svg'):
            fig.savefig(figdir / f'{name}.{ext}', dpi=180, bbox_inches='tight')
        plt.close(fig)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    labels_short = [n.replace('spatial_region_', 'SRF ').replace('baseline_', 'Baseline ').replace('ensemble', 'ensemble').replace('all_six_', 'All-six ').replace('srf_', 'SRF ') for n in names]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for ax, metric, title in zip(axes, ['accuracy', 'macro_f1'], ['Accuracy', 'Macro F1']):
        for j, mode in enumerate(modes):
            ax.bar(x + (j-1)*.25, [100*lookup[(mode,n)]['metrics'][metric] for n in names], width=.25, label=mode)
        ax.set_ylabel(title + ' (%)'); ax.set_ylim(70, 90); ax.grid(axis='y', alpha=.2)
    axes[0].legend(ncol=3); axes[-1].set_xticks(x, labels_short, rotation=35, ha='right')
    fig.suptitle('Experiment 10: exploratory validation performance (n=1,774)')
    save(fig, 'classification_comparison')
    fig, ax = plt.subplots(figsize=(11, 5))
    for j, mode in enumerate(modes[1:]):
        ax.bar(x+(j-.5)*.35, [100*(lookup[(mode,n)]['metrics']['macro_f1']-lookup[('identity',n)]['metrics']['macro_f1']) for n in names], width=.35, label=mode)
    ax.axhline(0, color='black', lw=.8); ax.set_ylabel('Macro F1 change (percentage points)'); ax.set_xticks(x, labels_short, rotation=35, ha='right'); ax.legend(); ax.set_title('Test-time views versus identity: validation')
    save(fig, 'view_macro_f1_changes')
    fig, ax = plt.subplots(figsize=(9, 6))
    groups = [('identity','all_six_ensemble'),('dihedral8','srf_ensemble')]
    matrix = [[100*lookup[g]['metrics']['classification_report'][c]['f1-score'] for g in groups] for c in data['class_names']]
    im=ax.imshow(matrix, vmin=40, vmax=100, cmap='viridis', aspect='auto')
    ax.set_yticks(range(10), data['class_names']); ax.set_xticks(range(2), ['All six / identity', 'SRF / eight views'])
    for i,row in enumerate(matrix):
        for j,v in enumerate(row): ax.text(j,i,f'{v:.1f}', ha='center', va='center', color='white' if v<75 else 'black')
    fig.colorbar(im, ax=ax, label='F1 (%)'); ax.set_title('Per-class F1: exploratory validation')
    save(fig, 'per_class_f1')
    fig, ax = plt.subplots(figsize=(9, 6))
    for mode in modes:
        rs=[lookup[(mode,n)] for n in names]
        ax.scatter([r['inference_seconds'] for r in rs], [100*r['metrics']['macro_f1'] for r in rs], label=mode, s=45)
        for r in rs:
            if 'ensemble' in r['name']: ax.annotate(r['name'].replace('_ensemble',''), (r['inference_seconds'],100*r['metrics']['macro_f1']), xytext=(4,4), textcoords='offset points', fontsize=8)
    ax.set_xlabel('Seconds for validation split (ensemble times composed)'); ax.set_ylabel('Macro F1 (%)'); ax.legend(); ax.grid(alpha=.2); ax.set_title('Validation performance versus sequential inference cost')
    save(fig, 'performance_vs_cost')
    print('Verified 27 results, 1774 predictions per result, metrics, ensemble averages and all six checkpoint hashes.')
    print('Created four figures in PNG and SVG.')


if __name__ == '__main__':
    main()
