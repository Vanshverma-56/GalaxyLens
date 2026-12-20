#!/usr/bin/env python
"""Experiment 9 validation-only factorial runner; never accesses the test split."""
import argparse
import csv
import io
import hashlib
import inspect
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path

try:
    from scripts import experiment8b as common
except ModuleNotFoundError:
    import experiment8b as common

ROOT = Path('reports/experiments/experiment9')
CKPTS = Path('artifacts/checkpoints/experiment9')
MODELS = ('baseline', 'spatial_region')
SEEDS = (42, 43, 44)
QUALITY_POLICY_SHA256 = 'addb7702774b67b3dcd1b5c3f55742a71e92886a2fe469acdeab83f36ab00a92'


def augmented_paths(seed, model):
    return ROOT / f'seed_{seed}' / model / 'quality_augmented', CKPTS / f'seed_{seed}' / model / 'quality_augmented'


def inspect_augmented(seed, model):
    paths = augmented_paths(seed, model)
    plan = common.inspect_run(seed, model, report_paths=paths, quality_augmentation=True)
    config = paths[0]/'config.json'
    if config.exists():
        validate_config(common.read_json(config), augmented=True, seed=seed, model=model)
    return plan


def validate_config(config, augmented, seed=None, model=None):
    expected = {'benchmark':False, 'pretrained':True, 'optimizer':'AdamW', 'mixed_precision':False,
                'workers':0, 'python':'3.11.9', 'torch':'2.11.0+cu128', 'torchvision':'0.26.0+cu128'}
    for key, value in expected.items():
        if config.get(key) != value: raise ValueError(f'Incompatible matched configuration: {key}')
    if seed is not None:
        required = {'architecture':common.NAMES[model], 'seed':seed, 'splits':'data/splits/split_seed42.json',
                    'data':'data/raw/Galaxy10_DECals.h5', 'batch_size':32, 'epochs':12, 'patience':4,
                    'lr':0.0003, 'weight_decay':0.0001, 'image_size':224,
                    'normalization':{'mean':[0.485,0.456,0.406], 'std':[0.229,0.224,0.225]},
                    'augmentation':'random horizontal and vertical flips', 'selection':'validation macro F1'}
        for key, value in required.items():
            if config.get(key) != value: raise ValueError(f'Incompatible matched configuration: {key}')
    if config.get('quality_augmentation',False) != augmented: raise ValueError('Incompatible quality flag')
    if augmented and config.get('quality_policy_sha256') != QUALITY_POLICY_SHA256: raise ValueError('Incompatible quality policy')


def summary(values):
    return {'per_seed': dict(zip(map(str, SEEDS), values)), 'mean': statistics.mean(values),
            'sample_stddev': statistics.stdev(values)}


def factorial(cells):
    """cells[seed][model][augmentation] contains one scalar metric."""
    effects = {'augmentation': [], 'architecture': [], 'interaction': [],
               'baseline_augmentation': [], 'srf_augmentation': [], 'unaugmented_architecture': [],
               'augmented_architecture': []}
    for seed in SEEDS:
        b0, b1 = cells[str(seed)]['baseline']['off'], cells[str(seed)]['baseline']['on']
        s0, s1 = cells[str(seed)]['spatial_region']['off'], cells[str(seed)]['spatial_region']['on']
        effects['augmentation'].append(((b1-b0)+(s1-s0))/2)
        effects['architecture'].append(((s0-b0)+(s1-b1))/2)
        effects['interaction'].append((s1-s0)-(b1-b0))
        effects['baseline_augmentation'].append(b1-b0); effects['srf_augmentation'].append(s1-s0)
        effects['unaugmented_architecture'].append(s0-b0); effects['augmented_architecture'].append(s1-b1)
    return {key: summary(values) for key, values in effects.items()}


def generalization_valid(path, plan):
    data = common.read_json(path)
    if data.get('split') != 'validation' or data.get('checkpoint_sha256') != plan['selected_sha256'] or Path(data['checkpoint']).resolve() != Path(plan['selected']).resolve():
        raise ValueError(f'Generalization metadata mismatch: {path}')
    rows = data['conditions']
    if [(r['condition'], r['value']) for r in rows] != [('jpeg_quality', 20), ('gamma', 0.6)]:
        raise ValueError(f'Generalization conditions mismatch: {path}')
    for row in rows:
        m = row['confusion_matrix']
        if row['n_samples'] != 1774 or len(m) != 10 or any(len(x) != 10 for x in m) or sum(map(sum, m)) != 1774:
            raise ValueError(f'Invalid generalization matrix: {path}')
        if abs(sum(m[i][i] for i in range(10))/1774 - row['accuracy']) > 1e-12:
            raise ValueError(f'Invalid generalization accuracy: {path}')
        f1 = [2*m[i][i]/(sum(m[i])+sum(m[j][i] for j in range(10))) if sum(m[i])+sum(m[j][i] for j in range(10)) else 0 for i in range(10)]
        if abs(statistics.mean(f1)-row['macro_f1']) > 1e-12: raise ValueError(f'Invalid generalization F1: {path}')
    return data


def csv_text(rows):
    stream = io.StringIO(newline=''); w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader(); w.writerows(rows); return stream.getvalue()


def run(command):
    print('RUN', ' '.join(map(str, command)), flush=True)
    subprocess.run([sys.executable, '-u', *map(str, command)], check=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--plan-only', action='store_true'); args = parser.parse_args()
    from galaxylens.transforms import QualityAugment
    if platform.python_version() != '3.11.9': raise RuntimeError('Python version differs from the matched protocol')
    if hashlib.sha256(inspect.getsource(QualityAugment).encode()).hexdigest() != QUALITY_POLICY_SHA256:
        raise RuntimeError('Frozen quality augmentation policy changed')
    common.preflight()
    for seed in SEEDS:
        for model in MODELS:
            control = common.inspect_run(seed, model)
            if control['action'] != 'complete': raise RuntimeError(f'Control incomplete: {seed} {model}')
            report, _ = common.directories(seed, model)
            validate_config(common.read_json(report/'config.json'), augmented=False, seed=seed, model=model)
            common.validate_robustness(report/'validation_robustness.json', control['selected'])
            plan = inspect_augmented(seed, model)
            print(seed, model, 'quality augmented:', plan['action'], flush=True)
            if plan['action'] == 'complete':
                r, _ = augmented_paths(seed, model)
                if (r/'validation_robustness.json').exists(): common.validate_robustness(r/'validation_robustness.json', plan['selected'])
            for kind, check in [('off', control), ('on', plan)]:
                path = ROOT / f'seed_{seed}' / model / kind / 'generalization.json'
                if path.exists():
                    if check['action'] != 'complete': raise ValueError(f'Generalization exists for incomplete run: {path}')
                    generalization_valid(path, check)
    if args.plan_only:
        print('PLAN COMPLETE: no training or inference was performed.', flush=True); return
    for seed in SEEDS:
        for model in MODELS:
            plan = inspect_augmented(seed, model); report, ckpt = augmented_paths(seed, model)
            if plan['action'] != 'complete':
                cmd = ['scripts/train_experiment8.py', '--architecture', common.NAMES[model], '--run-dir', report,
                       '--checkpoint-dir', ckpt, '--seed', seed, '--batch-size', 32, '--epochs', 12,
                       '--patience', 4, '--quality-augmentation']
                if plan['action'] == 'resume': cmd += ['--resume', plan['latest']]
                elif plan['action'] == 'resume-empty': cmd += ['--resume-empty']
                run(cmd)
            plan = inspect_augmented(seed, model)
            if plan['action'] != 'complete': raise RuntimeError('Training did not reach a supported completion boundary')
            robust = report/'validation_robustness.json'
            if not robust.exists():
                run(['scripts/robustness_eval.py', '--checkpoint', plan['selected'], '--split', 'validation',
                     '--seed', 2026, '--batch-size', 32, '--workers', 0, '--device', 'cuda', '--out', robust])
            common.validate_robustness(robust, plan['selected'])
            for label, check in [('off', common.inspect_run(seed, model)), ('on', plan)]:
                path = ROOT / f'seed_{seed}' / model / label / 'generalization.json'
                if not path.exists(): run(['scripts/experiment9_generalization.py', '--checkpoint', check['selected'], '--out', path])
                generalization_valid(path, check)
    cells = {}; epochs = []; condition_rows = []
    for seed in SEEDS:
        cells[str(seed)] = {}
        for model in MODELS:
            cells[str(seed)][model] = {}
            for mode in ('off', 'on'):
                plan = common.inspect_run(seed, model) if mode == 'off' else inspect_augmented(seed, model)
                report, _ = common.directories(seed, model) if mode == 'off' else augmented_paths(seed, model)
                robust = common.validate_robustness(report/'validation_robustness.json', plan['selected'])
                general_path = ROOT / f'seed_{seed}' / model / mode / 'generalization.json'
                general = generalization_valid(general_path, plan)
                best = common.read_json(report/f"epoch_{plan['best_epoch']:02}.json")
                record = {'checkpoint':plan['selected'], 'sha256':plan['selected_sha256'], 'epoch':plan['best_epoch'],
                          'clean_accuracy':robust['conditions'][0]['accuracy'], 'clean_macro_f1':robust['conditions'][0]['macro_f1'],
                          'clean_weighted_f1':best['metrics']['classification_report']['weighted avg']['f1-score'],
                          'mean_corrupted_macro_f1':statistics.mean(r['macro_f1'] for r in robust['conditions'][1:]),
                          'robustness_source':str(report/'validation_robustness.json'), 'generalization_source':str(general_path),
                          'parameter_count':common.read_json(report/'summary.json')['parameter_count'],
                          'generalization_conditions': general['conditions'],
                          'jpeg_macro_f1': general['conditions'][0]['macro_f1'],
                          'gamma_macro_f1': general['conditions'][1]['macro_f1'],
                          'prediction_distributions': {f"{r['condition']}_{r['severity']}":[sum(r['confusion_matrix'][i][j] for i in range(10)) for j in range(10)] for r in robust['conditions']}}
                cells[str(seed)][model][mode] = record
                for row in robust['conditions']:
                    condition_rows.append({'seed':seed,'model':model,'augmentation':mode,'condition':row['condition'],
                                           'severity':row['severity'],'accuracy':row['accuracy'],'macro_f1':row['macro_f1']})
                for row in common.read_json(report/'summary.json')['history']:
                    source = report/f"epoch_{row['epoch']:02}.json"
                    epoch_record = common.read_json(source)
                    epochs.append({'seed':seed,'model':model,'augmentation':mode,**row,
                                   'checkpoint':epoch_record['checkpoint'],'checkpoint_sha256':epoch_record['sha256'],
                                   'checkpoint_size_bytes':Path(epoch_record['checkpoint']).stat().st_size,
                                   'selected':row['epoch']==plan['best_epoch'], 'source':str(source)})
    effects = {}; cell_statistics = {}
    for metric in ('clean_accuracy','clean_macro_f1','clean_weighted_f1','mean_corrupted_macro_f1','jpeg_macro_f1','gamma_macro_f1'):
        values = {s:{m:{a:cells[s][m][a][metric] for a in ('off','on')} for m in MODELS} for s in map(str,SEEDS)}
        effects[metric] = factorial(values)
        cell_statistics[metric] = {m:{a:summary([values[str(s)][m][a] for s in SEEDS]) for a in ('off','on')} for m in MODELS}
    result = {'split':'validation','seeds':SEEDS,'cells':cells,'factorial_effects':effects,
              'cell_statistics':cell_statistics,
              'clean_preservation_rule':'mean paired clean macro F1 change >= -0.01 for each architecture',
              'prespecified_descriptive_criteria': {
                  model: {'mean_paired_clean_macro_f1_change': effects['clean_macro_f1'][effect]['mean'],
                          'clean_preservation_met': effects['clean_macro_f1'][effect]['mean'] >= -0.01,
                          'mean_paired_corrupted_macro_f1_change': effects['mean_corrupted_macro_f1'][effect]['mean'],
                          'combined_criterion_met': (effects['clean_macro_f1'][effect]['mean'] >= -0.01 and
                                                     effects['mean_corrupted_macro_f1'][effect]['mean'] > 0)}
                  for model, effect in [('baseline','baseline_augmentation'), ('spatial_region','srf_augmentation')]},
              'note':'Descriptive three-seed analysis; no statistical significance or external validation claimed.'}
    common.write_once(ROOT/'factorial_results.json', json.dumps(result, indent=2)+'\n')
    common.write_once(ROOT/'epoch_metrics.csv', csv_text(epochs))
    common.write_once(ROOT/'robustness_metrics.csv', csv_text(condition_rows))
    common.write_once(ROOT/'README.md', '# Experiment 9 results\n\nValidation-only descriptive results are in `factorial_results.json`, `epoch_metrics.csv`, `robustness_metrics.csv` and per-run original JSON files. See `docs/experiment9_protocol.md` for the frozen protocol. Three seeds do not establish significance.\n')
    print('EXPERIMENT 9 COMPLETE: all six runs, validation evaluations and reports verified.', flush=True)


if __name__ == '__main__': main()
