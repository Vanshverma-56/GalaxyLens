#!/usr/bin/env python
"""Write an evidence-based report after validation-only Experiment 8 analysis."""
from __future__ import annotations

import json
from pathlib import Path

from galaxylens.labels import CLASS_NAMES


def main():
    root = Path('reports/experiments/experiment8')
    comparison = json.loads((root/'model_comparison.json').read_text(encoding='utf-8'))
    robustness = json.loads((root/'robustness_comparison.json').read_text(encoding='utf-8'))
    ablations = json.loads((root/'regional_ablation.json').read_text(encoding='utf-8'))['conditions']
    names = ('baseline', 'global_control', 'spatial_region')
    summaries = {name: json.loads((root/name/'summary.json').read_text(encoding='utf-8')) for name in names}
    report = root/'README.md'
    if not report.exists():
        lines=['# Experiment 8: validation-only comparison', '',
               'Single-seed exploratory study. No Experiment 8 test-set evaluation was performed. The test split has been examined historically and is not an untouched final holdout.', '',
               '## Matched training and validation', '',
               'See `protocol.json`, `architecture.md`, each model directory, and the checkpoint SHA-256 values below. Training time is the sum of measured training and validation loop times and excludes checkpoint-writing overhead.', '',
               '| Model | Accuracy | Macro F1 | Weighted F1 | Best epoch | Parameters | Loop seconds | Validation images/s |',
               '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name in names:
            x=comparison[name]; m=x['metrics']; lines.append(f"| {name} | {m['accuracy']:.8f} | {m['macro_f1']:.8f} | {m['classification_report']['weighted avg']['f1-score']:.8f} | {x['best_epoch']} | {x['parameter_count']} | {x['training_seconds']:.3f} | {x['inference']['images_per_second']:.2f} |")
        lines += ['', 'The historical baseline and residual multi-scale results in `model_comparison.json` are contextual references, not matched controls.', '',
                  '## Per-class validation F1', '', '| Class | Baseline | Global control | SRF |', '|---|---:|---:|---:|']
        for label in CLASS_NAMES:
            scores=[comparison[name]['metrics']['classification_report'][label]['f1-score'] for name in names]
            lines.append(f'| {label} | ' + ' | '.join(f'{score:.8f}' for score in scores) + ' |')
        lines += ['', '## Validation robustness', '', '| Condition | Baseline accuracy / macro F1 | Global control accuracy / macro F1 | SRF accuracy / macro F1 |', '|---|---:|---:|---:|']
        for entries in zip(*(robustness[name]['conditions'] for name in names)):
            condition={(x['condition'],x['severity']) for x in entries}
            if len(condition)!=1: raise ValueError('Robustness conditions do not match')
            first=entries[0]; lines.append(f"| {first['condition']} {first['severity']} | " + ' | '.join(f"{x['accuracy']:.8f} / {x['macro_f1']:.8f}" for x in entries) + ' |')
        lines += ['', '## Regional interventions', '', 'Zeroing a regional vector before its projection can introduce distribution shift; it does not establish a causal scientific explanation.', '', '| Zeroed | Changed predictions | Accuracy change | Macro F1 change |', '|---|---:|---:|---:|']
        for label, a in ablations.items(): lines.append(f"| {label} | {a['prediction_changes']} | {a['accuracy_change']:+.8f} | {a['macro_f1_change']:+.8f} |")
        lines += ['', '## Selected checkpoints', '']
        for name in names:
            x=comparison[name]; lines.append(f"- `{name}`: `{x['checkpoint']}`; SHA-256 `{x['sha256']}`; {summaries[name]['completed_epochs']} completed epochs.")
        lines += ['', '## Limitations and next work', '',
                  'The first preliminary feasibility checks used a small validation subset despite the requested training-only benchmark; no test rows were used. Corrected training-only measurements are in `feasibility_training_only.json` and were GPU-contended. Desktop GPU contention also affected some training timings. Do not treat timing differences as controlled hardware benchmarks.',
                  '', 'A single seed cannot establish statistical significance. Fixed geometric image centres need not correspond to physical galaxy centres, regional zeroing may be out of distribution, and synthetic corruption does not establish cross-survey generalization. The six historical alternative checkpoints are missing. Historical results are not matched controls.',
                  '', 'Recommended next work: repeat the matched validation-only comparison with additional predetermined seeds, assess centering sensitivity and independent external data, and review a future final evaluation protocol before using any held-out test data.',
                  '', 'Reproduce or resume from PowerShell with `& .\\scripts\\run_experiment8.ps1`. Existing epoch checkpoints and completed analysis outputs are preserved. If a partial output is inconsistent, the runner stops for inspection.',
                  '', '## Suggested commit groups', '',
                  '1. Architecture-aware loading and restricted checkpoint security.',
                  '2. Baseline reproducibility documentation.',
                  '3. Spatial-region and global-control architectures, evaluation and tests.',
                  '4. Experiment 8 training scripts and validation-only results.',
                  '5. Research handoff and current-status updates.']
        report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    status_path=Path('CURRENT_STATUS.json'); status=json.loads(status_path.read_text(encoding='utf-8'))
    status['experiment8']={'state':'completed_validation_only','report':str(report),'test_evaluated':False,
                           'completed_epochs':{name:summaries[name]['completed_epochs'] for name in names},
                           'best_validation_macro_f1':{name:comparison[name]['metrics']['macro_f1'] for name in names}}
    status_path.write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
    handoff=Path('PROJECT_GUIDE_AND_HANDOFF.md'); text=handoff.read_text(encoding='utf-8'); marker='## Experiment 8 validation-only completion'
    if marker not in text:
        text+='\n\n'+marker+'\n\nThe matched three-model training, validation robustness and exploratory regional interventions completed. See [Experiment 8 report](reports/experiments/experiment8/README.md). No new test-set evaluation was performed; single-seed and centering limitations apply.\n'
        handoff.write_text(text,encoding='utf-8')
    print('Experiment 8 report:',report,flush=True)


if __name__ == '__main__':
    main()
