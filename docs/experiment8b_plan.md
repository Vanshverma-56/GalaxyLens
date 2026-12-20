# Experiment 8B: multi-seed preparation

The planned extension uses the existing seed-42 results and adds training seeds **43 and 44** for the standard ResNet-18, matched global-only control and spatial-region fusion model. It reuses the original frozen split and the Experiment 8 ImageNet initialization, 224-pixel normalization, random flips, AdamW settings, batch size 32, full precision, 12-epoch maximum, patience 4 and validation macro-F1 checkpoint selection. Only training randomness changes. Corruption seed 2026 and all 13 validation conditions are fixed across models and seeds; no test examples are used.

Reports will be written under `reports/experiments/experiment8b/seed_{43,44}/`, and checkpoints under `artifacts/checkpoints/experiment8b/seed_{43,44}/`. Each model/seed has separate directories. Existing seed-42 records are read only. The runner validates the environment, split and official pretrained-weight checksums, every existing completed epoch checkpoint and selected checkpoint, and existing validation reports before reuse. It resumes from the latest completed epoch and skips completed runs. An ambiguous partial checkpoint or conflicting output stops the run for inspection; it is not overwritten or deleted.

For each new run, the runner executes validation robustness for clean plus 12 corruptions. SRF receives central, inner, outer and all-region zeroing interventions. Its report includes predicted-class counts from every confusion matrix, per-seed primary metrics, three-seed means and sample standard deviations, and paired model differences by seed. Zeroing can create distribution shift and does not establish causal explanations. Three seeds are exploratory and do not establish statistical significance. Synthetic corruptions do not establish cross-survey generalization; the historical test set has already been examined.

In PowerShell from the repository root, first inspect the plan without training or evaluation:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_experiment8b.ps1 -PlanOnly
```

To run independently later, omit `-PlanOnly`. The override applies only to the launched PowerShell process. Keep the machine and terminal running; after interruption, rerun the same command. A Windows exclusive file handle prevents concurrent runs and releases automatically if the process exits. Logs are Git-ignored under `data/cache/verification/experiment8b_runs/`. Existing reports are not overwritten.

The original three-model seed-42 training and validation loops took approximately 2,733 seconds in total; two additional seeds therefore suggest about **1.5 hours of training loops**, plus approximately 15–30 minutes for validation robustness, ablations, checkpoint hashing and report generation. This is a rough estimate: GPU contention, I/O and early stopping can materially change it.
