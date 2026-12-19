# Experiment 8: paused at a checkpoint boundary

**Historical pause record:** All three runs and validation-only analyses subsequently completed. See [the final report](README.md) for current results.

The user requested a safe pause to conserve Codex usage. No Experiment 8 test-set evaluation has been performed. The preliminary feasibility procedure mistakenly used 256 validation images for evaluation-mode timing; no test images were used. Corrected training-only feasibility results are in `feasibility_training_only.json`, with shared-GPU contention documented there.

| Model | Status | Completed epochs | Best validation macro F1 | Selected checkpoint SHA-256 |
|---|---|---:|---:|---|
| Fresh ResNet-18 baseline | Complete | 12 | 0.8019015373362267 | `282290ce0cff4dbd7d3a65584d12fec1b20ddc843e0c744b22e911539241e500` |
| Global-only control | Paused after epoch 8 | 8 | 0.79791137281946 | `f991371693e6200e8007887873efd5cd37b5205d2f106db517816b504f2f89e3` |
| Spatial-region fusion | Not started | 0 | Not available | Not available |

The selected baseline checkpoint is `artifacts/checkpoints/experiment8/baseline/epoch_12.pt`; the control resumes from `artifacts/checkpoints/experiment8/global_control/epoch_08.pt`. These paths are Git-ignored. Each completed epoch has a separate checkpoint and a report recording its hash; optimizer and random states are stored for resumption.

Run from the repository root in PowerShell:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_experiment8.ps1
```

For a no-training preflight, append `-PlanOnly`. Logs go under the Git-ignored `data/cache/verification/experiment8_runs/`. The runner validates the environment, frozen split, pretrained weights, and checkpoint hashes; finishes the control and SRF runs; runs validation-only comparison, robustness, ablation, tests and report generation; and stops on errors or ambiguous partial files. It does not commit or push. Resumption after an interruption during an epoch starts from the latest completed epoch, not from the interrupted batch.
