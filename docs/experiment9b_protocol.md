# Experiment 9B — optimized matched quality augmentation

Status: **production completed**: all twelve cells, 143 epochs and 24 validation evaluations. Experiment 9's five baseline seed-42 epochs, original protocol, code and checkpoints remain separate and unchanged. The factorial study restarted all twelve cells: baseline/SRF × quality augmentation off/on × seeds 42, 43 and 44. All production cells used the same four-worker loader and RNG protocol. Existing Experiment 9/8B runs are contextual rather than matched controls for this revised protocol. See [scientific report](../reports/experiments/experiment9b/SCIENTIFIC_REPORT.md) for results.

The frozen split, ImageNet pretrained ResNet-18 backbone, ten-class architectures, resize/normalization, standard flips, AdamW (0.0003, weight decay 0.0001), batch size 32, full precision, 12-epoch maximum, patience 4 and validation macro-F1 checkpoint selection follow Experiment 9. The historical quality transform and probabilities are unchanged. No test split is used. The test set has been examined in historical work.

Training uses four persistent workers, prefetch factor 2, pinned memory and non-blocking GPU transfers. Each shuffled index carries its epoch to the worker; shuffle order is generated from a SHA-256-derived epoch seed. For every training image, SHA-256 of protocol version, training seed, epoch, original dataset index and domain generates independent sample seeds for Python, NumPy and the Torch CPU generator. Previous worker states are restored after the transformation. Torch CUDA RNG is not seeded by workers. A dedicated DataLoader generator prevents worker startup from consuming model RNG. The epoch and sampler protocol are saved at each completed epoch; Python, NumPy, Torch CPU, CUDA and optimizer states are saved and restored. The sampler is reconstructed from seed and next epoch. This changes the original Experiment 9 random sequence; no exact equivalence to it is claimed. Exact interrupted versus uninterrupted synthetic CPU training is tested, but CUDA and real-data equivalence are not established.

### Pre-training configuration amendment — 20 December 2026

The prepared protocol originally specified two workers for every cell. A training-split-only feasibility test, with four warmup and 24 measured batches per configuration, measured baseline 356.74878113127505/488.78210074849466 and SRF 472.3537442430007/476.5314171635229 images/s for two/four workers. Mean losses matched exactly for each architecture. The twelve cells were amended to four workers, uniformly, before production. Original measurements and scripts are in `reports/experiments/experiment9b/benchmark_evidence/real_data_feasibility_20261220_200752_273684/`.

The subsequent 512-batch-per-model sustained test completed at 434.0681881759869/469.8625618986561 aggregate images/s for baseline/SRF. The run supports the four-worker configuration but had minimum available system RAM of 1,284/1,133 MiB and substantial system-wide page inputs during the baseline. Those inputs include memory-mapped reads and do not establish pagefile thrashing. Production is ready with resource monitoring and minimal competing workload; full multi-epoch stability remains unproven. See `reports/experiments/experiment9b/benchmark_evidence/sustained_20261220_202933_195919/AUDIT.md` for the numerical audit and limitations.

Training-loss contributions are accumulated as detached float64 GPU scalars, with one synchronization for the epoch total rather than one `.item()` synchronization per batch. This preserves the weighted loss definition, but floating-point reduction order and timings can differ from Experiment 9.

The 9B cache reader indexes only the explicitly supplied training or validation image and label IDs. A synthetic test checks that its selected images and labels match the existing loader; it avoids the existing loader's whole-label-array validity scan, so the sustained training-only check need not read test labels. Cache and dataset file checksums can still scan file bytes as integrity checks without performing test-split inference.

## Evaluation and criterion

Use clean validation accuracy, macro F1 and weighted F1, and the same 12 corruption conditions, settings and seed 2026 as Experiment 9. Also repeat its prespecified held-out JPEG quality 20 and gamma 0.6 validation transformations. Preserve per-class metrics, confusion matrices, prediction distributions, training histories and checkpoint hashes. Report paired seed differences, means, sample standard deviations, architecture and augmentation main effects and interaction. The original descriptive clean-preservation threshold remains: mean paired clean macro-F1 change ≥ −0.01 separately for each architecture, with positive mean change in corrupted macro F1 for the combined descriptive criterion. Three seeds do not establish statistical significance. No independent external validation is claimed.

## Execution

Run the real-data feasibility test separately, only after the user chooses to do so:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_experiment9b_feasibility.ps1
```

It uses only training-split images, evaluates two and four workers with 28 training batches per model/configuration (four warmup and 24 measured), writes only under ignored `data/cache/verification/experiment9b_feasibility/`, and creates no checkpoints. System counters are system-wide and may be unavailable. It is planned for approximately five minutes but I/O and hardware contention can extend it.

Before production, run the sustained four-worker training-split test separately:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_experiment9b_sustained.ps1
```

This test completed using temporary model state and no production checkpoints. Review its preserved per-interval throughput and resource samples before production.

Inspect the full plan without model training or inference:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_experiment9b.ps1 -PlanOnly
```

The runner validates environment, split, dataset, cached pretrained weights, policy and completed checkpoint hashes; uses isolated paths and sequential GPU work; skips verified completed cells; resumes from completed epochs; and stops on orphaned or conflicting files. Logs are under ignored `data/cache/verification/experiment9b_runs/`. All twelve production cells are complete. The detailed research report is separate from the runner-generated results README.

Up to 144 epoch checkpoints need approximately **18.4 GiB**, plus reports, logs and headroom. Extrapolating the measured sustained augmented throughput to all 144 full epochs suggests roughly 75 minutes of training loops alone; this is illustrative, not a reliable prediction. Validation, checkpoint I/O, initialization, changing cache residency and resource contention add time. Allow substantially more time and monitor the machine. Training and validation use only their frozen splits. Synthetic corruptions and a repeatedly inspected validation split do not establish real-survey generalization.
