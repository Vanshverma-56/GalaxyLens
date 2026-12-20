# Experiment 9: matched image-quality augmentation protocol

Status: **interrupted after five baseline seed-42 epochs**. The original implementation, protocol, epoch records and checkpoints remain preserved; the separate 9B study is complete. The frozen research question was whether quality augmentation and spatial-region fusion independently or jointly improve synthetic image-quality robustness while preserving clean classification. Three paired seeds are exploratory and do not establish significance.

## Design and controls

The 2×2 cells are baseline/SRF × quality augmentation off/on, each for seeds 42, 43 and 44. The six off cells are the completed, hash-verified Experiment 8/8B baseline and SRF runs. The six on cells are new. Reuse the split `data/splits/split_seed42.json` (SHA-256 `050566a52760d19d8656d5f78244a7d6b8293ac00ab2412e78089050a982e5e5`); training uses 14,188 images and selection/evaluation uses 1,774 validation images. Do not use the test split: it was examined in historical work and is not an untouched holdout.

Match the control scripts: torchvision ImageNet ResNet-18 weights with SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`; 224×224 inputs; ImageNet normalization; random horizontal and vertical flips; AdamW learning rate 0.0003 and weight decay 0.0001; batch 32; full precision; at most 12 epochs; patience 4; strictly highest validation macro F1 for checkpoint selection; seed-specific model, data-shuffle and augmentation RNGs; zero loader workers. SRF uses the existing baseline post-initialization Torch RNG alignment. The architecture and augmentation factors are deliberately different; seed pairing does not make training trajectories identical. Existing control configurations and every saved epoch hash are checked before execution.

## Frozen training-only quality policy

Reuse `QualityAugment` from historical Experiment 2 exactly, on original PIL images after the two random flips and before resize, tensor conversion and normalization. Each operation has an independent Python `random` probability check, in this order:

The UTF-8 source of the `QualityAugment` class is locked to SHA-256 `addb7702774b67b3dcd1b5c3f55742a71e92886a2fe469acdeab83f36ab00a92`; the runner rejects a changed policy.

1. Gaussian blur, probability 0.35, radius uniformly sampled from 0.3–1.5 pixels.
2. Resolution degradation, probability 0.35, factor randomly selected from 2, 3 and 4; downsample bilinear (each dimension at least 16) and restore bicubic.
3. Brightness, probability 0.35, factor uniformly sampled from 0.75–1.25.
4. Additive independent Gaussian RGB noise, probability 0.30, sigma uniformly sampled from 1–7 in 8-bit units; clip to [0,255] and convert to uint8.

Python `random` chooses gates and scalar parameters, NumPy's seeded global RNG generates noise, and Torch's seeded RNG controls flips. The checkpoint saves and restores all three RNG states and the data-loader generator state at epoch boundaries. Quality operations are not in the validation transform. The policy is CPU-side and may reduce throughput; batch size and precision remain unchanged.

## Evaluation and prespecified criteria

Primary metrics: clean validation macro F1 and equally weighted mean macro F1 over the existing 12 corruption conditions (blur, resolution, noise and brightness at severities 1–3), using existing seed 2026 and the same saved evaluation implementation. Also report accuracy, weighted F1, class precision/recall/F1/support, confusion matrices, predicted-class distributions, each condition, complete epoch metrics and resource measurements. Report seed-wise paired differences, means and sample SD; report augmentation and architecture main effects averaged over the other factor, and interaction `(SRF_on − SRF_off) − (baseline_on − baseline_off)` per seed. These are descriptive, not significance tests.

**Clean preservation criterion frozen before training:** for each architecture separately, the mean of the three paired `(augmented − unaugmented)` clean macro-F1 differences must be at least −0.01 (one percentage point). This is a pragmatic tolerance for exploratory comparison, not a proven non-inferiority margin. Report all seed changes even if the mean passes. A positive mean paired change in 12-corruption macro F1 together with clean preservation is the prespecified descriptive robustness success criterion for each architecture; no selection or further tuning on these validation results.

For separate synthetic generalization, evaluate all 12 selected checkpoints on JPEG compression quality 20 (Pillow RGB, no chroma subsampling, non-progressive) and pixel gamma 0.6 with an 8-bit lookup table, both before the standard evaluation transform. These corruption families were not in the historical quality-augmentation policy or the 12-condition suite. They are held-out transformations, not independent external validation: the same validation images are reused, and the choice follows prior project observations. Record full class reports, confusion matrices and checkpoint hashes. Other transformation choices require a new protocol, not a silent edit.

## Execution and limitations

From repository root, first run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_experiment9.ps1 -PlanOnly
```

Then, separately, execute:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_experiment9.ps1
```

The runner verifies environment, dataset, cache, split, pretrained weights and control checkpoints; it serializes GPU work, records logs under ignored `data/cache/verification/experiment9_runs/`, skips verified complete runs, and resumes verified checkpoints at epoch boundaries. An orphaned checkpoint, inconsistent history, partial output or conflicting output stops safely for inspection. New reports and checkpoints use separate Experiment 9 paths. Keep the terminal and machine active. No evaluation output is intentionally overwritten.

Allow approximately 2–4 GPU hours including six training runs and validation evaluations, subject to CPU augmentation, I/O, contention and early stopping. Worst-case 72 epoch checkpoints need roughly 9.3 GiB, plus report/log overhead and filesystem headroom; existing dataset and cache are reused. Timing is an estimate, not a measured Experiment 9 result. The two held-out transformations are on the same validation images; validation has been repeatedly inspected. Three seeds and synthetic image-quality changes do not establish significance, real-survey robustness, or scientific novelty.
