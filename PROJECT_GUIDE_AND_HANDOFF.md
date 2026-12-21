# GalaxyLens-Robust — Live Handoff (updated 24 October 2026)

## Current update - GZ2 exploratory cross-survey agreement

The fixed balanced pilot (n=40) and reserve (n=200) completed using the three-EfficientNet four-rotation ensemble. Pilot/reserve accuracy was 85.0%/83.5% and two-class macro F1 88.33%/84.52%; other predictions were 3/40 and 5/200. These are partial smooth-versus-featured crosswalk results, not ten-class accuracy or fully independent validation. The reserve was selected before pilot inference, though its protocol was written after the pilot result. [Public summary](docs/gz2_public_summary.md). Local pilot and reserve backups were verified; OneDrive cloud synchronization remains unverified. Keep object-level catalogue-derived records and images local pending rights clarification.


## Current update - Experiment 11 multi-seed and ensemble results

All three EfficientNet seeds and the 18-configuration multi-seed ensemble evaluation are complete. The three-EfficientNet ensemble with four rotations obtained 87.3732% accuracy and 85.0551% macro F1 on the repeatedly examined validation split; this is exploratory, not an independent holdout result. The three single-model seeds exceeded their corresponding augmented 9B baseline and SRF controls on clean macro F1, without establishing statistical significance or an architecture-only effect. See [Experiment 11 report](reports/experiments/experiment11/SCIENTIFIC_REPORT.md) and its full-precision source records. Local backup `C:\Users\VANSH\OneDrive\Documents\GalaxyLens_Checkpoint_Backup\experiment11_reporting_20261221` supplements the earlier verified checkpoint backups; cloud synchronization remains unverified.

## Earlier update - Experiment 11 pilot

The seed-42 EfficientNet-B0 pilot completed 12 epochs; its macro-F1-selected epoch 8 reached 84.6110% accuracy and 82.4442% macro F1. In the subsequent exploratory ensemble evaluation, EfficientNet plus seed-42 SRF with eight views reached 86.5840% accuracy and 84.2570% macro F1. Validation has been examined repeatedly; these are not independent holdout results. The two-model ensemble is not matched to Experiment 10's three-model SRF ensemble. Seeds 43 and 44 subsequently completed; see `docs/experiment11_multiseed_protocol.md`. The pilot backup is `C:\Users\VANSH\OneDrive\Documents\GalaxyLens_Checkpoint_Backup\experiment11_pilot_20261221` and the verified ensemble backup is `C:\Users\VANSH\OneDrive\Documents\GalaxyLens_Checkpoint_Backup\experiment11_ensemble_20261221`; cloud synchronization is unverified.

## Current update - Experiment 10 completed

All 27 ensemble and test-time view configurations produced predictions for all 1,774 frozen validation images. The eight-view SRF ensemble achieved 86.1894% accuracy and 83.9455% macro F1; the ordinary all-six ensemble achieved 85.8512% and 83.4849%. These are exploratory results on repeatedly examined validation data, not independent external validation. The historical test set has also been examined. See [Experiment 10 report](reports/experiments/experiment10/SCIENTIFIC_REPORT.md) and full-precision [results](reports/experiments/experiment10/results.json). The intended verified local backup is `C:\Users\VANSH\OneDrive\Documents\GalaxyLens_Checkpoint_Backup\experiment10_results_20261221_final`; OneDrive cloud synchronization is unverified.

## Current update — Experiment 9B completed

All twelve 9B factorial cells, 143 epochs and 24 validation evaluations completed. Augmentation improved the 12-corruption mean in all six paired architecture/seed comparisons; both architectures met the clean-F1 preservation criterion. SRF with augmentation had the highest observed mean clean and corrupted macro F1, but an independent SRF advantage or additional interaction benefit was not established. The validation split has been repeatedly examined; the historical test split is not an untouched holdout. See the [scientific report](reports/experiments/experiment9b/SCIENTIFIC_REPORT.md), [consolidated indexes](reports/experiments/experiment9b/consolidated/) and [figures](reports/experiments/experiment9b/figures/).

The separate local backup is `C:\Users\VANSH\OneDrive\Documents\GalaxyLens_Checkpoint_Backup\experiment9b_production_20261221`, with a verified original snapshot and a separately verified reporting supplement. OneDrive cloud synchronization is unverified. Production GPU utilization, temperature, total system RAM and paging were not recorded. Recommended next direction: prespecified independent observational-data evaluation of the augmented baseline and SRF; no significance or external-survey claim is supported by the current three seeds and synthetic corruptions.

## Experiment 9B preparation

Experiment 9 is interrupted after five baseline seed-42 epochs; its code, frozen protocol and verified checkpoints remain separate and have a verified local backup. Experiment 9B was prepared as a twelve-cell matched restart with deterministic per-sample seeding and four persistent workers. Both short and 512-batch-per-model training-split feasibility tests completed; evidence and the sustained audit are in `reports/experiments/experiment9b/benchmark_evidence/`. Sustained baseline/SRF throughput was 434.0681881759869/469.8625618986561 images/s. Available RAM fell to approximately 1.1–1.25 GiB and baseline system-wide page inputs were high; these include memory-mapped reads and do not establish pagefile thrashing. This paragraph describes pre-production feasibility; see the current update above for completed production.

## Experiment 9 preparation

The matched quality-augmentation factorial protocol is specified in `docs/experiment9_protocol.md`; the standalone runner is `scripts/run_experiment9.ps1`. Existing Experiment 8/8B baseline and SRF controls are retained. Preparation only: no Experiment 9 training, inference or test evaluation has been run.

## Current update — Experiment 8B scientific audit

Experiment 8 seed 42 and Experiment 8B seeds 43/44 are complete on the frozen validation split. No Experiment 8B test evaluation appears in the saved records; the test split was examined historically and is not an untouched final holdout. The [research report](reports/experiments/experiment8b/README.md) records the matched protocol, selection/stopping audit, full seed-level results, limitations and Experiment 9 recommendation. Mean clean macro F1 (baseline/global/SRF) is 0.801302/0.797039/0.800186; mean across 12 corruptions is 0.733720/0.714281/0.753885. SRF's corruption advantage reverses on seed 43, and seed-42 global control exhibits severe-resolution collapse. Central-region zeroing reduces SRF macro F1 for all three seeds, but is a distribution-shifting intervention and does not prove causality.

The split file SHA-256 remains `050566a52760d19d8656d5f78244a7d6b8293ac00ab2412e78089050a982e5e5`. Consolidated full-precision records and original JSON are under `reports/experiments/experiment8b/`; generated PNG/SVG figures are reproducible with `scripts/visualize_experiment8b.py`. The initial independent audit's count of 3 is corrected to 46,664 in `consolidated/independent_audit_correction.json`. Eight ablation resource entries are unavailable, two execution logs lack final timestamps, and local backup cloud synchronization is unverified. The historical Experiment 8 feasibility note in `consolidated/environment.json` records an earlier validation-subset timing deviation. Recommendation: test matched image-quality augmentation in a prespecified controlled follow-up; Experiment 9 has not been implemented.

The original October 2026 handoff below is retained as historical context. Current local reproducibility and Experiment 8 status appear at the end of this file.

## What has actually been completed

1. Recovered the project source from `GalaxyLens_Robust_Implementation_Stage1.zip` after the Colab runtime reset.
2. Downloaded `Galaxy10_DECals.h5` into `/content/galaxylens/data/raw/` using resumable `wget`.
3. Verified SHA-256: `19AEFC477C41BB7F77FF07599A6B82A038DC042F889A111B0D4D98BB755C1571`.
4. Confirmed HDF5 keys include `ans`, `dec`, `images`, `pxscale`, `ra`, `redshift`; image array shape `(17736, 256, 256, 3)`, dtype `uint8`; label array shape `(17736,)`, dtype `uint8`.
5. Built `data/cache/galaxy10_images.npy`, `galaxy10_labels.npy`, and `cache_complete.json` in about 2.3 minutes.
6. Replaced the loader in the active Colab project with a NumPy memmap cache-backed loader and saved `data_before_cache_loader.py` backup.
7. Smoke-tested four real images through ResNet-18 on an NVIDIA Tesla T4 (`cuda`): input `(4,3,224,224)`, output `(4,10)`, finite loss `2.4121`, backward pass succeeded.

This smoke test is evidence that basic data loading and model execution work. It is not evidence of trained model quality. Four labels were all class 0; validate split and class distribution before training.

## Immediate next steps (in order)

1. **Persist files before runtime reset.** Copy the project, HDF5 dataset, cache, split manifest if present, and any outputs to Google Drive or another durable location. Dataset + cache need several GB.
2. **Sync the updated source.** This ZIP contains a cache-backed `src/galaxylens/data.py` and reusable `scripts/build_cache.py`. Copy the updated source/docs into the active Colab project or use this ZIP as the new canonical project folder. Do not blindly overwrite an existing split manifest.
3. Run `python scripts/inspect_dataset.py` and check label counts.
4. Check `data/splits/split_seed42.json`. If absent, run `python scripts/create_splits.py`; if present, inspect it and confirm it is disjoint and stratified before reusing it.
5. Run `pytest -q`. Fix failures before proceeding. This package has not yet been claimed as having a verified post-change test-suite pass.
6. Run a short training pilot (e.g., a few batches / one small epoch) with model and batches on CUDA. Verify finite loss, gradients, checkpoint save/load and validation metric calculation.
7. Only after pilot passes, run baseline training and freeze its checkpoint. Then run degradation robustness evaluation, quality-augmentation comparison, calibration diagnostics, and selective prediction.
8. Update this handoff, README and handbook with actual test/pilot outcomes; repackage them together.

## Runtime / paths

Current Colab path during successful smoke test: `/content/galaxylens`. Dataset: `data/raw/Galaxy10_DECals.h5`. Cache: `data/cache/`. Colab `/content` is ephemeral; runtime reset deletes it. GPU: NVIDIA Tesla T4; CUDA available.

## Research question and constraints

How does image quality affect galaxy-classifier predictions, and can training with realistic image-quality variation plus uncertainty-based rejection reduce unreliable classifications? Preserve original labels 0–9. Use a fixed split for all comparisons. Validation data alone selects checkpoints and rejection thresholds. Synthetic degradations do not establish cross-survey generalization. No full training results or improvement claims exist yet.

---

## Brightness Robustness Correction — 2026-10-27

The brightness corruption mapping in `src/galaxylens/transforms.py`
was corrected to use factors `(0.8, 0.6, 0.4)` for severities 1, 2, and 3.
Previously, severity 3 used factor `1.25`, which brightened images rather
than strongly darkening them.

Corrected brightness results on the frozen test split:

| Severity | Brightness factor | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| 1 — mild darkening | 0.8 | 0.7813 | 0.7762 |
| 2 — moderate darkening | 0.6 | 0.7097 | 0.7039 |
| 3 — strong darkening | 0.4 | 0.5620 | 0.5657 |

The completed corrected evaluation results were recovered from the prior
notebook output; inference was not rerun during the report repair. The
aggregate report was repaired by replacing only the invalid severity-3
entry. The original report was backed up before modification.

Relevant files:
- `reports/baseline/robustness_metrics.json` — repaired aggregate report.
- `reports/baseline/robustness_metrics_brightness_corrected.json` — corrected
  brightness summary.
- `reports/baseline/brightness_severity3_historical_brightening.json` —
  preserved historical severity-3 brightening result.
- `reports/baseline/robustness_metrics.pre_brightness_repair_20261027_182902.json`
  — pre-repair aggregate report backup.
- `src/galaxylens/transforms.pre_brightness_fix_20261027_182418.py` —
  pre-correction transform backup.

The two dated backup paths above are historical references and are not present in this local checkout.

**Known limitation:** The corrected severity-3 accuracy and macro-F1 are
available, but corrected per-class metrics and the confusion matrix were not
recovered in that repaired aggregate. The separate later report
`reports/experiments/baseline_corrected/robustness_metrics.json` contains
corrected per-class and confusion-matrix details. Do not substitute historical
brightening details for corrected darkening details.

The existing baseline checkpoint and frozen test split were not changed.
This synthetic stress test does not establish cross-survey generalization.
Do not claim a model improvement without a valid comparison experiment.


## Local reproducibility update — December 2026

The dataset and cache were verified locally; frozen split counts are 14,188 / 1,774 / 1,774. The RTX 5050 reproduced all 1,774 historical baseline test predictions. Validation macro F1 was 0.8033448664362762 versus historical 0.8037924953768563; one validation prediction changed. See [baseline reproducibility](docs/baseline_reproducibility.md) for robustness, selective results, performance, and limitations. The test set has already been examined and is not an untouched final holdout. Baseline and pilot checkpoints are present; six later checkpoints are missing.


## Experiment 8 paused checkpoint (historical; subsequently completed)

The fresh baseline completed 12 epochs (best validation macro F1 0.8019015373362267); the global-only control was safely paused after epoch 8 (best 0.79791137281946); SRF has not yet started. No Experiment 8 test evaluation has been performed. See [progress and continuation](reports/experiments/experiment8/PROGRESS.md) and run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_experiment8.ps1` from the repository root to continue.


## Experiment 8 validation-only completion

The matched three-model training, validation robustness and exploratory regional interventions completed. See [Experiment 8 report](reports/experiments/experiment8/README.md). No new test-set evaluation was performed; single-seed and centering limitations apply.
