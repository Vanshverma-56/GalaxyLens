<div align="center">

<img src="assets/hero-banner.svg" width="100%" alt="GalaxyLens-Robust — Deep-Space Morphology & Robustness Laboratory" />

<br />

<!-- ASTRO PALETTE BADGE CONSTELLATION (DARK BLUE · ELECTRIC BLUE · COSMIC PURPLE · SUPERNOVA PINK) -->
<p>
  <a href="https://www.python.org/">
    <img src="https://img.shields.io/badge/PYTHON-3.10%2B-2563EB?style=for-the-badge&logo=python&logoColor=7DD3FC&labelColor=091128" alt="Python 3.10+" />
  </a>
  <a href="https://pytorch.org/">
    <img src="https://img.shields.io/badge/PYTORCH-2.2%2B%20%C2%B7%20RESNET--18-6366F1?style=for-the-badge&logo=pytorch&logoColor=C4B5FD&labelColor=091128" alt="PyTorch ResNet-18" />
  </a>
  <a href="https://zenodo.org/records/10845026">
    <img src="https://img.shields.io/badge/DATASET-GALAXY10%20DECALS-7C3AED?style=for-the-badge&logo=databricks&logoColor=E9D5FF&labelColor=091128" alt="Galaxy10 DECaLS" />
  </a>
  <a href="notebooks/GalaxyLens_Robust_Colab.ipynb">
    <img src="https://img.shields.io/badge/RUNTIME-GOOGLE%20COLAB%20T4-A855F7?style=for-the-badge&logo=googlecolab&logoColor=F5D0FE&labelColor=091128" alt="Google Colab T4" />
  </a>
  <a href="data/splits/split_seed42.json">
    <img src="https://img.shields.io/badge/PROTOCOL-FROZEN%20SPLIT%20(SEED%2042)-DB2777?style=for-the-badge&logo=target&logoColor=FBCFE8&labelColor=091128" alt="Frozen Split Seed 42" />
  </a>
</p>

# GalaxyLens-Robust

**A reproducible study of how image-quality changes affect galaxy morphology classification and whether quality augmentation plus uncertainty-based rejection improve reliability.**

<p>
  <a href="#current-verified-status--24-october-2026"><code>✦ Verified Status</code></a> •
  <a href="#research-question"><code>◈ Research Question</code></a> •
  <a href="#dataset"><code>🔭 Galaxy10 Dataset</code></a> •
  <a href="#google-colab-recovery--setup"><code>⚡ Colab Setup</code></a> •
  <a href="#first-run-commands"><code>⌘ First-Run CLI</code></a> •
  <a href="#scientific-guardrails"><code>⛨ Guardrails</code></a> •
  <a href="#brightness-robustness-correction--2026-10-27"><code>☾ Brightness Correction</code></a>
</p>

</div>

<img src="assets/cosmic-divider.svg" width="100%" alt="" />

## Galaxy Zoo 2 - exploratory cross-survey agreement

On balanced GZ2 samples, the three-EfficientNet four-rotation ensemble reached 85.0% accuracy and 88.33% two-class macro F1 on the 40-object pilot, and 83.5% accuracy and 84.52% macro F1 on the 200-object reserve. These are exploratory smooth-versus-featured comparisons with an additional "other" prediction category, not ten-class accuracy or fully independent validation. The samples share Galaxy Zoo annotation lineage, and overlap and label uncertainties remain. See the [public summary](docs/gz2_public_summary.md).

<img src="assets/cosmic-divider.svg" width="100%" alt="" />

## Experiment 11 — exploratory EfficientNet ensembles

On the repeatedly examined validation split, an ensemble of three EfficientNet-B0 models with four rotation views reached **87.37% accuracy and 85.06% macro F1**. These are exploratory results, not evidence from an independent holdout or external survey. See the [research report](reports/experiments/experiment11/SCIENTIFIC_REPORT.md) and [figures](reports/experiments/experiment11/figures/). The historical test split has also been examined.

<img src="assets/cosmic-divider.svg" width="100%" alt="" />

## Experiment 10 — exploratory ensembles and test-time views

On the repeatedly examined frozen validation split, the eight-view SRF ensemble reached 86.1894% accuracy and 83.9455% macro F1; the ordinary all-six ensemble reached 85.8512% and 83.4849%, respectively. All 27 configurations covered all 1,774 validation images. These exploratory comparisons do not establish external generalization; the historical test split is not an untouched holdout. See the [Experiment 10 report](reports/experiments/experiment10/SCIENTIFIC_REPORT.md) and [figures](reports/experiments/experiment10/figures/).

<img src="assets/cosmic-divider.svg" width="100%" alt="" />

## Experiment 9B — matched image-quality augmentation

The completed 2×2 validation study compares baseline and spatial-region ResNet-18 with and without the historical quality-augmentation policy across seeds 42, 43 and 44. Quality augmentation improved mean macro F1 across 12 corruptions in all six paired comparisons, and both architectures met the prespecified clean-F1 preservation criterion. SRF with augmentation had the highest observed mean clean and corrupted macro F1; independent SRF superiority and an additional interaction benefit were not established. Three seeds do not establish significance, and synthetic stress tests do not establish external-survey generalization.

See the [scientific report](reports/experiments/experiment9b/SCIENTIFIC_REPORT.md), [figures](reports/experiments/experiment9b/figures/) and [numerical data dictionary](reports/experiments/experiment9b/consolidated/DATA_DICTIONARY.md). The validation split has been repeatedly examined; the historical test split is not an untouched holdout.

<img src="assets/cosmic-divider.svg" width="100%" alt="" />

## Experiment 8B — three-seed validation study

Experiment 8 and 8B compare a ResNet-18 baseline, a parameter-matched global control and spatial-region fusion on the same frozen validation split for seeds 42, 43 and 44. Mean clean macro F1 was 0.801302, 0.797039 and 0.800186 respectively; mean macro F1 over 12 synthetic corruptions was 0.733720, 0.714281 and 0.753885. The SRF corruption advantage reversed for seed 43, and one global-control seed showed extreme resolution-induced prediction collapse. These are exploratory results, not evidence of statistical significance or cross-survey generalization. See the [research report](reports/experiments/experiment8b/README.md), [figures](reports/experiments/experiment8b/figures/) and [data dictionary](reports/experiments/experiment8b/consolidated/DATA_DICTIONARY.md). Experiment 8B used validation, while the test split has previously been examined in historical work and is not an untouched holdout.

<img src="assets/cosmic-divider.svg" width="100%" alt="" />

## Current verified status — 24 October 2026

<p align="center">
  <img src="assets/status-telemetry.svg" width="100%" alt="Colab Verification and Smoke-Test Telemetry Snapshot — 24 October 2026" />
</p>

> [!NOTE]
> **Verified in the user's Google Colab runtime:** the official Galaxy10 DECaLS HDF5 dataset downloaded successfully; its SHA-256 matched the expected value `19AEFC477C41BB7F77FF07599A6B82A038DC042F889A111B0D4D98BB755C1571`; the source contains 17,736 RGB images of shape 256×256×3 and labels in `ans`; a NumPy memory-mapped cache was built in about 2.3 minutes; a cache-backed loader was installed; and a ResNet-18 forward/loss/backward smoke test passed on an NVIDIA Tesla T4 with four real images. The observed smoke-test loss was 2.4121. This validates basic pipeline execution only, not accuracy or scientific claims.

> [!WARNING]
> **Historical snapshot:** This October 2026 note predates later experiments and local verification. See [baseline reproducibility](docs/baseline_reproducibility.md) for current evidence. The test split has already been examined and is not an untouched final holdout.

<img src="assets/cosmic-divider.svg" width="100%" alt="" />

## Research question

<p align="center">
  <img src="assets/research-question.svg" width="100%" alt="Core Scientific Research Question" />
</p>

How does image quality affect galaxy-classifier predictions, and can training with realistic image-quality variation plus uncertainty-based rejection reduce unreliable classifications?

<img src="assets/cosmic-divider.svg" width="100%" alt="" />

## Dataset

<p align="center">
  <img src="assets/galaxy10-taxonomy.svg" width="100%" alt="Galaxy10 DECaLS Ten Canonical Morphology Classes (Labels 0-9)" />
</p>

Official Galaxy10 DECaLS HDF5 release: https://zenodo.org/records/10845026. Expected file `data/raw/Galaxy10_DECals.h5`; expected SHA-256 is recorded above. Keep the original ten labels (0–9). Do not silently remap labels.

| Parameter | Specification |
| :--- | :--- |
| **Official Release** | [Zenodo Record `10845026` — Galaxy10 DECaLS](https://zenodo.org/records/10845026) |
| **Canonical File Path** | `data/raw/Galaxy10_DECals.h5` |
| **Expected SHA-256** | `19AEFC477C41BB7F77FF07599A6B82A038DC042F889A111B0D4D98BB755C1571` |
| **Volume & Tensor Schema** | `17,736` RGB galaxy cutouts · `256×256×3` (`uint8`) · target array `ans` |
| **Label Taxonomy** | Original ten morphological classes (`0–9`) strictly retained ([`src/galaxylens/labels.py`](src/galaxylens/labels.py)) |
| **Fast I/O Cache** | Memory-mapped NumPy arrays under `data/cache/` (`~3.5 GB`, built via [`scripts/build_cache.py`](scripts/build_cache.py)) |

<img src="assets/cosmic-divider.svg" width="100%" alt="" />

## Google Colab recovery / setup

<p align="center">
  <img src="assets/pipeline-architecture.svg" width="100%" alt="GalaxyLens-Robust End-to-End Scientific Architecture" />
</p>

1. Upload/extract this ZIP to Colab. The project root should be the extracted `galaxylens` directory.
2. Download the dataset into `data/raw/Galaxy10_DECals.h5` (use resumable `wget -c` if needed).
3. From the project root, run `python scripts/build_cache.py`. The cache is placed at `data/cache/` and is not included in this ZIP because it is about 3.5 GB.
4. Run `pip install -e .` and `pytest -q`.
5. Verify and reuse the existing frozen split manifest; do not regenerate it over an agreed split.
6. Run a short pilot before full training. Confirm the model and batches are on CUDA, loss is finite, checkpoints save, and validation metrics are logged.

> [!IMPORTANT]
> The earlier Colab workspace used `/content/galaxylens`; Colab `/content` is temporary. Do not re-download or rebuild data that already exists and has been verified.

## First-run commands

```bash
pytest -q
```

The existing frozen split, cache, pilot and baseline have already been verified locally. See [baseline reproducibility](docs/baseline_reproducibility.md).

<img src="assets/cosmic-divider.svg" width="100%" alt="" />

## Scientific guardrails

<p align="center">
  <img src="assets/scientific-guardrails.svg" width="100%" alt="Six Scientific Guardrails Enforced Across All Runs" />
</p>

- Use all ten original labels.
- Freeze and reuse one split for fair model comparisons.
- Report macro-F1, per-class metrics and confusion matrices, not accuracy alone.
- Synthetic blur, downsampling, noise and brightness are controlled stress tests, not external survey validation.
- Choose checkpoints and rejection thresholds on validation data only. The existing test split has already been examined and is not an untouched final holdout.
- Do not claim improvement until experiments actually show it.

<img src="assets/cosmic-divider.svg" width="100%" alt="" />

## Brightness Robustness Correction — 2026-10-27

<p align="center">
  <img src="assets/brightness-correction-chart.svg" width="100%" alt="Corrected Brightness Results on the Frozen Test Split" />
</p>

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

> [!CAUTION]
> **Known limitation:** The corrected severity-3 accuracy and macro-F1 are
> available, but corrected per-class metrics and the confusion matrix were not
> recovered in that repaired aggregate. A separate later report,
> `reports/experiments/baseline_corrected/robustness_metrics.json`, contains
> corrected per-class and confusion-matrix details. Do not substitute historical
> brightening details for corrected darkening details.

The existing baseline checkpoint and frozen test split were not changed.
This synthetic stress test does not establish cross-survey generalization.
Do not claim a model improvement without a valid comparison experiment.

<img src="assets/cosmic-divider.svg" width="100%" alt="" />

<details>
<summary><b>🔭 Explore Repository Constellation, CLI Scripts &amp; Tracked Artifacts</b></summary>

<br />

### Repository Structure

```text
GalaxyLens/
├── assets/                     # Custom animated SVG astro-observatory diagrams & telemetry visuals
├── baseline_results/           # Tracked baseline training curves & summary metadata
├── configs/
│   └── default.yaml            # Default seed (42), 80/10/10 split ratios & ResNet-18 hyperparameters
├── data/
│   ├── raw/                    # Place verified Galaxy10_DECals.h5 here (git-ignored)
│   └── splits/                 # Frozen stratified manifests (split_seed42.json, pilot_seed42.json)
├── docs/
│   └── GalaxyLens_Project_Handbook.docx
├── notebooks/
│   └── GalaxyLens_Robust_Colab.ipynb
├── reports/
│   ├── pilot/                  # Pilot run history & summary JSONs
│   └── baseline/               # Baseline history, repaired robustness metrics & historical backups
├── scripts/
│   ├── inspect_dataset.py      # Inspect HDF5 keys, tensor shapes & class counts
│   ├── build_cache.py          # Build fast NumPy memory-mapped image/label cache
│   ├── create_splits.py        # Generate/verify disjoint stratified train/val/test split manifest
│   ├── train.py                # Train baseline or quality-augmented ResNet-18 (val macro-F1 selection)
│   ├── evaluate.py             # Evaluate clean classification metrics & confusion matrix
│   ├── robustness_eval.py      # Controlled synthetic blur, resolution, noise & brightness stress suite
│   └── selective_eval.py       # Validation-calibrated confidence thresholds, ECE & multi-class Brier
├── src/galaxylens/             # Core installable package (data, labels, model, transforms, metrics, uncertainty)
└── tests/                      # Pytest unit tests for data, labels, transforms & uncertainty
```

### Tracked Baseline Validation Curve Artifact

<p align="center">
  <img src="baseline_results/baseline_training_dashboard.png" width="92%" alt="GalaxyLens-Robust Baseline Training Analysis" />
</p>

</details>

<br />

<p align="center">
  <img src="assets/footer-nebula.svg" width="100%" alt="GalaxyLens-Robust Deep-Space Footer" />
</p>
