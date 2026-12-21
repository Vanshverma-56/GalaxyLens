# Experiment 11: EfficientNet-B0 multi-seed and ensembles

**Exploratory validation results.** The frozen validation split has been repeatedly examined, and the historical test split is not an untouched holdout. No independent external generalization or statistical significance is established.

## Training protocol and selected checkpoints

Three seeds use the Experiment 9B frozen splits, quality augmentation, 224-pixel normalization, batch 32, FP32, AdamW and validation macro-F1 selection. Architectures, pretrained recipes and native regularization differ; matched seed labels do not imply identical random draws.

| Seed | Epoch | Accuracy % | Macro F1 % | Weighted F1 % | SHA-256 |
|---:|---:|---:|---:|---:|---|
| 42 | 8 | 84.6110 | 82.4442 | 84.3220 | `7776698e40bc1d5a62263311f7f53a2262fdb1a8d8dc255d794339b0c59bca9c` |
| 43 | 9 | 84.7238 | 82.1674 | 84.1661 | `a2d724efbf5b5ea0f98c513ecf8b49a189b1c8e5fca20594ea02a92963ed7318` |
| 44 | 10 | 84.1601 | 81.9850 | 83.7104 | `18628fd426dbc6eda3a83572a5fda3e21132f5e38ef7434e0b28fe47e8584fa3` |

## Matched control comparisons

Differences are EfficientNet minus the seed-matched quality-augmented control, in percentage points. SD uses n-1.

| Control | Metric | Seed 42 | Seed 43 | Seed 44 | Mean | Sample SD |
|---|---|---:|---:|---:|---:|---:|
| baseline | accuracy | +2.2548 | +1.9729 | +1.2965 | +1.8414 | 0.4925 |
| baseline | macro_f1 | +2.1002 | +2.2677 | +1.9345 | +2.1008 | 0.1666 |
| baseline | weighted_f1 | +2.5489 | +1.7749 | +1.4442 | +1.9227 | 0.5670 |
| spatial_region | accuracy | +1.2401 | +1.8038 | +2.4239 | +1.8226 | 0.5921 |
| spatial_region | macro_f1 | +2.1117 | +1.1588 | +1.7085 | +1.6597 | 0.4783 |
| spatial_region | weighted_f1 | +1.8548 | +1.9187 | +2.0126 | +1.9287 | 0.0794 |

All paired differences were positive for every seed and metric. This descriptive result does not prove an architecture-only effect.

## Ensemble and view results

| Configuration | Views | Accuracy % | Macro F1 % | Weighted F1 % | Inference seconds |
|---|---:|---:|---:|---:|---:|
| efficientnet_42 | 1 | 84.6110 | 82.4442 | 84.3220 | 3.636 |
| efficientnet_43 | 1 | 84.7238 | 82.1674 | 84.1661 | 6.104 |
| efficientnet_44 | 1 | 84.1601 | 81.9850 | 83.7104 | 3.787 |
| efficientnet_three | 1 | 86.6967 | 84.6899 | 86.3770 | 13.527 |
| efficientnet_srf_six | 1 | 86.6967 | 84.6604 | 86.2848 | 25.095 |
| seed42_pair | 1 | 85.7384 | 83.4733 | 85.2238 | 7.497 |
| efficientnet_42 | 4 | 84.4419 | 82.1377 | 84.1361 | 7.275 |
| efficientnet_43 | 4 | 85.9639 | 83.1714 | 85.4937 | 7.805 |
| efficientnet_44 | 4 | 86.0203 | 83.8704 | 85.5415 | 8.024 |
| efficientnet_three | 4 | 87.3732 | 85.0551 | 86.9592 | 23.103 |
| efficientnet_srf_six | 4 | 87.0349 | 85.0513 | 86.5967 | 44.590 |
| seed42_pair | 4 | 86.2458 | 83.9521 | 85.7467 | 14.281 |
| efficientnet_42 | 8 | 84.6674 | 82.3827 | 84.3632 | 12.831 |
| efficientnet_43 | 8 | 86.1894 | 83.5300 | 85.6724 | 13.463 |
| efficientnet_44 | 8 | 86.5276 | 84.2158 | 86.0576 | 15.457 |
| efficientnet_three | 8 | 87.2604 | 84.8115 | 86.8327 | 41.751 |
| efficientnet_srf_six | 8 | 87.1477 | 85.0024 | 86.6859 | 77.143 |
| seed42_pair | 8 | 86.5840 | 84.2570 | 86.1068 | 24.338 |

The three-EfficientNet ensemble with four rotations reached **87.3732% accuracy and 85.0551% macro F1**, the strongest observed configuration. It is an exploratory result on repeatedly examined validation, not an untouched test result. The earlier seed-42 EfficientNet/SRF pair with eight views scored 86.5840% and 84.2570%; it differs in model composition, count and views.

## Per-class performance

Best configuration precision, recall and F1; support counts validation images.

| Class | Precision % | Recall % | F1 % | Support |
|---|---:|---:|---:|---:|
| Disturbed Galaxies | 62.50 | 46.30 | 53.19 | 108 |
| Merging Galaxies | 92.43 | 91.94 | 92.18 | 186 |
| Round Smooth Galaxies | 90.46 | 96.60 | 93.43 | 265 |
| In-between Round Smooth Galaxies | 89.14 | 97.52 | 93.14 | 202 |
| Cigar Shaped Smooth Galaxies | 72.50 | 87.88 | 79.45 | 33 |
| Barred Spiral Galaxies | 89.16 | 88.73 | 88.94 | 204 |
| Unbarred Tight Spiral Galaxies | 82.39 | 79.23 | 80.78 | 183 |
| Unbarred Loose Spiral Galaxies | 82.92 | 75.67 | 79.13 | 263 |
| Edge-on Galaxies without Bulge | 90.85 | 97.89 | 94.24 | 142 |
| Edge-on Galaxies with Bulge | 94.82 | 97.34 | 96.06 | 188 |

Disturbed recall is 46.30%; tight and loose spiral F1 remain below barred spiral F1. Full-precision per-class reports, confusion matrices, probabilities and predictions are in the [ensemble source](../experiment11_multiseed_ensemble/results.json); all three-seed statistics and source reports are in the [multi-seed comparison](../experiment11_multiseed/comparison.json).

## Computation and limitations

Seed 42/43/44 training-loop durations were 1180.44/882.94/721.24 seconds. Peak recorded GPU allocation and reservation were 2.74/3.15 GiB. Main-process working sets exclude worker processes; production GPU utilization, temperature, system RAM and paging were not comprehensively recorded. The seed-42 run slowed considerably; its cause is not established.

Ensemble times sum separately measured sequential member passes plus fusion and exclude checkpoint loading; they are not directly measured ensemble wall times. Saved members were timed in different runs. Synthetic view transformations and this single repeatedly examined dataset do not establish survey robustness, calibration or statistical significance.

Figures: [seed comparison](figures/seed_comparison.png), [ensemble views](figures/ensemble_macro_f1.png), [per-class F1](figures/per_class_f1.png), and [cost tradeoff](figures/cost_tradeoff.png), each also available as SVG. Regenerate and verify from existing records with `python scripts/report_experiment11.py`; selected checkpoint files must be available for hash checks.
