# Experiment 8B: validation-only multi-seed comparison

Three seeds are exploratory; no statistical significance is established. No test split was used.

| Model | Clean macro F1 mean ± sample SD | Mean over 12 corruptions ± sample SD |
|---|---:|---:|
| baseline | 0.801302 ± 0.003826 | 0.733720 ± 0.013945 |
| global_control | 0.797039 ± 0.001946 | 0.714281 ± 0.041457 |
| spatial_region | 0.800186 ± 0.001579 | 0.753885 ± 0.011947 |

| Seed | Model | Clean macro F1 | Mean corrupted macro F1 | Resolution-3 predictions in class 8 |
|---:|---|---:|---:|---:|
| 42 | baseline | 0.801902 | 0.718289 | 157 / 1774 |
| 42 | global_control | 0.797911 | 0.667668 | 1750 / 1774 |
| 42 | spatial_region | 0.799513 | 0.764284 | 188 / 1774 |
| 43 | baseline | 0.797211 | 0.745421 | 148 / 1774 |
| 43 | global_control | 0.794810 | 0.747026 | 180 / 1774 |
| 43 | spatial_region | 0.799055 | 0.740834 | 205 / 1774 |
| 44 | baseline | 0.804792 | 0.737448 | 234 / 1774 |
| 44 | global_control | 0.798395 | 0.728147 | 211 / 1774 |
| 44 | spatial_region | 0.801990 | 0.756536 | 197 / 1774 |

| Paired comparison | Metric | Seed 42 | Seed 43 | Seed 44 | Mean | Sample SD |
|---|---|---:|---:|---:|---:|---:|
| spatial_region_minus_global_control | clean_macro_f1 | 0.001601 | 0.004245 | 0.003594 | 0.003147 | 0.001378 |
| spatial_region_minus_global_control | mean_corrupted_macro_f1 | 0.096616 | -0.006192 | 0.028388 | 0.039604 | 0.052313 |
| spatial_region_minus_baseline | clean_macro_f1 | -0.002389 | 0.001844 | -0.002803 | -0.001116 | 0.002571 |
| spatial_region_minus_baseline | mean_corrupted_macro_f1 | 0.045995 | -0.004587 | 0.019087 | 0.020165 | 0.025308 |
| global_control_minus_baseline | clean_macro_f1 | -0.003990 | -0.002401 | -0.006397 | -0.004263 | 0.002012 |
| global_control_minus_baseline | mean_corrupted_macro_f1 | -0.050621 | 0.001605 | -0.009301 | -0.019439 | 0.027550 |

| Seed | Zeroed region | Changed predictions | Macro F1 change |
|---:|---|---:|---:|
| 42 | central | 602 | -0.255826 |
| 42 | inner | 50 | +0.000760 |
| 42 | outer | 5 | +0.000783 |
| 42 | all | 1118 | -0.579131 |
| 43 | central | 466 | -0.186411 |
| 43 | inner | 47 | -0.000068 |
| 43 | outer | 18 | -0.004676 |
| 43 | all | 1177 | -0.568541 |
| 44 | central | 814 | -0.289286 |
| 44 | inner | 77 | -0.019054 |
| 44 | outer | 13 | -0.001337 |
| 44 | all | 1215 | -0.570282 |

Class 8 is Edge-on Galaxies without Bulge. Full predicted-class counts and all condition metrics are in `comparison.json`; full ablation transitions are in the original seed-42 report and the seed-specific directories. Region zeroing may induce distribution shift and does not establish causality. Synthetic corruptions do not establish cross-survey generalization.

## Scientific audit and interpretation

All results below are proportions on the same 1,774-image **validation** split, not test results. Seed 42 is Experiment 8; seeds 43 and 44 are Experiment 8B. The frozen manifest SHA-256 is `050566a52760d19d8656d5f78244a7d6b8293ac00ab2412e78089050a982e5e5`. Its unique train/validation/test indices number 14,188/1,774/1,774, are pairwise disjoint and cover 17,736 samples. The test split was examined historically and is not an untouched holdout. Source JSON files and full-precision exports in [consolidated](consolidated/) remain authoritative.

Training configurations record the same ImageNet pretrained ResNet-18 backbone initialization policy, 224-pixel inputs, ImageNet normalization, horizontal/vertical random flips, AdamW (learning rate 0.0003, weight decay 0.0001), batch size 32, full precision, 12-epoch cap, patience 4 and validation macro-F1 selection. Seeds change training randomness, not the frozen split. Architectures and task heads differ by design; alternative models align the augmentation RNG to the baseline after initialization. Hardware timing was not controlled as a benchmark. Configuration equivalence does not prove bitwise identical augmentation in every possible runtime.

Each of the nine selected epochs is the maximum recorded validation macro F1. Replaying the strict-improvement and patience rule on each history agrees with all stop points: seed 43 stops at epoch 11 for all models; seed 44 global control stops at 11; the other five reach 12. Seed 42 global control and seed 44 baseline reach patience four **at epoch 12**, coincident with the epoch budget; the consolidated `stop_reason_derived` labels these as budget, so both conditions apply. Training code uses train and validation indices; robustness and ablation records and scripts specify validation. No Experiment 8B test evaluation was found in the saved records; this is an evidence-based audit, not proof about unrecorded external activity.

### Clean selected checkpoints

| Model | Seed | Epoch | Accuracy | Macro F1 | Weighted F1 | Highest recorded epoch accuracy (epoch) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 42 | 12 | 0.8229988726042841 | 0.8019015373362267 | 0.8193199140957823 | 0.8229988726042841 (12) |
| Baseline | 43 | 7 | 0.8151071025930101 | 0.7972112784172687 | 0.8103164067992451 | 0.8184892897406990 (11) |
| Baseline | 44 | 8 | 0.8224351747463360 | 0.8047924769052314 | 0.8176742717693870 | 0.8348365276211951 (12) |
| Global control | 42 | 8 | 0.8235625704622322 | 0.7979113728194600 | 0.8194491269497594 | 0.8235625704622322 (8) |
| Global control | 43 | 7 | 0.8241262683201804 | 0.7948098031925310 | 0.8145544219623042 | 0.8241262683201804 (7) |
| Global control | 44 | 7 | 0.8246899661781285 | 0.7983953476834729 | 0.8215230623453683 | 0.8246899661781285 (7) |
| SRF | 42 | 11 | 0.8196166854565953 | 0.7995126697641870 | 0.8141025558437359 | 0.8320180383314544 (12) |
| SRF | 43 | 7 | 0.8224351747463360 | 0.7990549141512483 | 0.8160492916570736 | 0.8224351747463360 (7) |
| SRF | 44 | 11 | 0.8246899661781285 | 0.8019897806466660 | 0.8225494768426188 | 0.8246899661781285 (11) |

Highest accuracy is descriptive, not the checkpoint-selection criterion. Means ± sample SD across three seeds:

| Model | Accuracy | Macro F1 | Weighted F1 | Mean F1 across 12 corruptions |
|---|---:|---:|---:|---:|
| Baseline | 0.820180 ± 0.004403 | 0.801302 ± 0.003826 | 0.815770 ± 0.004794 | 0.733720 ± 0.013945 |
| Global control | 0.824126 ± 0.000564 | 0.797039 ± 0.001946 | 0.818509 ± 0.003578 | 0.714281 ± 0.041457 |
| SRF | 0.822247 ± 0.002542 | 0.800186 ± 0.001579 | 0.817567 ± 0.004423 | 0.753885 ± 0.011947 |

Clean macro F1 SRF minus baseline by seed is -0.002389, +0.001844, -0.002803 (mean -0.001116); SRF minus global is +0.001601, +0.004245, +0.003594 (mean +0.003147). The corresponding paired mean-corrupted differences are +0.045995, -0.004587, +0.019087 (mean +0.020165) versus baseline and +0.096616, -0.006192, +0.028388 (mean +0.039604) versus global. Seed 43 reverses both robustness comparisons. The seed-42 global-control collapse has a large influence on its mean. These are descriptive comparisons, not statistical significance or causal proof.

Selected-checkpoint F1 for the three requested classes (seeds 42 / 43 / 44):

| Model | Disturbed (support 108) | Unbarred loose spiral (263) | Unbarred tight spiral (183) |
|---|---|---|---|
| Baseline | 0.462428 / 0.432432 / 0.482412 | 0.699029 / 0.692737 / 0.710059 | 0.727711 / 0.696697 / 0.745562 |
| Global control | 0.444444 / 0.363636 / 0.469388 | 0.738050 / 0.734615 / 0.687243 | 0.750617 / 0.753709 / 0.734411 |
| SRF | 0.435294 / 0.471910 / 0.460784 | 0.714571 / 0.731610 / 0.720887 | 0.724138 / 0.720721 / 0.737143 |

SRF is not uniformly best in these classes. Full precision, precision/recall/support and all ten classes are in `consolidated/per_class_metrics.csv`; scope `epoch_validation` and the selected epoch identify clean results.

Zeroing the central features decreases macro F1 by 0.255826, 0.186411 and 0.289286 for seeds 42, 43 and 44, changing 602, 466 and 814 predictions respectively. This is consistently the largest single-region effect, but zeroing changes the feature distribution and does not establish what physical features the network uses. All-region zeroing decreases macro F1 by 0.579131, 0.568541 and 0.570282. See the earlier table and the source JSON for every region.

At resolution severity 3, the seed-42 global control predicts class 8 for 1,750/1,774 images; seeds 43/44 predict that class 180/211 times. Baseline counts are 157/148/234 and SRF 188/205/197. Thus the extreme class-8 collapse did not recur in the other two global-control runs; its mechanism is unknown. See the prediction-distribution figure for the other classes.

The baseline has 11,181,642 trainable parameters; both global control and SRF have 11,573,066 (+391,424, about 3.50%). Across run-level means, training throughput spans 174.9–297.3, 215.5–283.2 and 260.5–294.4 images/s for baseline, global and SRF respectively; validation spans 377.6–596.6, 411.8–589.7 and 449.6–591.7 images/s. Selected-epoch peak allocated VRAM is approximately 0.873, 0.879 and 0.879 GiB, and reserved VRAM 1.139, 1.147 and 1.256 GiB. Seed-42 execution conditions differed, including GPU sharing during earlier feasibility work; throughput is observational and cannot establish a fair speed ranking. Per-epoch numbers are retained in `consolidated/computational_efficiency.csv`.

### Figures and reproducibility

Run `.venv\Scripts\python.exe scripts\visualize_experiment8b.py` from the repository root. The script reads consolidated CSV files only and emits PNG and SVG into [figures](figures/): loss and validation curves; clean seed means/SD; all corruption curves; mean corrupted macro F1; per-class F1; ablations; resolution-3 prediction distributions; efficiency; and parameters versus performance. Faint lines or individual markers expose seed variation. It does not load models or data.

### Limitations and Experiment 9 recommendation

Only three seeds and one validation split were used; repeated validation inspection can itself induce selection bias. Synthetic corruption does not demonstrate astronomical cross-survey generalization. No significance or novelty is claimed. Eight seed-43/44 ablation resource measurements were not recorded; two available execution logs lack terminal timestamps/outcomes; per-model wall-clock boundaries were not recorded. The local checkpoint backup is hash-verified, but OneDrive cloud synchronization is unverified. `independent_audit.json` mistakenly records 3 checked numeric leaves; `independent_audit_correction.json` records the reverified actual count, 46,664. The original audit was retained.

**Recommended next experiment: matched image-quality augmentation (B).** Hypothesis: the same prespecified realistic degradation augmentation improves average corruption robustness compared with no quality augmentation, without an unacceptable clean macro-F1 loss. Compare augmented and unaugmented baseline and SRF under the same seed, optimizer, initialization, schedule and selection protocol; existing unaugmented runs are contextual controls, with fresh matched controls if runtime permits. Prespecify clean macro F1 and equal-weighted 12-corruption macro F1, per-seed paired differences, class-wise metrics and severe-resolution prediction distributions; use a held-out corruption severity or external data if available to assess generalization. Region dropout (A) directly tests the central-feature sensitivity but zeroing effects alone do not establish a mechanism. Combining both changes (C) initially confounds attribution; reserve it for a factorial follow-up. Alternative architecture/training changes (D) are less directly motivated until the observed quality sensitivity is characterized. A minimal baseline/SRF augmented 3-seed design adds six runs of at most 12 epochs; with fresh controls, 12 runs. Current observed epoch loops and evaluation suggest roughly 1.5–3 GPU hours for six runs plus corruption evaluation and overhead; actual time varies with contention and early stopping. No Experiment 9 work has been run.
