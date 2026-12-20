# Experiment 9B — matched image-quality augmentation

## Result and scope

In this validation-only, three-seed factorial comparison, quality augmentation increased the mean macro F1 across 12 synthetic corruption conditions in **all six** paired architecture/seed comparisons. Both architectures met the prespecified clean-F1 preservation rule. Spatial-region fusion with augmentation had the highest observed mean clean macro F1 (0.8053920327972529) and mean corrupted macro F1 (0.7808934829901666). An independent SRF advantage or an additional interaction benefit was not established: the corresponding paired effects changed sign across seeds.

The highest individual validation accuracy across all 143 epochs was **83.37091319052987%** (SRF with augmentation, seed 42, epoch 12). The highest individual validation macro F1 was **81.0085648006661%** (SRF with augmentation, seed 43, epoch 10). Both were selected checkpoints. Production ran from 2026-12-20 21:55:13 through 2026-12-21 00:12:23 local time: **2 hours 17 minutes 10 seconds**. These observations do not establish statistical significance or scientific novelty.

Original JSON reports and checkpoints are authoritative. Existing `epoch_metrics.csv`, `robustness_metrics.csv`, and `factorial_results.json` retain full source precision. New [consolidated indexes](consolidated/) and their [data dictionary](consolidated/DATA_DICTIONARY.md) expose class reports, matrices, generalization, selected checkpoints, execution decisions and factorial results without replacing those originals. Seed-level results are retained even where averages are presented here.

## Research question and design

The question was whether training-time image-quality augmentation and spatial-region feature fusion independently or jointly improve robustness while preserving clean galaxy morphology classification. The 2×2 cells are standard ResNet-18 / SRF × quality augmentation off / on, each with training seeds 42, 43 and 44. All 12 runs use the same frozen split, data-loader protocol and training budget; no Experiment 8B checkpoint is used as a matched 9B control.

Galaxy10 DECaLS has 17,736 RGB images and ten morphology classes. The dataset SHA-256 recorded at restoration is `19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571`; the frozen split manifest SHA-256 is `050566a52760d19d8656d5f78244a7d6b8293ac00ab2412e78089050a982e5e5`. The training and validation partitions contain 14,188 and 1,774 images. The validation split has been repeatedly examined in this project. The historical test split has already been examined and is **not an untouched holdout**; no new test-split evaluation was performed for 9B.

Both models use the official ImageNet-pretrained ResNet-18 initialization policy. Baseline has 11,181,642 trainable parameters. SRF has 11,573,066: its layer-4 features feed global pooling and deterministic non-overlapping central, inner and outer regional pools, followed by four lightweight projections and a classifier. Radius is normalized by half the shorter feature-map dimension; boundaries are 1/3 and 2/3, with the remaining cells in the outer region. The geometric cutout centre is an assumption and need not be the physical galaxy centre.

Training used 224×224 inputs, ImageNet normalization, random horizontal/vertical flips, AdamW at 0.0003 with weight decay 0.0001, batch 32, full precision, a 12-epoch cap, patience four and strict validation macro-F1 checkpoint selection. Four persistent workers, prefetch factor two, pinned memory and non-blocking transfers were applied in every cell. A SHA-256-derived seed from training seed, epoch and original sample identity drives per-sample Python, NumPy and CPU-Torch augmentation randomness; epoch identity travels with the sampler index. This gives worker-scheduling independence in synthetic tests, but does not establish bitwise equivalence with earlier experiments or across hardware.

For augmentation-on runs, the historical PIL policy is applied **only to training images**, after flips and before resize/normalization: blur probability 0.35, radius 0.3–1.5; resolution probability 0.35, factors 2/3/4, bilinear downsampling and bicubic restoration; brightness probability 0.35, factor 0.75–1.25; Gaussian RGB noise probability 0.30, sigma 1–7 in 8-bit units. Operations are in that order and can co-occur. See [protocol](../../../docs/experiment9b_protocol.md) and source snapshots for full implementation details.

The clean-preservation criterion was specified before production: for each architecture, mean paired clean macro-F1 change with augmentation must be at least −0.01. A positive paired mean F1 change across the 12 non-clean corruptions plus clean preservation was the descriptive success condition. Sample SD uses n−1; it is not a significance test.

## Selected checkpoint results

Values are validation proportions. Best epochs use macro F1, not accuracy. Training time is the sum of training-loop durations, excluding validation and checkpoint operations.

| Model | Seed | Quality | Epochs | Selected | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Training seconds |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 42 | off | 12 | 9 | 0.82976 | 0.80901 | 0.81708 | 0.80442 | 0.82532 | 380.0 |
| Baseline | 42 | on | 11 | 7 | 0.82356 | 0.82070 | 0.80357 | 0.80344 | 0.81773 | 396.3 |
| SRF | 42 | off | 12 | 11 | 0.82300 | 0.80850 | 0.79702 | 0.79105 | 0.81062 | 451.7 |
| SRF | 42 | on | 12 | 12 | 0.83371 | 0.82094 | 0.80267 | 0.80333 | 0.82467 | 568.8 |
| Baseline | 43 | off | 12 | 11 | 0.82131 | 0.79582 | 0.79922 | 0.79227 | 0.81600 | 654.6 |
| Baseline | 43 | on | 12 | 12 | 0.82751 | 0.79914 | 0.80601 | 0.79900 | 0.82391 | 809.1 |
| SRF | 43 | off | 12 | 8 | 0.83258 | 0.82409 | 0.79896 | 0.80297 | 0.82535 | 697.7 |
| SRF | 43 | on | 12 | 10 | 0.82920 | 0.82698 | 0.81037 | 0.81009 | 0.82247 | 567.5 |
| Baseline | 44 | off | 12 | 9 | 0.81905 | 0.80230 | 0.80211 | 0.79863 | 0.81390 | 563.1 |
| Baseline | 44 | on | 12 | 8 | 0.82864 | 0.80380 | 0.80501 | 0.80051 | 0.82266 | 511.6 |
| SRF | 44 | off | 12 | 8 | 0.82074 | 0.79583 | 0.80588 | 0.79735 | 0.81463 | 350.5 |
| SRF | 44 | on | 12 | 11 | 0.81736 | 0.80136 | 0.81160 | 0.80277 | 0.81698 | 346.9 |

Baseline/on seed 42 stopped at epoch 11 after four stale epochs; three other cells reached patience four exactly at the epoch-12 budget. Other cells reached the budget without hitting patience earlier. A higher accuracy can occur at a non-selected epoch: for example baseline/off seed 44 reached 0.82469 at epoch 12, while its macro-F1-selected epoch 9 had accuracy 0.81905. Full epoch histories and hashes are in `epoch_metrics.csv`.

## Multi-seed and paired comparisons

| Configuration | Clean accuracy mean ± SD | Clean macro F1 mean ± SD | Weighted F1 mean ± SD | Mean corrupted macro F1 ± SD |
|---|---:|---:|---:|---:|
| Baseline off | 0.823375 ± 0.005646 | 0.798438 ± 0.006078 | 0.818404 ± 0.006078 | 0.735141 ± 0.020416 |
| Baseline on | 0.826569 ± 0.002664 | 0.800981 ± 0.002260 | 0.821435 ± 0.003268 | 0.776512 ± 0.004111 |
| SRF off | 0.825442 ± 0.006286 | 0.797122 ± 0.005961 | 0.816868 ± 0.007612 | 0.731955 ± 0.017021 |
| SRF on | 0.826757 ± 0.008443 | 0.805392 ± 0.004074 | 0.821375 ± 0.003963 | 0.780893 ± 0.006374 |

Paired on-minus-off clean F1 changes for seeds 42/43/44 are −0.000977/+0.006731/+0.001875 for baseline (mean +0.002543) and +0.012272/+0.007117/+0.005420 for SRF (mean +0.008270). Both exceed the −0.01 preservation threshold. Corresponding mean-corrupted-F1 changes are +0.055684/+0.054269/+0.014161 (baseline; mean +0.041371) and +0.025196/+0.071967/+0.049651 (SRF; mean +0.048938).

For mean corrupted F1, the augmentation main effect averaged over architectures is +0.045155; the SRF architecture main effect averaged over augmentation levels is +0.000598; the interaction is +0.007567. Interaction seed values are −0.030487/+0.017698/+0.035490. SRF minus baseline without augmentation is +0.028851/−0.011274/−0.027134, and with augmentation is −0.001637/+0.006424/+0.008356. The effect changes sign; no independent SRF superiority or additional interaction benefit is established.

## Robustness and held-out synthetic operators

Mean macro F1 across three severities for each degradation type:

| Configuration | Blur | Resolution | Noise | Brightness |
|---|---:|---:|---:|---:|
| Baseline off | 0.774025 | 0.700265 | 0.789775 | 0.676499 |
| Baseline on | 0.795441 | 0.760565 | 0.791233 | 0.758809 |
| SRF off | 0.757833 | 0.656366 | 0.792339 | 0.721282 |
| SRF on | 0.799420 | 0.760102 | 0.798480 | 0.765572 |

Severe resolution and brightness showed large average gains, but not every condition improved. Baseline noise severity 3 decreased slightly in mean macro F1 (0.783964 to 0.783588), and individual SRF seeds also regressed under some noise and mild-brightness settings. Full per-condition accuracy/F1, all seeds, class metrics and matrices remain available in the original robustness JSON and consolidated tables.

For each severity below, values are mean validation **accuracy / macro F1** across the three seeds:

| Condition | Baseline off | Baseline on | SRF off | SRF on |
|---|---:|---:|---:|---:|
| Blur 1 | .8175 / .7840 | .8253 / .7996 | .8159 / .7867 | .8269 / .8048 |
| Blur 2 | .8168 / .7807 | .8256 / .7971 | .7993 / .7623 | .8234 / .8004 |
| Blur 3 | .7924 / .7574 | .8166 / .7897 | .7689 / .7245 | .8181 / .7930 |
| Resolution 1 | .8170 / .7814 | .8273 / .7989 | .7961 / .7589 | .8241 / .8010 |
| Resolution 2 | .7854 / .7501 | .8174 / .7905 | .7610 / .7150 | .8183 / .7942 |
| Resolution 3 | .6129 / .5693 | .7135 / .6923 | .5319 / .4951 | .7230 / .6851 |
| Noise 1 | .8209 / .7953 | .8249 / .7974 | .8260 / .7976 | .8266 / .8018 |
| Noise 2 | .8183 / .7901 | .8191 / .7927 | .8241 / .7972 | .8241 / .8004 |
| Noise 3 | .8078 / .7840 | .8110 / .7836 | .8108 / .7823 | .8147 / .7933 |
| Brightness 1 | .8042 / .7805 | .8204 / .7955 | .8130 / .7903 | .8209 / .7959 |
| Brightness 2 | .7401 / .7074 | .7980 / .7722 | .7527 / .7294 | .8065 / .7776 |
| Brightness 3 | .5970 / .5416 | .7377 / .7087 | .6712 / .6441 | .7614 / .7232 |

JPEG quality 20 mean accuracy/macro F1 off/on was .80271/.77211 and .81360/.79143 for baseline, and .78222/.76083 and .81172/.79106 for SRF; all six paired F1 comparisons improved. Gamma 0.6 means were .78692/.75618 and .79425/.77323 for baseline, and .78129/.74912 and .78467/.76371 for SRF. Gamma F1 improved for all baseline seeds, but SRF seed 43 and 44 decreased slightly. JPEG and gamma are held-out synthetic operators applied to the **same validation images**; gamma also relates to brightness changes. They are not external astronomical survey validation.

## Class-level observations

Disturbed galaxies remain difficult: mean clean recall ranges from 0.299 to 0.398 across the four cells, with F1 below 0.46. Baseline augmentation raises tight-spiral recall from 0.692 to 0.818 while reducing its precision from 0.752 to 0.694; loose-spiral recall falls from 0.753 to 0.673. SRF augmentation reduces mean tight-spiral F1 from 0.750 to 0.722 and loose-spiral F1 from 0.711 to 0.695. In the baseline-on cell, summed across the three repeated runs on the same validation images, 112 loose spirals were classified as tight and 41 tight as loose. These are repeated predictions, not independent samples. The cigar-shaped class has only 33 validation examples, making its metrics especially sensitive to individual predictions.

| Class (validation support) | Baseline off F1 | Baseline on F1 | SRF off F1 | SRF on F1 |
|---|---:|---:|---:|---:|
| Disturbed (108) | .4510 | .4578 | .3960 | .4443 |
| Merging (186) | .8576 | .8355 | .8626 | .8624 |
| Round smooth (265) | .9061 | .9100 | .9015 | .9155 |
| In-between round smooth (202) | .8956 | .9133 | .8935 | .9205 |
| Cigar smooth (33) | .7554 | .7408 | .7729 | .7948 |
| Barred spiral (204) | .8663 | .8517 | .8595 | .8511 |
| Unbarred tight spiral (183) | .7168 | .7470 | .7505 | .7219 |
| Unbarred loose spiral (263) | .7247 | .7176 | .7113 | .6951 |
| Edge-on without bulge (142) | .8970 | .9147 | .9028 | .9148 |
| Edge-on with bulge (188) | .9138 | .9213 | .9207 | .9335 |

Values are means of seed-specific validation F1, not F1 recomputed after pooling. Full precision/recall/F1/support by seed and epoch is in `consolidated/per_class_metrics.csv`.

## Computation, preservation and limitations

The production log records 143 epochs on Windows 11 with Python 3.11.9, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and an NVIDIA RTX 5050 Laptop GPU. Training loops totaled **6,297.7882526 seconds** and validation loops **509.9366393 seconds**; total wall time was 8,230 seconds. The remaining approximately 1,422.275 seconds includes evaluation, checkpoint I/O, startup, hashing and orchestration, which were not timed separately. Overall loop throughput was 322.16 training images/s and 497.48 validation images/s. Peak recorded GPU allocation was 944,105,472 bytes, reservation 1,348,468,736 bytes, and peak **main-process** working set 2,472,800,256 bytes; production did not record total worker/system RAM, GPU utilization/temperature, paging or disk counters.

Some runs slowed and later recovered, but no production telemetry identifies the cause. The prior zero-worker Experiment 9 and the synthetic/real feasibility benchmarks used different workloads and conditions. Their observed throughput ratios are not controlled causal speedup estimates. The pre-production sustained test showed approximately 1.1–1.25 GiB minimum available RAM and high system-wide page-input activity; its measurements must not be represented as production telemetry.

All 143 epoch checkpoint hashes were checked against their saved epoch records in the read-only audit. The 12 selected checkpoints were loaded with restricted deserialization and checked for architecture, class ordering and configuration. The initial separate local backup is `C:\Users\VANSH\OneDrive\Documents\GalaxyLens_Checkpoint_Backup\experiment9b_production_20261221`; its preservation manifest covers the original checkpoints, reports, logs and source snapshot. Generated reporting assets are included in a separately verified supplement where present. Local verification does not establish OneDrive cloud synchronization.

The historical baseline, quality, multi-scale, attention, residual multi-scale and Experiment 8/8B results in the historical figure are **unmatched contextual references**:

| Prior experiment | Validation macro F1 |
|---|---:|
| Historical baseline | .803792 |
| Historical quality augmentation | .783348 |
| Historical multi-scale | .789690 |
| Historical attention fusion | .804024 |
| Historical residual multi-scale | .809168 |
| Experiment 8B baseline / SRF, three-seed means | .801302 / .800186 |

Three seeds, one repeatedly inspected validation split, synthetic stressors, class imbalance, selected checkpoints and an already examined historical test split limit inference. No test-set tuning, significance claim or claim of scientific novelty follows from these results.

Recommended next step: prespecify an evaluation of augmented baseline and augmented SRF on genuinely independent observational data, retaining class-wise and image-quality analyses. Additional training seeds or held-out synthetic settings can characterize stability but cannot replace external validation.

## Figures and reproducibility

The [figure directory](figures/) contains PNG and SVG versions of loss and learning curves, clean performance, corruption means and severity curves, paired augmentation effects, interaction, JPEG/gamma, per-class F1, confusion matrices, computational curves, runtime, historical context and clean/robustness trade-off. Individual seeds are shown where applicable. Recreate into an **empty** output directory from repository root:

```powershell
.\.venv\Scripts\python.exe scripts\visualize_experiment9b.py --output-dir <empty-output-directory>
```

The visualization script reads saved reports only. `scripts/verify_experiment9b_consolidation.py` independently checks tabular exports against original records; it refuses to overwrite its existing verification record. See the data dictionary for units and aggregation details.
