# Experiment 8: validation-only comparison

Single-seed exploratory study. No Experiment 8 test-set evaluation was performed. The test split has been examined historically and is not an untouched final holdout.

## Matched training and validation

See `protocol.json`, `architecture.md`, each model directory, and the checkpoint SHA-256 values below. Training time is the sum of measured training and validation loop times and excludes checkpoint-writing overhead.

| Model | Accuracy | Macro F1 | Weighted F1 | Best epoch | Parameters | Loop seconds | Validation images/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.82299887 | 0.80190154 | 0.81931991 | 12 | 11181642 | 1163.821 | 302.98 |
| global_control | 0.82356257 | 0.79791137 | 0.81944913 | 8 | 11573066 | 867.185 | 367.48 |
| spatial_region | 0.81961669 | 0.79951267 | 0.81410256 | 11 | 11573066 | 702.438 | 357.81 |

The historical baseline and residual multi-scale results in `model_comparison.json` are contextual references, not matched controls.

## Per-class validation F1

| Class | Baseline | Global control | SRF |
|---|---:|---:|---:|
| Disturbed Galaxies | 0.46242775 | 0.44444444 | 0.43529412 |
| Merging Galaxies | 0.85861183 | 0.85405405 | 0.85294118 |
| Round Smooth Galaxies | 0.92045455 | 0.90038314 | 0.90275229 |
| In-between Round Smooth Galaxies | 0.89847716 | 0.88943489 | 0.89162562 |
| Cigar Shaped Smooth Galaxies | 0.76923077 | 0.74358974 | 0.81159420 |
| Barred Spiral Galaxies | 0.84771574 | 0.85564304 | 0.83200000 |
| Unbarred Tight Spiral Galaxies | 0.72771084 | 0.75061728 | 0.72413793 |
| Unbarred Loose Spiral Galaxies | 0.69902913 | 0.73804971 | 0.71457086 |
| Edge-on Galaxies without Bulge | 0.91228070 | 0.88963211 | 0.90909091 |
| Edge-on Galaxies with Bulge | 0.92307692 | 0.91326531 | 0.92111959 |

## Validation robustness

| Condition | Baseline accuracy / macro F1 | Global control accuracy / macro F1 | SRF accuracy / macro F1 |
|---|---:|---:|---:|
| clean 0 | 0.82299887 / 0.80190154 | 0.82356257 / 0.79791137 | 0.81961669 / 0.79951267 |
| blur 1 | 0.81679820 / 0.79068182 | 0.81961669 / 0.78514508 | 0.82694476 / 0.80569087 |
| blur 2 | 0.80157835 / 0.76802170 | 0.81397971 / 0.77276093 | 0.82356257 / 0.79756536 |
| blur 3 | 0.69954904 / 0.64741465 | 0.76775648 / 0.73181412 | 0.80608794 / 0.77795097 |
| resolution 1 | 0.79706877 / 0.76344621 | 0.80947012 / 0.77010532 | 0.82018038 / 0.79294378 |
| resolution 2 | 0.69278467 / 0.64208374 | 0.74746336 / 0.71935799 | 0.80439684 / 0.77890537 |
| resolution 3 | 0.50958286 / 0.46322092 | 0.09075536 / 0.03286786 | 0.63754228 / 0.60660178 |
| noise 1 | 0.82299887 / 0.80103856 | 0.82187148 / 0.79333763 | 0.82412627 / 0.80163720 |
| noise 2 | 0.81567080 / 0.79474775 | 0.81623450 / 0.78800205 | 0.81679820 / 0.79649095 |
| noise 3 | 0.79763247 / 0.77551011 | 0.79368658 / 0.76941196 | 0.80157835 / 0.78401056 |
| brightness 1 | 0.82018038 / 0.80376897 | 0.80101466 / 0.78149940 | 0.81454340 / 0.80194415 |
| brightness 2 | 0.77846674 / 0.74230460 | 0.72040586 / 0.70213564 | 0.77226607 / 0.76379935 |
| brightness 3 | 0.68771139 / 0.62723218 | 0.36133033 / 0.36558070 | 0.66290868 / 0.66386733 |

## Regional interventions

Zeroing a regional vector before its projection can introduce distribution shift; it does not establish a causal scientific explanation.

| Zeroed | Changed predictions | Accuracy change | Macro F1 change |
|---|---:|---:|---:|
| central | 602 | -0.23788050 | -0.25582642 |
| inner | 50 | +0.00169109 | +0.00075987 |
| outer | 5 | +0.00112740 | +0.00078304 |
| all | 1118 | -0.50507328 | -0.57913056 |

## Selected checkpoints

- `baseline`: `artifacts\checkpoints\experiment8\baseline\epoch_12.pt`; SHA-256 `282290ce0cff4dbd7d3a65584d12fec1b20ddc843e0c744b22e911539241e500`; 12 completed epochs.
- `global_control`: `artifacts\checkpoints\experiment8\global_control\epoch_08.pt`; SHA-256 `f991371693e6200e8007887873efd5cd37b5205d2f106db517816b504f2f89e3`; 12 completed epochs.
- `spatial_region`: `artifacts\checkpoints\experiment8\spatial_region\epoch_11.pt`; SHA-256 `295f4a1cabd1840d5d48a7fe6d9cd0d5a8925e87a9ccb91cd2c75bd5b5ab3b24`; 12 completed epochs.

## Limitations and next work

The first preliminary feasibility checks used a small validation subset despite the requested training-only benchmark; no test rows were used. Corrected training-only measurements are in `feasibility_training_only.json` and were GPU-contended. Desktop GPU contention also affected some training timings. Do not treat timing differences as controlled hardware benchmarks.

A single seed cannot establish statistical significance. Fixed geometric image centres need not correspond to physical galaxy centres, regional zeroing may be out of distribution, and synthetic corruption does not establish cross-survey generalization. The six historical alternative checkpoints are missing. Historical results are not matched controls.

Recommended next work: repeat the matched validation-only comparison with additional predetermined seeds, assess centering sensitivity and independent external data, and review a future final evaluation protocol before using any held-out test data.

Reproduce or resume from PowerShell with `& .\scripts\run_experiment8.ps1`. Existing epoch checkpoints and completed analysis outputs are preserved. If a partial output is inconsistent, the runner stops for inspection.

## Suggested commit groups

1. Architecture-aware loading and restricted checkpoint security.
2. Baseline reproducibility documentation.
3. Spatial-region and global-control architectures, evaluation and tests.
4. Experiment 8 training scripts and validation-only results.
5. Research handoff and current-status updates.
