# Experiment 10: ensembles and test-time views

**Status:** completed, exploratory validation only. The frozen validation split has been examined repeatedly; the historical test split has also previously been examined and is not an untouched holdout. These results do not establish independent or external-survey generalization.

## Design and verification

Six Experiment 9B quality-augmented checkpoints (baseline and SRF, seeds 42, 43, 44) were evaluated individually and in equal-weight probability ensembles of three baseline models, three SRF models, and all six. Each group used identity, four quarter-turn rotations, and eight rotations/reflections after the standard transform. All 27 configurations produced 1,774 predictions (100% coverage); no abstention was used.

The saved prediction arrays, accuracy, macro and weighted F1, confusion matrices and ensemble probability averages were independently checked, and all six checkpoint hashes matched the saved records. The split metadata identifies validation. This audit does not independently prove which samples were loaded at runtime; it verifies the saved IDs, labels, probabilities and execution records.

The execution log spans 2026-12-21 10:49:34 to 10:52:52 local time (3 minutes 18 seconds); saved result timestamps span 140.516578 seconds. See [protocol](../../../docs/experiment10_protocol.md) for the view definition and [results.json](results.json) for full-precision predictions, per-class precision/recall/F1/support, confusion matrices and provenance.

## Complete classification results

| Configuration | Views | Accuracy % | Macro F1 % | Weighted F1 % | Inference seconds |
|---|---|---:|---:|---:|---:|
| baseline_42 | 1 | 82.3563 | 80.3440 | 81.7732 | 6.588 |
| baseline_43 | 1 | 82.7508 | 79.8996 | 82.3912 | 3.739 |
| baseline_44 | 1 | 82.8636 | 80.0505 | 82.2662 | 3.878 |
| spatial_region_42 | 1 | 83.3709 | 80.3325 | 82.4672 | 3.861 |
| spatial_region_43 | 1 | 82.9200 | 81.0086 | 82.2474 | 3.809 |
| spatial_region_44 | 1 | 81.7362 | 80.2765 | 81.6978 | 3.895 |
| baseline_ensemble | 1 | 84.8929 | 81.9643 | 84.2652 | 14.205 |
| srf_ensemble | 1 | 84.6674 | 82.8420 | 84.1882 | 11.565 |
| all_six_ensemble | 1 | 85.8512 | 83.4849 | 85.3465 | 25.769 |
| baseline_42 | 4 | 82.8636 | 80.1218 | 82.1920 | 6.867 |
| baseline_43 | 4 | 84.1601 | 81.7942 | 83.8127 | 6.906 |
| baseline_44 | 4 | 83.0891 | 80.9799 | 82.5820 | 7.163 |
| spatial_region_42 | 4 | 84.2165 | 80.5641 | 83.2434 | 7.006 |
| spatial_region_43 | 4 | 84.3856 | 82.2228 | 83.7840 | 7.114 |
| spatial_region_44 | 4 | 83.6528 | 82.1295 | 83.5767 | 7.365 |
| baseline_ensemble | 4 | 85.1747 | 82.9567 | 84.6305 | 20.936 |
| srf_ensemble | 4 | 85.6821 | 83.6093 | 85.2065 | 21.484 |
| all_six_ensemble | 4 | 85.5130 | 83.5079 | 84.9841 | 42.419 |
| baseline_42 | 8 | 83.0891 | 80.9793 | 82.4526 | 11.210 |
| baseline_43 | 8 | 84.3856 | 81.8496 | 84.0149 | 11.158 |
| baseline_44 | 8 | 83.3145 | 80.6789 | 82.8172 | 11.718 |
| spatial_region_42 | 8 | 84.8365 | 81.1956 | 83.8614 | 11.507 |
| spatial_region_43 | 8 | 84.2728 | 81.7835 | 83.6633 | 11.777 |
| spatial_region_44 | 8 | 83.3709 | 81.7204 | 83.3210 | 12.107 |
| baseline_ensemble | 8 | 84.9493 | 82.5149 | 84.4142 | 34.085 |
| srf_ensemble | 8 | 86.1894 | 83.9455 | 85.6907 | 35.390 |
| all_six_ensemble | 8 | 85.7948 | 83.4619 | 85.2608 | 69.475 |

The best individual accuracy was SRF seed 42 with eight views (84.8365%); the best individual macro F1 was SRF seed 43 with four rotations (82.2228%). The eight-view SRF ensemble had the highest overall accuracy (86.1894%) and macro F1 (83.9455%). Six configurations reached 85% accuracy; none reached 85% macro F1.

## Ensemble comparisons

All ensemble configurations exceeded each constituent on accuracy and macro F1 at the same view setting. Changes below are ensemble minus constituent, in percentage points. Full-precision differences are in [comparisons.csv](comparisons.csv).

| Ensemble | Views | Constituent | Accuracy change | Macro F1 change |
|---|---|---|---:|---:|
| baseline_ensemble | identity | baseline_42 | +2.5366 | +1.6203 |
| baseline_ensemble | identity | baseline_43 | +2.1421 | +2.0646 |
| baseline_ensemble | identity | baseline_44 | +2.0293 | +1.9137 |
| srf_ensemble | identity | spatial_region_42 | +1.2965 | +2.5095 |
| srf_ensemble | identity | spatial_region_43 | +1.7475 | +1.8334 |
| srf_ensemble | identity | spatial_region_44 | +2.9312 | +2.5654 |
| all_six_ensemble | identity | baseline_42 | +3.4949 | +3.1409 |
| all_six_ensemble | identity | baseline_43 | +3.1003 | +3.5853 |
| all_six_ensemble | identity | baseline_44 | +2.9876 | +3.4344 |
| all_six_ensemble | identity | spatial_region_42 | +2.4803 | +3.1524 |
| all_six_ensemble | identity | spatial_region_43 | +2.9312 | +2.4764 |
| all_six_ensemble | identity | spatial_region_44 | +4.1150 | +3.2084 |
| baseline_ensemble | rotations4 | baseline_42 | +2.3112 | +2.8349 |
| baseline_ensemble | rotations4 | baseline_43 | +1.0147 | +1.1625 |
| baseline_ensemble | rotations4 | baseline_44 | +2.0857 | +1.9768 |
| srf_ensemble | rotations4 | spatial_region_42 | +1.4656 | +3.0451 |
| srf_ensemble | rotations4 | spatial_region_43 | +1.2965 | +1.3865 |
| srf_ensemble | rotations4 | spatial_region_44 | +2.0293 | +1.4798 |
| all_six_ensemble | rotations4 | baseline_42 | +2.6494 | +3.3861 |
| all_six_ensemble | rotations4 | baseline_43 | +1.3529 | +1.7136 |
| all_six_ensemble | rotations4 | baseline_44 | +2.4239 | +2.5280 |
| all_six_ensemble | rotations4 | spatial_region_42 | +1.2965 | +2.9438 |
| all_six_ensemble | rotations4 | spatial_region_43 | +1.1274 | +1.2851 |
| all_six_ensemble | rotations4 | spatial_region_44 | +1.8602 | +1.3784 |
| baseline_ensemble | dihedral8 | baseline_42 | +1.8602 | +1.5356 |
| baseline_ensemble | dihedral8 | baseline_43 | +0.5637 | +0.6653 |
| baseline_ensemble | dihedral8 | baseline_44 | +1.6347 | +1.8360 |
| srf_ensemble | dihedral8 | spatial_region_42 | +1.3529 | +2.7499 |
| srf_ensemble | dihedral8 | spatial_region_43 | +1.9166 | +2.1620 |
| srf_ensemble | dihedral8 | spatial_region_44 | +2.8185 | +2.2251 |
| all_six_ensemble | dihedral8 | baseline_42 | +2.7057 | +2.4826 |
| all_six_ensemble | dihedral8 | baseline_43 | +1.4092 | +1.6123 |
| all_six_ensemble | dihedral8 | baseline_44 | +2.4803 | +2.7830 |
| all_six_ensemble | dihedral8 | spatial_region_42 | +0.9583 | +2.2663 |
| all_six_ensemble | dihedral8 | spatial_region_43 | +1.5220 | +1.6784 |
| all_six_ensemble | dihedral8 | spatial_region_44 | +2.4239 | +1.7415 |

## Test-time views

Changes are versus the same group with identity views, in percentage points. Four rotations generally helped but reduced baseline seed 42 macro F1; eight views did not consistently outperform four. The all-six ensemble did not materially benefit. Full precision is in [view_comparisons.csv](view_comparisons.csv).

| Configuration | Views | Accuracy change | Macro F1 change |
|---|---|---:|---:|
| baseline_42 | rotations4 | +0.5073 | -0.2222 |
| baseline_43 | rotations4 | +1.4092 | +1.8946 |
| baseline_44 | rotations4 | +0.2255 | +0.9294 |
| spatial_region_42 | rotations4 | +0.8455 | +0.2316 |
| spatial_region_43 | rotations4 | +1.4656 | +1.2142 |
| spatial_region_44 | rotations4 | +1.9166 | +1.8529 |
| baseline_ensemble | rotations4 | +0.2818 | +0.9924 |
| srf_ensemble | rotations4 | +1.0147 | +0.7673 |
| all_six_ensemble | rotations4 | -0.3382 | +0.0230 |
| baseline_42 | dihedral8 | +0.7328 | +0.6352 |
| baseline_43 | dihedral8 | +1.6347 | +1.9500 |
| baseline_44 | dihedral8 | +0.4510 | +0.6283 |
| spatial_region_42 | dihedral8 | +1.4656 | +0.8631 |
| spatial_region_43 | dihedral8 | +1.3529 | +0.7749 |
| spatial_region_44 | dihedral8 | +1.6347 | +1.4439 |
| baseline_ensemble | dihedral8 | +0.0564 | +0.5506 |
| srf_ensemble | dihedral8 | +1.5220 | +1.1035 |
| all_six_ensemble | dihedral8 | -0.0564 | -0.0230 |

## Per-class performance

F1 for two leading configurations; changes are versus the mean constituent F1 under the same views, in percentage points. Disturbed, tight spiral and loose spiral remain relatively difficult.

| Class | All-six identity F1 % (change) | SRF eight-view F1 % (change) |
|---|---:|---:|
| Disturbed Galaxies | 48.62 (+3.51) | 53.63 (+8.15) |
| Merging Galaxies | 89.19 (+4.29) | 89.87 (+1.50) |
| Round Smooth Galaxies | 92.73 (+1.45) | 92.34 (+0.49) |
| In-between Round Smooth Galaxies | 92.75 (+1.06) | 93.43 (+1.43) |
| Cigar Shaped Smooth Galaxies | 79.41 (+2.63) | 79.41 (+2.78) |
| Barred Spiral Galaxies | 89.76 (+4.61) | 90.91 (+3.63) |
| Unbarred Tight Spiral Galaxies | 77.92 (+4.47) | 77.01 (+2.49) |
| Unbarred Loose Spiral Galaxies | 75.40 (+4.77) | 76.38 (+2.72) |
| Edge-on Galaxies without Bulge | 93.71 (+2.23) | 92.15 (+0.25) |
| Edge-on Galaxies with Bulge | 95.36 (+2.62) | 94.33 (+0.35) |

## Cost, reproducibility and limitations

Individual pass times include data preparation and GPU inference and exclude checkpoint loading. Ensemble times are composed sums of separately measured sequential member passes plus measured CPU fusion; they are not separately measured ensemble wall times. First-pass warmup and caching affect comparisons. The ordinary all-six ensemble scored 85.8512% accuracy / 83.4849% macro F1 at 25.77 seconds; the eight-view SRF ensemble scored 86.1894% / 83.9455% at 35.39 seconds.

These comparisons are exploratory, selected after repeatedly inspecting validation; no statistical significance, independent generalization or survey robustness is established. The experiment evaluates clean inputs, not corruption robustness. The data are a single fixed validation split, and no new test evaluation was performed. Figures and audit can be regenerated from saved records with `python scripts/report_experiment10.py`; checkpoint files are needed for the hash checks.

Figures: [classification](figures/classification_comparison.png), [view changes](figures/view_macro_f1_changes.png), [per-class F1](figures/per_class_f1.png), and [performance versus cost](figures/performance_vs_cost.png); SVG versions are alongside them.
