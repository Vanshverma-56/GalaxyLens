# Baseline reproducibility record

The historical experiments and the December 2026 local reproduction are distinct. The test set was examined in historical experiments and is not an untouched final holdout. No test results were used for Experiment 8 development.

## Data and protocol

- Galaxy10 DECaLS SHA-256: `19AEFC477C41BB7F77FF07599A6B82A038DC042F889A111B0D4D98BB755C1571`.
- Frozen split: 14,188 training, 1,774 validation, 1,774 test; disjoint, unique, covering indices 0?17735. Split SHA-256: `050566a52760d19d8656d5f78244a7d6b8293ac00ab2412e78089050a982e5e5`.
- Cache was compared against every HDF5 image and label in source order.
- ResNet-18, 224?224 RGB, ImageNet mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225), batch 32; corruption seed 2026 plus dataset index.

## Historical versus reproduced metrics

Metric values are proportions; differences are absolute percentage points.

| Split | Metric | Historical | Reproduced | Difference (pp) |
|---|---|---:|---:|---:|
| validation | accuracy | 0.819616685456595 | 0.819052987598647 | 0.0563697858 |
| validation | macro_precision | 0.809227716160783 | 0.808711817651823 | 0.0515898509 |
| validation | macro_recall | 0.802006051660509 | 0.801625823523627 | 0.0380228137 |
| validation | macro_f1 | 0.803792495376856 | 0.803344866436276 | 0.0447628941 |
| validation | weighted_f1 | 0.82039735759029 | 0.819823837886859 | 0.0573519703 |
| test | accuracy | 0.817361894024803 | 0.817361894024803 | 0 |
| test | macro_precision | 0.808584178334325 | 0.808584178334325 | 0 |
| test | macro_recall | 0.812834148745617 | 0.812834148745617 | 0 |
| test | macro_f1 | 0.808083488658005 | 0.808083488658005 | 0 |
| test | weighted_f1 | 0.817839145441712 | 0.817839145441712 | 0 |

All 1,774 test predictions and the test confusion matrix matched the historical exports. One validation image (index 13545) changed from the correct unbarred loose spiral to unbarred tight spiral; its new top-two probability margin was 0.0019102394580841064. The cause is unconfirmed.

## Robustness

The corrected historical report is `reports/experiments/baseline_corrected/robustness_metrics.json`. Values are proportions; differences are absolute percentage points.

| Condition | Historical accuracy | Reproduced accuracy | Accuracy difference (pp) | Historical macro F1 | Reproduced macro F1 | F1 difference (pp) |
|---|---:|---:|---:|---:|---:|---:|
| clean 0 | 0.817361894024803 | 0.817361894024803 | 0 | 0.808083488658005 | 0.808083488658005 | 0 |
| blur 1 | 0.806651634723788 | 0.806651634723788 | 0 | 0.791293579606815 | 0.791293579606815 | 0 |
| blur 2 | 0.786922209695603 | 0.786922209695603 | 0 | 0.772665316823178 | 0.772665316823178 | 0 |
| blur 3 | 0.763246899661781 | 0.763810597519729 | 0.0563697858 | 0.761885357364332 | 0.762504002951958 | 0.0618645588 |
| resolution 1 | 0.788613303269448 | 0.788613303269448 | 0 | 0.776034929314007 | 0.77609737538384 | 0.00624460698 |
| resolution 2 | 0.749718151071026 | 0.749154453213078 | 0.0563697858 | 0.75008891861469 | 0.749401573599618 | 0.0687345015 |
| resolution 3 | 0.39684329199549 | 0.39684329199549 | 0 | 0.352434870898702 | 0.352434870898702 | 0 |
| noise 1 | 0.816798196166855 | 0.816798196166855 | 0 | 0.807508227911653 | 0.807508227911653 | 0 |
| noise 2 | 0.813416009019166 | 0.813979706877114 | 0.0563697858 | 0.802944596653165 | 0.803454985112591 | 0.0510388459 |
| noise 3 | 0.799323562570462 | 0.798759864712514 | 0.0563697858 | 0.794010214651591 | 0.793532170239324 | 0.0478044412 |
| brightness 1 | 0.781285231116122 | 0.781285231116122 | 0 | 0.776155768460594 | 0.776155768460594 | 0 |
| brightness 2 | 0.709695603156708 | 0.709695603156708 | 0 | 0.703859000559735 | 0.703664865469243 | 0.019413509 |
| brightness 3 | 0.562006764374295 | 0.562006764374295 | 0 | 0.565671636839869 | 0.56561213991984 | 0.005949692 |

Brightness severity 3 used the corrected 0.4 factor. Synthetic corruptions do not establish cross-survey generalization.

## Selective evaluation

Validation confidence selected thresholds, which were applied to test predictions. ECE and Brier scores are diagnostics, not proof of calibration.

| Target validation coverage | Threshold | Actual test coverage | Retained test accuracy |
|---:|---:|---:|---:|
| 0.95 | 0.514750838279724 | 0.953776775648253 | 0.83806146572104 |
| 0.90 | 0.597684025764465 | 0.893461104847802 | 0.85993690851735 |
| 0.80 | 0.764980792999268 | 0.784667418263811 | 0.891522988505747 |
| 0.70 | 0.874732077121735 | 0.686020293122886 | 0.919474116680361 |
| 0.50 | 0.964669108390808 | 0.49098083427283 | 0.958668197474168 |

Validation/test ECE: 0.0648623101472048 / 0.0606787815068459; multiclass Brier: 0.274869371734655 / 0.28012384890388.

## Environment, performance and limitations

Reproduction: Windows 11, Python 3.11.9, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, NumPy 2.4.6, Pillow 13.0.0, scikit-learn 1.9.1, RTX 5050 Laptop GPU. Historical checkpoint records Python 3.13.16 and PyTorch 2.11.0+cu130. Timing includes loading/preprocessing; batch 32, zero loader workers.

| Evaluation | Seconds | Images/s | Peak allocated bytes | Peak reserved bytes |
|---|---:|---:|---:|---:|
| validation | 8.844563 | 200.575 | 345059328 | 362807296 |
| test | 8.116511 | 218.567 | 343882752 | 362807296 |
| robustness | 130.831017 | 176.273 | 343881216 | 362807296 |
| selective | 14.513407 | 244.464 | 435277824 | 492830720 |

Baseline and pilot checkpoints are present; quality augmentation, disturbed-weighted augmentation, class-balanced, multiscale, attention and residual-multiscale checkpoints are missing. Historical comparison results for those experiments are context, not matched controls. Differences across environments and single-seed variation limit conclusions. The detailed local verification outputs are Git-ignored under `data/cache/verification/baseline_repro_20261219/`.
