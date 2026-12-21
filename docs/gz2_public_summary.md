# GalaxyLens and Galaxy Zoo 2: exploratory cross-survey agreement

GalaxyLens was compared with Galaxy Zoo 2 (GZ2) volunteer classifications on two balanced samples: a 40-object pilot and a 200-object reserve. These results describe **exploratory two-class cross-survey agreement**, not Galaxy10 ten-class accuracy or fully independent validation. The reserve was selected before pilot inference, but its evaluation protocol was written after the pilot result was known.

## Method and mapping

The evaluation used three quality-augmented EfficientNet-B0 models, trained with seeds 42, 43 and 44. Images were resized to 224 × 224 and normalized using the models' existing preprocessing. For each model, softmax probabilities were averaged across four quarter-turn rotations; the three model probabilities were then averaged equally.

The predicted Galaxy10 classes were mapped to GZ2 Task 1 categories: smooth classes 2–4 to **smooth**, disk and spiral classes 5–9 to **featured/disk**, and disturbed or merging classes 0–1 to **other**. This is an approximate crosswalk. Other predictions remain in the denominator and count as false negatives for the relevant truth class.

## Results

The tables show GZ2 truth by mapped GalaxyLens prediction.

**Pilot: 40 objects, 20 per truth class**

| GZ2 truth | Smooth | Featured/disk | Other |
|---|---:|---:|---:|
| Smooth | 17 | 2 | 1 |
| Featured/disk | 1 | 17 | 2 |

**Reserve: 200 objects, 100 per truth class**

| GZ2 truth | Smooth | Featured/disk | Other |
|---|---:|---:|---:|
| Smooth | 87 | 13 | 0 |
| Featured/disk | 15 | 80 | 5 |

| Sample | Accuracy | Two-class macro F1 | Mapped coverage |
|---|---:|---:|---:|
| Pilot | 85.00% | 88.33% | 92.50% |
| Reserve | 83.50% | 84.52% | 97.50% |

Accuracy divides correct predictions by all objects, including those predicted as other. Macro F1 averages the smooth and featured F1 scores; mapped coverage is the fraction predicted as either smooth or featured. All 240 objects received predictions. The sample balance was chosen deliberately, so these metrics do not estimate performance at the natural class prevalence.

## Selection and limitations

The draft selection required at least 20 Task 1 votes, a raw star/artifact fraction at most 0.2, and exactly one debiased smooth or featured fraction at least 0.8. Rows with both debiased fractions at least 0.8 were excluded; the reason for those conflicting values remains unresolved.

To reduce overlap with Galaxy10, candidate centres were screened against approximate circles enclosing the Galaxy10 cutouts, with a five-arcsecond margin. This was not an exact image-footprint intersection. Blends, extended sources, neighbouring objects, duplicate representations and shared imaging may still escape the screen. Image availability and file integrity were checked, but image-to-object identity was spot-checked only for a small sample and has not been established for every image.

Galaxy10 and GZ2 share Galaxy Zoo annotation lineage, and the SDSS display images differ from the DECaLS training images. The partial label mapping, balanced sampling, unresolved debiasing issue and limited identity checks prevent a claim of independent ground truth or broad external-survey generalization. The reserve result is exploratory and does not establish statistical significance.

## Sources

- [Galaxy Zoo 2 original-sample image release and filename mapping](https://doi.org/10.5281/zenodo.3565489).
- [Galaxy Zoo data page and Hart debiased catalogue](https://data.galaxyzoo.org/).
- [Willett et al. (2013), Galaxy Zoo 2 data release](https://doi.org/10.1093/mnras/stt1458).
- [Hart et al. (2016), GZ2 redshift-bias correction](https://doi.org/10.1093/mnras/stw1588).
