# Augmentation follow-up

Exploratory follow-up on the original, previously examined test images.

Training used the original PlantVillage images, 22 categories, seeds and maximum ten-epoch budget. Only training images received basic-v1 augmentation. PlantDoc stayed out of training and model selection. All checkpoints were selected by PlantVillage validation loss after warmup.

| Dataset | Model | Measure | Original mean ± SD | Augmented mean ± SD | Paired change ± SD |
| --- | --- | --- | ---: | ---: | ---: |
| PlantVillage | Frozen | Accuracy | 97.59 ± 0.10% | 96.24 ± 0.15% | -1.35 ± 0.24 pp |
| PlantVillage | Frozen | Macro F1 | 0.9746 ± 0.0014 | 0.9611 ± 0.0001 | -0.0135 ± 0.0015 |
| PlantDoc | Frozen | Accuracy | 21.68 ± 1.26% | 24.23 ± 1.38% | +2.55 ± 1.76 pp |
| PlantDoc | Frozen | Macro F1 | 0.1848 ± 0.0080 | 0.2103 ± 0.0102 | +0.0255 ± 0.0155 |
| PlantVillage | Fine-tuned | Accuracy | 99.07 ± 0.24% | 98.89 ± 0.13% | -0.18 ± 0.33 pp |
| PlantVillage | Fine-tuned | Macro F1 | 0.9899 ± 0.0028 | 0.9869 ± 0.0016 | -0.0030 ± 0.0020 |
| PlantDoc | Fine-tuned | Accuracy | 25.87 ± 2.21% | 25.50 ± 1.76% | -0.36 ± 3.84 pp |
| PlantDoc | Fine-tuned | Macro F1 | 0.2319 ± 0.0092 | 0.2151 ± 0.0166 | -0.0168 ± 0.0256 |

Positive changes mean higher scores; negative changes mean lower scores. Accuracy changes are percentage points (pp), not percent improvement. Macro F1 gives each category equal weight.

![Original and augmented results](comparison.png)

## Every seed

| Seed | Dataset | Model | Original accuracy | Augmented accuracy | Original F1 | Augmented F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 551 | PlantVillage | Frozen | 97.67% | 96.08% | 0.9753 | 0.9610 |
| 552 | PlantVillage | Frozen | 97.48% | 96.37% | 0.9730 | 0.9612 |
| 553 | PlantVillage | Frozen | 97.63% | 96.26% | 0.9756 | 0.9611 |
| 551 | PlantDoc | Frozen | 22.40% | 25.68% | 0.1846 | 0.2209 |
| 552 | PlantDoc | Frozen | 22.40% | 22.95% | 0.1929 | 0.2006 |
| 553 | PlantDoc | Frozen | 20.22% | 24.04% | 0.1769 | 0.2094 |
| 551 | PlantVillage | Fine-tuned | 99.25% | 98.74% | 0.9916 | 0.9866 |
| 552 | PlantVillage | Fine-tuned | 99.16% | 99.00% | 0.9915 | 0.9886 |
| 553 | PlantVillage | Fine-tuned | 98.80% | 98.94% | 0.9866 | 0.9856 |
| 551 | PlantDoc | Fine-tuned | 23.50% | 26.78% | 0.2240 | 0.2255 |
| 552 | PlantDoc | Fine-tuned | 27.87% | 23.50% | 0.2419 | 0.1959 |
| 553 | PlantDoc | Fine-tuned | 26.23% | 26.23% | 0.2297 | 0.2238 |

## Changes in common PlantVillage mistakes

These are the 3 most frequent original wrong-category patterns per model. Counts are means across three seeds on the same photos, not additional independent images. The CSV includes every observed error pair.

| Model | Actual category | Predicted category | Original errors | Augmented errors | Change |
| --- | --- | --- | ---: | ---: | ---: |
| Frozen | Tomato — Early blight | Tomato — Late blight | 14.67 | 11.00 | -3.67 |
| Frozen | Tomato — Septoria leaf spot | Tomato — Late blight | 10.67 | 8.33 | -2.33 |
| Frozen | Tomato — Early blight | Tomato — Septoria leaf spot | 8.67 | 11.00 | +2.33 |
| Fine-tuned | Potato — Late blight | Tomato — Late blight | 4.33 | 5.67 | +1.33 |
| Fine-tuned | Tomato — Early blight | Tomato — Late blight | 4.00 | 2.67 | -1.33 |
| Fine-tuned | Tomato — Early blight | Tomato — Septoria leaf spot | 3.67 | 3.33 | -0.33 |

## Changes in common PlantDoc mistakes

These are the 5 most frequent original wrong-category patterns per model. Counts are means across three seeds on the same photos, not additional independent images. The CSV includes every observed error pair.

| Model | Actual category | Predicted category | Original errors | Augmented errors | Change |
| --- | --- | --- | ---: | ---: | ---: |
| Frozen | Grape — healthy | Tomato — Late blight | 5.67 | 2.00 | -3.67 |
| Frozen | Peach — healthy | Blueberry — healthy | 5.33 | 4.67 | -0.67 |
| Frozen | Raspberry — healthy | Tomato — Late blight | 5.00 | 3.67 | -1.33 |
| Frozen | Pepper, bell — healthy | Tomato — Late blight | 4.67 | 4.33 | -0.33 |
| Frozen | Apple — Apple scab | Tomato — Late blight | 4.33 | 3.00 | -1.33 |
| Fine-tuned | Blueberry — healthy | Tomato — Late blight | 4.33 | 1.00 | -3.33 |
| Fine-tuned | Pepper, bell — healthy | Tomato — Late blight | 4.00 | 5.00 | +1.00 |
| Fine-tuned | Potato — Late blight | Tomato — Late blight | 4.00 | 3.67 | -0.33 |
| Fine-tuned | Tomato — Early blight | Grape — Black rot | 3.67 | 1.00 | -2.67 |
| Fine-tuned | Tomato — healthy | Tomato — Late blight | 3.67 | 2.67 | -1.00 |

## What this does and does not show

- Three seeds share the same images; they are not independent test datasets.
- Sample standard deviations describe seed variation, not confidence intervals or significance.
- One combined recipe cannot identify which transform helped or harmed.
- This comparison does not isolate weather, photography skill, or label ambiguity.
- Original driver details were not recorded; matching recorded settings is not proof of bitwise training reproduction.

The original paper and results remain unchanged. This follow-up evaluates one fixed recipe; it does not prove augmentation always helps, resolve uncertain category labels, or establish a reliable field diagnostic.

[All measurements and input fingerprints](comparison.json) · [Per-seed table](comparison.csv) · [Full error-pattern table](error-patterns.csv)
