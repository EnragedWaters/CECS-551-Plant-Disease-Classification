# Supplementary Experiment: Training with Data Augmentation

This supplementary experiment follows *Plant Disease Classification Across Image
Datasets*. The original paper reports the no-augmentation baseline; the results
below are a separate follow-up completed on December 8, 2026.

## Purpose

The original experiment learned from unchanged PlantVillage photographs. Its
strong performance on PlantVillage did not carry over to PlantDoc. We therefore
tested a straightforward follow-up: does showing randomly altered versions of
the training photographs help the models recognize images from the other dataset?

Data augmentation changes an image as it is shown during training. It gives the
model different views of an existing photograph; it does not collect new plants,
verify a disease label, or create an independent dataset.

## Method

We reused the original 22 categories and the same image lists: 18,023 PlantVillage
training images, 4,529 validation images, 5,487 PlantVillage test images and 183
PlantDoc test images. Both MobileNetV3-Small versions started from the same
ImageNet weights and matched their original classifier initialization for each
seed. The frozen version learned only the final category layer. The fine-tuned
version also learned the earlier feature weights after one warmup epoch.

The training-only recipe combined a random crop retaining 70–100% of image area,
horizontal flips, rotations up to 20 degrees, and bounded brightness, contrast,
saturation and hue changes. The complete settings were recorded before the new
runs. This tests one combined recipe, rather than which individual operation
helps most. Crops can remove leaf edges and color changes can alter symptom cues;
a small visual check cannot guarantee that every transformed image preserves all
diagnostic information.

The same three seeds (551, 552 and 553), batch size, learning rates, optimizer,
maximum ten-epoch budget and early-stopping rule were retained. PlantVillage
validation loss selected every checkpoint after warmup. PlantDoc did not enter
training or model selection. Validation and test photographs received the
original deterministic resizing, padding and normalization, without random
augmentation. The maximum budget was matched, although early stopping can produce
different numbers of completed epochs.

The original saved results were used as the baseline. Their checkpoint and data
fingerprints matched, and the recorded Python/PyTorch/torchvision versions and
GPU model were unchanged. A short no-augmentation trial exactly reproduced the
original trial's recorded metrics. Original and current preprocessing also
produced identical tensors for 50 validation photographs. These checks support
the comparison without implying that all hardware details, such as the original
GPU driver, were recorded.

## Results

All six augmented models completed training and passed checkpoint reload
verification. Results show three-seed means ± sample standard deviations.
Changes use unrounded scores; accuracy changes are percentage points (pp).
Macro F1 weights categories equally.

**Accuracy**

| Dataset / model | Original mean ± SD | Augmented mean ± SD | Paired change ± SD |
| --- | ---: | ---: | ---: |
| PlantVillage / frozen | 97.59 ± 0.10% | 96.24 ± 0.15% | -1.35 ± 0.24 pp |
| PlantDoc / frozen | 21.68 ± 1.26% | 24.23 ± 1.38% | +2.55 ± 1.76 pp |
| PlantVillage / fine-tuned | 99.07 ± 0.24% | 98.89 ± 0.13% | -0.18 ± 0.33 pp |
| PlantDoc / fine-tuned | 25.87 ± 2.21% | 25.50 ± 1.76% | -0.36 ± 3.84 pp |

**Macro F1**

| Dataset / model | Original mean ± SD | Augmented mean ± SD | Paired change ± SD |
| --- | ---: | ---: | ---: |
| PlantVillage / frozen | 0.9746 ± 0.0014 | 0.9611 ± 0.0001 | -0.0135 ± 0.0015 |
| PlantDoc / frozen | 0.1848 ± 0.0080 | 0.2103 ± 0.0102 | +0.0255 ± 0.0155 |
| PlantVillage / fine-tuned | 0.9899 ± 0.0028 | 0.9869 ± 0.0016 | -0.0030 ± 0.0020 |
| PlantDoc / fine-tuned | 0.2319 ± 0.0092 | 0.2151 ± 0.0166 | -0.0168 ± 0.0256 |

The frozen model gained 2.55 percentage points on PlantDoc, with 6, 1 and 7
additional correct photographs in the three seeds. Its PlantVillage accuracy
fell by 1.35 points. Fine-tuning showed no consistent PlantDoc benefit: the
three net changes were +6, −8 and 0 correct photographs, and mean accuracy
fell by 0.36 points. Mean macro F1 also declined for fine-tuning.

![Original and augmented performance across both datasets](results/comparison.png)

**Mistakes changed rather than disappearing.** On PlantVillage, frozen-model
healthy-soybean recognition fell from 970/968/966 correct to 930/938/933 out of
973 photographs. Fine-tuned tomato early-blight recognition improved from
202/198/192 to 207/211/199 out of 215, despite the small overall source decline.
On PlantDoc, fine-tuned healthy-blueberry recognition improved, while grape
black-rot recognition worsened in all three seeds. These examples describe
the observed predictions; they do not identify a cause.

The tendency to overpredict tomato late blight remained. Only 10 PlantDoc
images carry that label. Frozen-model predictions of that category decreased
from 61/70/75 to 58/61/60; fine-tuned predictions changed from 59/54/42 to
66/48/40. There was no uniform resolution of the error pattern.

## Interpretation and limitations

The test images had already been examined in the original study. This follow-up
therefore provides exploratory evidence on the same test sets, not a fresh
independent confirmation. The three seeds measure variation from training on one
fixed split; they are not three independent samples of real-world plant photos.
The reported standard deviation describes variation across these three runs,
not a confidence interval or a test of statistical significance.

This experiment cannot resolve uncertain category labels or identify weather,
photography skill, background, or any single augmentation operation as the cause
of a performance change. The modest frozen-model gain on these 183 PlantDoc images is evidence for this
particular recipe and budget, but does not establish reliable diagnosis in
uncontrolled conditions. The lack of a consistent fine-tuned benefit does not
show that all forms of augmentation are ineffective.

## Conclusion

Under the matched training budget, this augmentation recipe produced a modest
frozen-model transfer gain with lower source accuracy. It did not consistently
improve the fine-tuned model, and the large gap between datasets remained.
Augmentation should therefore be investigated and measured, rather than assumed
to solve this problem. A future study could compare gentler transformations or a
different training budget using a separately defined validation protocol and
new independent evaluation images. No such additional tuning was performed here.

## Evidence

The [fixed plan](PLAN.md) records the recipe and comparison before evaluation.
The [qualification checks](QUALIFICATION.md) explain baseline compatibility and
the feasibility trial. The [complete comparison](results/report.md) includes every seed, paired changes,
figures and error tables. The [selection record](selected-checkpoints.json) was
committed before test evaluation, and [evaluation evidence](augmented-evaluation.json)
records all twelve new model/dataset results. The original paper, models and demo remain unchanged; the submission package
includes this as a separate addendum.
