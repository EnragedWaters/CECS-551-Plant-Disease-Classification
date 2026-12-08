# Augmentation follow-up — fixed plan

Recorded December 8, 2026, before new training or test evaluation. This is a
separate exploratory follow-up to the submitted paper, not a replacement.

## Question

Does adding the existing `basic-v1` training augmentation improve performance
on PlantVillage and PlantDoc under the same training budget? Compare both the
frozen and fine-tuned MobileNetV3-Small models with their original counterparts.
Report all three seeds, including unfavorable results.

## What stays the same

- Original 22 categories and image lists: 18,023 training and 4,529 validation
  PlantVillage images; 5,487 PlantVillage and 183 PlantDoc test images.
- Original ImageNet initialization, 576-to-22 classifier, seeds 551/552/553,
  batch size 32, two data-loader workers, float32, deterministic algorithms.
- AdamW, classifier learning rate 0.001, feature learning rate 0.0001,
  weight decay 0.0001, one classifier-only warmup epoch, maximum ten epochs.
- Lowest PlantVillage validation loss after warmup selects the checkpoint;
  three eligible epochs without improvement trigger early stopping.
- Frozen feature weights stay fixed. Fine-tuning updates them after warmup.
  Batch-normalization running statistics stay fixed in both modes.
- Evaluation preserves aspect ratio, pads to 224 × 224 and applies ImageNet
  normalization. No random augmentation in validation or either test set.
- No PlantDoc training, additional categories, new splits, or model selection
  based on PlantDoc results.

The maximum training budget and stopping rule are matched, not necessarily the
number of completed epochs. Augmentation can change when validation stops improving.

## One augmentation recipe, chosen in advance

Reuse `basic-v1` unchanged; do not search over recipes after seeing test scores.
Each training presentation randomly applies:

1. A crop retaining 70–100% of image area, resized to 224 × 224; aspect ratio
   0.75–1.33, bilinear interpolation with antialiasing.
2. Horizontal flip with 50% probability.
3. Rotation between −20° and +20°, fixed canvas, nearest-neighbor interpolation,
   with the existing mean-color background fill.
4. Brightness, contrast and saturation factors 0.75–1.25; hue shift ±0.05,
   with color operations in random order.

These are bounded changes to framing, orientation and appearance. They are not
weather simulation. Cropping or color changes can still remove or distort disease
clues; inspect deterministic training examples before proceeding and report this
limitation. Raw images remain unchanged. The exact executable recipe is saved in
`run.json` and each checkpoint. This tests the combined recipe, not each operation.

## Baseline qualification and feasibility

Check original/current code behavior, software, initialization, image-list hashes,
checkpoint hashes and preprocessing before treating saved results as a baseline.
Use the original code for original checkpoints; never weaken fingerprint checks.
A short original/current no-augmentation trial can check behavioral equivalence
without retraining the entire baseline. If a meaningful difference is found,
document it before choosing a matched baseline rerun.

Run the existing two-epoch augmented trial (704 train / 176 validation), inspect
actual transformed training images, and check repeatability and deterministic
validation inputs. Trial scores are implementation evidence, not final results.

## Resource limits on this laptop

Observed: RTX 4060 Laptop GPU, 8 GiB GPU memory; WSL 7.8 GiB RAM with about
4.2 GiB available; 54 GiB free on the repository drive. Run one training or
inference job at a time, using four PyTorch CPU threads and two loader workers.
Supervise aggregate proportional memory (PSS, 2.5 GiB limit), summed RSS
(6 GiB ceiling, which double-counts shared pages), host available RAM (stop below
600 MiB), and per-command wall time (45 minutes). Keep logs and process/exit
records outside the training child under ignored `outputs/`. Check GPU use in
the trial before admitting full runs. Do not run parallel GPU experiments.

## Run order and evidence

1. Qualification and trial; record software/data/code fingerprints.
2. All three augmented training pairs and checkpoint reload verification.
3. Save all six validation-selected checkpoints in a selection record.
4. Evaluate every selected model on both fixed test sets exactly once for this
   comparison. An interrupted execution may be resumed into a fresh output folder
   with the same locked choices; document any such technical retry.
5. Export aggregate and per-seed accuracy and macro F1, paired differences,
   sample standard deviations across seeds, charts and error comparisons.

Original test results have already been seen. This is exploratory reuse of the
same test sets, not a new independent test. Three seeds are not three independent
datasets. Show individual results and do not claim statistical significance.
Do not tune the recipe using these scores. Augmentation cannot settle ambiguous
disease labels or establish the cause of the original domain gap.

## Locations and reproduction

New local root: `outputs/experiments/augmentation-2026-12-08/`.
New public reports: `docs/augmentation-followup/`.
Original results, saved models, demo, paper and submission files remain intact.

From the repository root, with the existing GPU Python environment:

```bash
python -m plant_disease.train --trial --augmentation basic-v1 --output-dir outputs/experiments/augmentation-2026-12-08/trial
for seed in 551 552 553; do
  python -m plant_disease.train --seed "$seed" --augmentation basic-v1 --output-dir "outputs/experiments/augmentation-2026-12-08/runs/source-seed-$seed"
  python -m plant_disease.verify_training --run-dir "outputs/experiments/augmentation-2026-12-08/runs/source-seed-$seed"
done
python -m plant_disease.summarize_repetitions --runs-root outputs/experiments/augmentation-2026-12-08/runs --output-dir outputs/experiments/augmentation-2026-12-08/selection
python -m plant_disease.evaluate --runs-root outputs/experiments/augmentation-2026-12-08/runs --selection outputs/experiments/augmentation-2026-12-08/selection/selected-checkpoints.json --splits-dir outputs/splits --output-dir outputs/experiments/augmentation-2026-12-08/evaluation
python -m plant_disease.summarize_evaluation --evaluation-dir outputs/experiments/augmentation-2026-12-08/evaluation --output-dir outputs/experiments/augmentation-2026-12-08/results
```

Use fresh destinations for a reproduction; the tools refuse overwrites. On this
laptop commands are run under the bounded supervisor described above. Save any
proposed paper update separately. Leave this branch for review; do not merge,
modify the official submission package, submit to Canvas, or contact anyone.

Resource-only correction before full runs: the first qualification trial was
stopped at 3,292 MiB summed RSS while 3,087 MiB host RAM remained available.
Summed RSS double-counts forked loader memory. The supervisor now also measures
PSS to bound actual shared-memory usage. Retain the aborted run and retry in a
fresh directory; no scientific settings or worker count changed.

## Publication update after the experiment

After the fixed experiment completed on December 8, publication and merge were
authorized, along with adding the separate addendum to the submission package.
This changes the delivery workflow only; the recipe, selection and measured
results above are unchanged. The original paper remains intact. No Canvas upload
is included in this work.
