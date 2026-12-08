# Augmentation follow-up

**Completed December 8, 2026. The result was mixed: this recipe did not solve
the gap between datasets.**

| Model | PlantVillage accuracy: original → augmented | PlantDoc accuracy: original → augmented |
| --- | ---: | ---: |
| Frozen | 97.59% → 96.24% | 21.68% → 24.23% |
| Fine-tuned | 99.07% → 98.89% | 25.87% → 25.50% |

These are means across all three seeds. Frozen-model PlantDoc accuracy improved
modestly in every seed, but source accuracy declined. Fine-tuned PlantDoc results
were mixed, with a slightly lower mean accuracy and macro F1. The large transfer
gap remained. No new settings were tried after seeing these test scores.

This follow-up asks whether the existing `basic-v1` augmentation recipe helps
the frozen and fine-tuned models under the original training budget. It uses the
same 22 categories, images, seeds and validation-based checkpoint selection.
PlantDoc is used only for testing. The original paper, presentation and demo remain unchanged. The submission
package now includes a separate copy of the addendum PDF.

- [Fixed plan](PLAN.md): the question, exact recipe, limits and run order.
- [Qualification checks](QUALIFICATION.md): why the saved baseline is comparable.
- [Machine-readable qualification](qualification.json): the recorded checks.
- [Complete comparison](results/report.md): both metrics, every seed, charts and mistakes.
- [Paper addendum](ADDENDUM.md) and [PDF copy](Augmentation-Followup-Addendum.pdf): separate from the submitted paper.
- [Pre-test selection](SELECTION.md) and [evaluation evidence](augmented-evaluation.json): the saved records.
- [Verification](VERIFICATION.md): checks, preservation evidence and commits.

## Reproduce the experiment

Use the existing [GPU setup](../setup.md) and original prepared datasets,
ImageNet weights and split manifests. The original baseline used code `9619975`;
[its reproduction guide](../reproduction.md) explains how to load or reproduce
those saved models. Do not bypass their code-fingerprint checks.

The commands in [the fixed plan](PLAN.md#locations-and-reproduction) create a
short augmented trial, three full training pairs, reload-verification records,
a validation-only selection record, test predictions and an evaluation summary.
They never overwrite an existing run. To repeat the experiment, replace the dated
output folder with a new, empty destination everywhere in the commands. Keep the
three inner run names `source-seed-551`, `source-seed-552`, `source-seed-553`.

Run one GPU job at a time. On the prepared laptop, training, checkpoint-verification and test-inference commands were supervised
with the memory and wall-time limits in the plan. These limits do not change the
scientific settings. Check the trial's resource use before starting full runs on
another machine; matching seeds do not guarantee identical results across
different software and hardware.

After the test exporter has verified the new prediction files, generate the
comparison from the repository root:

```bash
python scripts/compare_augmentation.py \
  --baseline docs/evaluation/final-results.json \
  --augmented outputs/experiments/augmentation-2026-12-08/results/final-results.json \
  --baseline-runs outputs/runs \
  --augmented-runs outputs/experiments/augmentation-2026-12-08/runs \
  --output-dir outputs/experiments/augmentation-2026-12-08/comparison-reproduction
```

This needs the original and follow-up local `run.json` and `comparison.json`
records in those run folders. It checks matching settings and initialization,
recalculates accuracy and macro F1 from the saved confusion counts, and exports
all three seeds, paired changes, charts and error patterns. It does not run
training or inference. The output folder must not already exist.

A fresh clone contains the published evidence, not the local datasets, model
weights or full run folders. Use the existing setup/reproduction instructions
or obtain the matching saved artifacts before rerunning the local pipeline.
Freshly trained replacements belong in their own results folder and should not
be silently substituted for the recorded original baseline.

## How to interpret the comparison

Accuracy is the fraction of photographs classified correctly. Macro F1 gives
each category equal weight. A percentage-point change subtracts the original
accuracy from the augmented accuracy, using unrounded scores. The spread across three seeds describes
training variation, not independent datasets or statistical significance.

The original test sets have already been examined. This is an exploratory test
of one recipe with a fixed budget, not proof that augmentation always helps or
that the classifier is ready for real-world diagnosis. No recipe changes are
made in response to the new test scores. Ambiguous labels, weather and
photography skill remain separate questions.

## Whether to resubmit

This is a useful supplementary finding because it directly tests the augmentation
suggestion and reports the tradeoffs. It does not justify replacing the original
models or claiming the dataset problem is solved. Keep the submitted paper intact;
if you choose to resubmit, add this separate supplement rather than rewrite the
original experiment as though it used augmentation. The demo still uses the original models. The submission folder includes the
original paper plus the separate addendum.
