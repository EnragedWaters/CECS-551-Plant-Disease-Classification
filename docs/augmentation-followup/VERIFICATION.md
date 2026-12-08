# Follow-up verification — December 8, 2026

The experiment is complete. It remains on `experiment/augmentation-followup`
for review; it has not been merged or published, and the official submission
package has not been changed.

## Scientific checks

- The fixed recipe was committed before new full training. The original baseline
  was qualified with matching software, splits, initial weights and a short
  reproduction trial; see [qualification](QUALIFICATION.md).
- All three seeds trained both model versions. All six selected checkpoints
  reproduced their saved validation measurements on all 4,529 validation images.
- Commit `5d950d8` recorded the six selected checkpoints at 12:27:37 Pacific,
  before test evaluation began at 12:27:43.808 Pacific. No test-based choice of
  seed, epoch, recipe or model replaced that selection.
- One fixed evaluation produced 12 results: six models on 5,487 PlantVillage and
  183 PlantDoc test images. Training remained PlantVillage-only; validation and
  testing had no random augmentation.
- The evaluation exporter verified saved predictions. A separate streaming CSV
  audit independently checked all 24 original/follow-up prediction files against
  the fixed image identities and labels, recomputing accuracy, macro F1 and
  confusion counts. Every result agreed.
- The comparison checks matching categories, split hashes, training budget,
  recorded software/device, deterministic preprocessing and initial model weights.
  It reports all seeds, paired changes and sample standard deviations, including
  regressions. Common mistakes from both datasets are included.

The already-examined test images remain exploratory evidence. No statistical
significance, isolated weather effect, or resolved label ambiguity is claimed.

## Software and document checks

`python scripts/check_project.py` completed successfully: **92 tests passed and
one native-Windows-only test was skipped** (93 discovered). Python/import/JSON/JS,
file hygiene, original submission-copy and presentation consistency checks passed.
The headless live/offline demo checks passed using invented CPU fixtures, including
both datasets, all stages, playback, errors, batch counts and narrow screens.

The separate original saved-model demo preflight passed with:

```bash
python scripts/launch_demo.py --check --no-open-browser
```

This verifies startup prerequisites without opening a browser; it is not a new
full research-model UI evaluation. The comparison chart and all three pages of
the addendum PDF were visually inspected. Tables and the PDF preserve the same
reported values as the Markdown evidence.

Native Windows CI was **not run for this unpublished branch**. The Windows-only
skip is an unavailable platform check, not a pass. No check was weakened or
bypassed. Final documentation-only changes also passed the static checker.

## Preservation and resources

All **126 fingerprinted original files** are unchanged, covering published
results, the paper, presentation, submission copies, demo assets, original saved
runs, split lists and original prediction files. Git also shows no change to the
original model/training/evaluation code, category configuration, slides, demo or
launchers. The walkthrough, datasets, saved models and raw logs stay ignored.

Only one GPU job ran at a time. Every full training, reload-verification and test
job exited successfully within the recorded resource limits. The initial
qualification attempt stopped by the conservative RSS guard is documented in
[qualification](QUALIFICATION.md); it is not counted as a successful trial.
No supervised experiment process groups remain running.

[Machine-readable verification](verification.json) records measured process
results and artifact fingerprints. Detailed raw logs and the independent CSV
audit remain under `outputs/experiments/augmentation-2026-12-08/`.

## Commits

- `1cd651a` — Record the augmentation comparison before running experiments
- `8527dbf` — Verify the original baseline and augmented training trial
- `0e9aed4` — Compare augmented models with the original results fairly
- `5d950d8` — Record all six augmented models before test evaluation
- The final report commit, titled **Report augmentation results and add a separate paper supplement**, contains this verification, the completed reports and navigation updates.

All commit messages use a title only. The branch remains available for review;
no merge, Canvas submission or outside communication was performed.
