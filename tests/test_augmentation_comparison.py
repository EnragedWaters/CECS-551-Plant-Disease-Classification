"""Invented counts test comparison arithmetic and rejection of unfair comparisons.

No research images, checkpoints, training or inference are used here.
"""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from scripts.compare_augmentation import (BUDGET, MODES, RECIPE, SEEDS, SPLITS,
                                           compare, write_report)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture(root, augmented):
    classes = [{"id": i, "plantvillage": f"Plant_{i}", "plantdoc": f"Leaf_{i}"} for i in range(22)]
    recipe = copy.deepcopy(RECIPE) if augmented else "none"
    selection = {"seeds": list(SEEDS), "categories_sha256": "category-hash",
                 "split_manifest_sha256": {s: s + "-hash" for s in ("train.csv", "validation.csv", "source_test.csv", "target_test.csv")},
                 "checkpoints": [{"seed": s, "mode": m, "epoch": 3, "sha256": f"{s}-{m}-{augmented}"}
                                 for s in SEEDS for m in MODES]}
    split_summary = {"counts": {"train": 440, "validation": 220, "source_test": 220, "target_test": 220},
                     "categories_sha256": selection["categories_sha256"],
                     "manifest_sha256": selection["split_manifest_sha256"]}
    preprocessing = {"size": 224, "resize": "bilinear, preserve aspect ratio, pad", "augmentation": recipe}
    metadata = {"selection": selection, "categories": classes, "split_summary": split_summary,
                "software": {"python": "fixture", "torch": "fixture", "torchvision": "fixture"},
                "evaluation": {"device": "fixture GPU", "batch_size": 32, "workers": 2,
                               "precision": "float32", "deterministic_algorithms": True},
                "training_settings": copy.deepcopy(BUDGET), "preprocessing": preprocessing}
    if augmented:
        metadata["test_augmentation"] = "none"
        metadata["training_settings"]["augmentation"] = "basic-v1"
    records = []
    for index, seed in enumerate(SEEDS):
        # Same labels; varied model mistakes give known paired changes +.1,+.1,-.1.
        correct = ([8, 7, 9] if not augmented else [9, 8, 8])[index]
        for mode in MODES:
            for split in SPLITS:
                matrix = [[0] * 22 for _ in range(22)]
                for i in range(22):
                    matrix[i][i] = correct
                    matrix[i][(i + 1) % 22] = 10 - correct
                records.append({"seed": seed, "mode": mode, "split": split, "epoch": 3,
                                "checkpoint_sha256": f"{seed}-{mode}-{augmented}", "images": 220,
                                "accuracy": correct / 10, "macro_f1": correct / 10,
                                "confusion_matrix": matrix})
        folder = root / f"source-seed-{seed}"
        run = {"arguments": {**BUDGET, "seed": seed, "trial": False, "mode": "both"},
               "scope": "source_training_and_validation", "test_manifests_opened": False,
               "preprocessing": preprocessing, "categories": classes, "split_summary": split_summary,
               "software": metadata["software"], "device": "fixture GPU", "precision": "float32",
               "deterministic_algorithms": True, "checkpoint_rule": "minimum validation cross-entropy after warmup",
               "weights_sha256": "weights-hash", "selected_manifest_sha256": {"train": "train-hash", "validation": "val-hash"},
               "counts": {"train": 440, "validation": 220}}
        if augmented:
            run["arguments"]["augmentation"] = "basic-v1"
        comparison = {mode: {"trial": False, "best_epoch": 3, "epochs_completed": 6,
                             "batch_norm_statistics_unchanged": True, "initial_feature_sha256": "same-features",
                             "initial_classifier_sha256": f"same-head-{seed}", "total_parameters": 939702}
                      for mode in MODES}
        save(folder / "run.json", run)
        save(folder / "comparison.json", comparison)
    return {"metadata": metadata, "results": records, "saved_predictions_verified": True}


class AugmentationComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.baseline_runs, self.augmented_runs = self.root / "original", self.root / "augmented"
        self.baseline = fixture(self.baseline_runs, False)
        self.augmented = fixture(self.augmented_runs, True)

    def compare(self):
        return compare(self.baseline, self.augmented, self.baseline_runs, self.augmented_runs)

    def test_paired_deltas_keep_every_seed_including_regression(self):
        result = self.compare()
        self.assertEqual(len(result["rows"]), 12)
        self.assertEqual(len(result["aggregates"]), 8)
        first = result["aggregates"][0]
        for actual, expected in zip(first["delta"]["values"], [.1, .1, -.1]):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(first["delta"]["mean"], 1 / 30)
        self.assertAlmostEqual(first["delta"]["sample_standard_deviation"], .11547005383792516)
        self.assertEqual(result["error_patterns"][0]["baseline_counts"], [2, 3, 1])
        self.assertEqual(result["error_patterns"][0]["augmented_counts"], [1, 2, 2])

    def test_rejects_missing_duplicate_and_invented_metric_results(self):
        for alteration in ("missing", "duplicate", "metric", "matrix"):
            with self.subTest(alteration=alteration):
                changed = copy.deepcopy(self.augmented)
                if alteration == "missing":
                    changed["results"].pop()
                elif alteration == "duplicate":
                    changed["results"].append(changed["results"][0])
                elif alteration == "metric":
                    changed["results"][0]["accuracy"] = .99
                else:
                    changed["results"][0]["confusion_matrix"][0][0] = -1
                with self.assertRaises(ValueError):
                    compare(self.baseline, changed, self.baseline_runs, self.augmented_runs)

    def test_rejects_changed_experiment_settings(self):
        for key in ("budget", "test_augmentation", "recipe", "software", "split", "category", "plantdoc"):
            with self.subTest(key=key):
                changed = copy.deepcopy(self.augmented)
                meta = changed["metadata"]
                if key == "budget":
                    meta["training_settings"]["epochs"] = 20
                elif key == "test_augmentation":
                    meta["test_augmentation"] = "basic-v1"
                elif key == "recipe":
                    meta["preprocessing"]["augmentation"]["horizontal_flip"]["p"] = 1
                elif key == "software":
                    meta["software"]["torch"] = "different"
                elif key == "split":
                    meta["split_summary"]["manifest_sha256"]["train.csv"] = "changed"
                elif key == "category":
                    meta["categories"][0]["plantvillage"] = "different category"
                else:
                    meta["training_data"] = {"include_plantdoc_train": True}
                with self.assertRaises(ValueError):
                    compare(self.baseline, changed, self.baseline_runs, self.augmented_runs)

    def test_rejects_different_initial_weights_even_when_scores_match(self):
        path = self.augmented_runs / "source-seed-552/comparison.json"
        value = json.loads(path.read_text())
        value["frozen"]["initial_feature_sha256"] = "wrong-initialization"
        save(path, value)
        with self.assertRaisesRegex(ValueError, "initialization"):
            self.compare()

    def test_rejects_run_budget_hidden_by_evaluation_metadata(self):
        path = self.augmented_runs / "source-seed-553/run.json"
        value = json.loads(path.read_text())
        value["arguments"]["head_lr"] = .01
        save(path, value)
        with self.assertRaisesRegex(ValueError, "Run budget"):
            self.compare()

    def test_exports_new_portable_report_without_overwriting(self):
        result = self.compare()
        destination = self.root / "report"
        write_report(result, destination)
        self.assertEqual({p.name for p in destination.iterdir()},
                         {"comparison.json", "comparison.csv", "comparison.png", "error-patterns.csv", "report.md"})
        content = (destination / "report.md").read_text(encoding="utf-8")
        self.assertIn("previously examined", content)
        self.assertIn("Changes in common PlantVillage mistakes", content)
        self.assertIn("Changes in common PlantDoc mistakes", content)
        self.assertIn("not confidence intervals or significance", content)
        self.assertNotIn(str(self.root), (destination / "comparison.json").read_text())
        self.assertGreater((destination / "comparison.png").stat().st_size, 1000)
        with self.assertRaisesRegex(ValueError, "already exists"):
            write_report(result, destination)

    def test_rejects_original_and_submission_destinations(self):
        result = self.compare()
        repository = Path(__file__).resolve().parents[1]
        for relative in ("docs/evaluation/never-create", "docs/phase4-report/never-create",
                         "docs/training-runs/never-create", "Phase-4-Submission/never-create"):
            with self.subTest(relative=relative), self.assertRaisesRegex(ValueError, "separate follow-up"):
                write_report(result, repository / relative)


if __name__ == "__main__":
    unittest.main()
