"""Compare a fixed augmentation follow-up with the original saved experiment.

This reads measured JSON records, never images or models. It checks that the
comparison keeps the original data, initialization and training budget, then
writes a NEW report folder. It does not revise the paper or submission package.
Run with --help for the four evidence inputs and destination.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


SEEDS = (551, 552, 553)
MODES = ("frozen", "finetune")
SPLITS = ("source_test", "target_test")
METRICS = ("accuracy", "macro_f1")
NAMES = {"frozen": "Frozen", "finetune": "Fine-tuned",
         "source_test": "PlantVillage", "target_test": "PlantDoc"}
BUDGET = {"epochs": 10, "warmup_epochs": 1, "batch_size": 32, "workers": 2,
          "head_lr": .001, "backbone_lr": .0001, "weight_decay": .0001,
          "patience": 3, "device": "cuda"}
RECIPE = {"name": "basic-v1", "applies_to": "training only",
          "order": ["random_resized_crop", "horizontal_flip", "rotation", "color_jitter"],
          "random_resized_crop": {"size": 224, "scale": [.7, 1.0],
                                  "ratio": [.75, 4 / 3], "interpolation": "bilinear", "antialias": True},
          "horizontal_flip": {"p": .5},
          "rotation": {"degrees": [-20, 20], "interpolation": "nearest",
                       "expand": False, "fill": [124, 116, 104]},
          "color_jitter": {"brightness": .25, "contrast": .25, "saturation": .25, "hue": .05}}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def spread(values):
    return {"values": values, "mean": statistics.mean(values),
            "sample_standard_deviation": statistics.stdev(values)}


def validate_results(summary):
    """Recompute metrics from integer confusion counts instead of trusting totals."""
    require(summary.get("saved_predictions_verified") is True, "Prediction verification is missing")
    metadata = summary["metadata"]
    classes = metadata["categories"]
    require(len(classes) == 22 and [c["id"] for c in classes] == list(range(22)),
            "Expected the original 22-category order")
    require(metadata["selection"]["seeds"] == list(SEEDS), "Unexpected training seeds")
    selected = {(c["seed"], c["mode"]): c for c in metadata["selection"]["checkpoints"]}
    require(len(metadata["selection"]["checkpoints"]) == 6 and
            set(selected) == {(s, m) for s in SEEDS for m in MODES}, "Incomplete selected models")
    records = {}
    for record in summary["results"]:
        key = record["seed"], record["mode"], record["split"]
        require(key not in records, "Duplicate seed/model/dataset result")
        records[key] = record
        matrix = record["confusion_matrix"]
        require(len(matrix) == 22 and all(len(row) == 22 for row in matrix), "Wrong confusion dimensions")
        require(all(type(n) is int and n >= 0 for row in matrix for n in row), "Invalid confusion counts")
        support = [sum(row) for row in matrix]
        predicted = [sum(row[i] for row in matrix) for i in range(22)]
        count = sum(support)
        require(count > 0 and count == record["images"] == metadata["split_summary"]["counts"][key[2]],
                "Image count disagrees with fixed split")
        f1 = [2 * matrix[i][i] / (support[i] + predicted[i])
              if support[i] + predicted[i] else 0.0 for i in range(22)]
        expected = {"accuracy": sum(matrix[i][i] for i in range(22)) / count,
                    "macro_f1": statistics.mean(f1)}
        for metric in METRICS:
            require(math.isclose(record[metric], expected[metric], rel_tol=0, abs_tol=1e-10),
                    f"Recorded {metric} disagrees with confusion counts")
        chosen = selected[key[:2]]
        require(record["epoch"] == chosen["epoch"] and record["checkpoint_sha256"] == chosen["sha256"],
                "Result does not identify the selected checkpoint")
    require(set(records) == {(s, m, d) for s in SEEDS for m in MODES for d in SPLITS},
            "Need all three seeds, both models and both datasets exactly once")
    return records


def verify_compatibility(baseline, augmented, baseline_runs, augmented_runs):
    """Inspect run records too: evaluation summaries alone cannot prove matching starts."""
    b, a = baseline["metadata"], augmented["metadata"]
    for key in ("categories", "split_summary", "software", "evaluation"):
        require(b[key] == a[key], f"Experiments differ: {key}")
    require(b["preprocessing"]["augmentation"] == "none", "Baseline must have no augmentation")
    require(a["preprocessing"]["augmentation"] == RECIPE, "Follow-up must use the fixed basic-v1 recipe")
    require(b.get("test_augmentation", "none") == a.get("test_augmentation") == "none",
            "Test augmentation must be explicitly off in the follow-up")
    for meta in (b, a):
        require(not (meta.get("training_data") or {}).get("include_plantdoc_train", False),
                "PlantDoc training would change the research question")
        require({k: meta["training_settings"][k] for k in BUDGET} == BUDGET, "Training budget changed")
        require(meta["selection"]["categories_sha256"] == meta["split_summary"]["categories_sha256"] and
                meta["selection"]["split_manifest_sha256"] == meta["split_summary"]["manifest_sha256"],
                "Selection uses different categories or image lists")
    require({k: v for k, v in b["preprocessing"].items() if k != "augmentation"} ==
            {k: v for k, v in a["preprocessing"].items() if k != "augmentation"},
            "Deterministic preprocessing changed")
    evidence = []
    for seed in SEEDS:
        runs = []
        comparisons = []
        for root, meta, recipe in ((baseline_runs, b, "none"), (augmented_runs, a, RECIPE)):
            folder = Path(root) / f"source-seed-{seed}"
            run = read_json(folder / "run.json")
            comparison = read_json(folder / "comparison.json")
            require(run["arguments"]["seed"] == seed and not run["arguments"]["trial"] and
                    run["arguments"]["mode"] == "both", "Wrong seed or incomplete/trial run")
            require(not run["test_manifests_opened"] and run["scope"] == "source_training_and_validation",
                    "Training accessed tests or changed the source-only policy")
            require(not run["arguments"].get("include_plantdoc_train", False), "Unexpected PlantDoc training")
            require(run["arguments"].get("augmentation", "none") ==
                    ("none" if recipe == "none" else "basic-v1"), "Run augmentation option differs")
            require({k: run["arguments"][k] for k in BUDGET} == BUDGET, "Run budget differs")
            require(run["preprocessing"] == meta["preprocessing"] and
                    run["preprocessing"]["augmentation"] == recipe, "Run preprocessing differs")
            require(run["categories"] == meta["categories"] and run["split_summary"] == meta["split_summary"] and
                    run["software"] == meta["software"] and run["device"] == meta["evaluation"]["device"],
                    "Run does not match evaluation metadata")
            require(run["precision"] == "float32" and run["deterministic_algorithms"] is True,
                    "Precision or determinism changed")
            require(run["checkpoint_rule"] in ("minimum source validation cross-entropy after warmup",
                                               "minimum validation cross-entropy after warmup"),
                    "Checkpoint selection rule changed")
            for mode in MODES:
                chosen = next(c for c in meta["selection"]["checkpoints"] if c["seed"] == seed and c["mode"] == mode)
                result = comparison[mode]
                require(not result["trial"] and result["best_epoch"] == chosen["epoch"] and
                        result["epochs_completed"] <= BUDGET["epochs"] and
                        result["batch_norm_statistics_unchanged"] is True, "Training result conflicts with selection")
            runs.append(run)
            comparisons.append(comparison)
            evidence.append({"seed": seed, "experiment": "baseline" if recipe == "none" else "augmented",
                             "run_json_sha256": digest(folder / "run.json"),
                             "comparison_json_sha256": digest(folder / "comparison.json")})
        for key in ("weights_sha256", "selected_manifest_sha256", "counts"):
            require(runs[0][key] == runs[1][key], f"Training inputs differ: {key}")
        for mode in MODES:
            for key in ("initial_feature_sha256", "initial_classifier_sha256", "total_parameters"):
                require(comparisons[0][mode][key] == comparisons[1][mode][key], f"Model initialization differs: {key}")
    return evidence


def compare(baseline, augmented, baseline_runs, augmented_runs):
    originals, followups = validate_results(baseline), validate_results(augmented)
    evidence = verify_compatibility(baseline, augmented, baseline_runs, augmented_runs)
    rows, aggregates, errors = [], [], []
    for mode in MODES:
        for split in SPLITS:
            for seed in SEEDS:
                old, new = originals[seed, mode, split], followups[seed, mode, split]
                require([sum(r) for r in old["confusion_matrix"]] ==
                        [sum(r) for r in new["confusion_matrix"]], "Category support changed")
                row = {"seed": seed, "mode": mode, "split": split, "images": old["images"]}
                for metric in METRICS:
                    row[f"baseline_{metric}"] = old[metric]
                    row[f"augmented_{metric}"] = new[metric]
                    row[f"delta_{metric}"] = new[metric] - old[metric]
                rows.append(row)
            for metric in METRICS:
                group = [r for r in rows if r["mode"] == mode and r["split"] == split]
                aggregates.append({"mode": mode, "split": split, "metric": metric,
                                   **{kind: spread([r[f"{kind}_{metric}"] for r in group])
                                      for kind in ("baseline", "augmented", "delta")}})
            for i, category in enumerate(baseline["metadata"]["categories"]):
                for j, predicted in enumerate(baseline["metadata"]["categories"]):
                    if i == j:
                        continue
                    old = [originals[s, mode, split]["confusion_matrix"][i][j] for s in SEEDS]
                    new = [followups[s, mode, split]["confusion_matrix"][i][j] for s in SEEDS]
                    if any(old) or any(new):
                        errors.append({"mode": mode, "split": split, "true_category": category["plantvillage"],
                                       "predicted_category": predicted["plantvillage"],
                                       "baseline_counts": old, "augmented_counts": new,
                                       "baseline_mean": statistics.mean(old), "augmented_mean": statistics.mean(new),
                                       "delta_mean": statistics.mean(new) - statistics.mean(old)})
    return {"scope": "Exploratory follow-up on the original, previously examined test images",
            "seeds": list(SEEDS), "recipe": RECIPE, "matched_run_evidence": evidence,
            "category_count": 22, "split_counts": baseline["metadata"]["split_summary"]["counts"],
            "rows": rows, "aggregates": aggregates, "error_patterns": errors,
            "limits": ["Three seeds share the same images; they are not independent test datasets.",
                       "Sample standard deviations describe seed variation, not confidence intervals or significance.",
                       "One combined recipe cannot identify which transform helped or harmed.",
                       "This comparison does not isolate weather, photography skill, or label ambiguity.",
                       "Original driver details were not recorded; matching recorded settings is not proof of bitwise training reproduction."]}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(result, destination):
    """Refuse replacement and protected folders; preserve every original artifact."""
    destination = Path(destination).resolve()
    root = Path(__file__).resolve().parents[1]
    for folder in ("docs/evaluation", "docs/training-runs", "docs/phase4-report", "Phase-4-Submission"):
        require(not destination.is_relative_to(root / folder), "Use a separate follow-up destination")
    require(not destination.exists(), "Output folder already exists; choose a new destination")
    destination.mkdir(parents=True)
    (destination / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(destination / "comparison.csv", result["rows"])
    if result["error_patterns"]:
        write_csv(destination / "error-patterns.csv", result["error_patterns"])
    # Load plotting only when exporting: numerical checks do not need a GUI or Torch.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for column, split in enumerate(SPLITS):
        for row, metric in enumerate(METRICS):
            ax = axes[row, column]
            for index, mode in enumerate(MODES):
                record = next(r for r in result["aggregates"] if (r["mode"], r["split"], r["metric"]) == (mode, split, metric))
                for offset, kind, color in ((-.16, "baseline", "#596b7c"), (.16, "augmented", "#138279")):
                    values = record[kind]
                    ax.bar(index + offset, values["mean"], width=.28, color=color,
                           yerr=values["sample_standard_deviation"], capsize=3,
                           label=("Original" if kind == "baseline" else "Augmented") if index == 0 else None)
                    ax.scatter([index + offset + shift for shift in (-.05, 0, .05)], values["values"],
                               color="black", s=14, zorder=4)
            ax.set(title=f"{NAMES[split]} — {'Accuracy' if metric == 'accuracy' else 'Macro F1'}",
                   ylim=(0, 1.04), xticks=[0, 1], xticklabels=[NAMES[m] for m in MODES])
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
            if metric == "accuracy":
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.legend(fontsize=8)
    fig.suptitle("Same test images and training budget\nDots: three seeds; error bars: sample standard deviation")
    fig.savefig(destination / "comparison.png", dpi=160)
    plt.close(fig)
    lines = ["# Augmentation follow-up", "", result["scope"] + ".", "",
             "Training used the original PlantVillage images, 22 categories, seeds and maximum ten-epoch budget. "
             "Only training images received basic-v1 augmentation. PlantDoc stayed out of training and model selection. "
             "All checkpoints were selected by PlantVillage validation loss after warmup.", "",
             "| Dataset | Model | Measure | Original mean ± SD | Augmented mean ± SD | Paired change ± SD |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for record in result["aggregates"]:
        scale, suffix, precision = (100, " pp", 2) if record["metric"] == "accuracy" else (1, "", 4)
        cells = []
        for kind in ("baseline", "augmented", "delta"):
            stat = record[kind]
            sign = "+" if kind == "delta" else ""
            cells.append(f"{scale * stat['mean']:{sign}.{precision}f} ± {scale * stat['sample_standard_deviation']:.{precision}f}" +
                         (suffix if kind == "delta" else ("%" if scale == 100 else "")))
        measure = "Accuracy" if record["metric"] == "accuracy" else "Macro F1"
        lines.append(f"| {NAMES[record['split']]} | {NAMES[record['mode']]} | {measure} | " + " | ".join(cells) + " |")
    lines += ["", "Positive changes mean higher scores; negative changes mean lower scores. "
              "Accuracy changes are percentage points (pp), not percent improvement. "
              "Macro F1 gives each category equal weight.", "", "![Original and augmented results](comparison.png)", "",
              "## Every seed", "", "| Seed | Dataset | Model | Original accuracy | Augmented accuracy | Original F1 | Augmented F1 |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for r in result["rows"]:
        lines.append(f"| {r['seed']} | {NAMES[r['split']]} | {NAMES[r['mode']]} | {r['baseline_accuracy']:.2%} | "
                     f"{r['augmented_accuracy']:.2%} | {r['baseline_macro_f1']:.4f} | {r['augmented_macro_f1']:.4f} |")
    # Choose examples by the ORIGINAL errors, so the displayed selection cannot
    # quietly favor whichever mistakes the new models happen to fix.
    for split, count in (("source_test", 3), ("target_test", 5)):
        lines += ["", f"## Changes in common {NAMES[split]} mistakes", "",
                  f"These are the {count} most frequent original wrong-category patterns per model. Counts are means across "
                  "three seeds on the same photos, not additional independent images. The CSV includes every observed error pair.", "",
                  "| Model | Actual category | Predicted category | Original errors | Augmented errors | Change |",
                  "| --- | --- | --- | ---: | ---: | ---: |"]
        for mode in MODES:
            patterns = sorted((r for r in result["error_patterns"] if r["mode"] == mode and r["split"] == split),
                              key=lambda r: (-r["baseline_mean"], r["true_category"], r["predicted_category"]))[:count]
            for r in patterns:
                actual = r["true_category"].replace("___", " — ").replace("_", " ")
                predicted = r["predicted_category"].replace("___", " — ").replace("_", " ")
                lines.append(f"| {NAMES[mode]} | {actual} | {predicted} | {r['baseline_mean']:.2f} | "
                             f"{r['augmented_mean']:.2f} | {r['delta_mean']:+.2f} |")
    lines += ["", "## What this does and does not show", ""]
    lines += [f"- {limit}" for limit in result["limits"]]
    lines += ["", "The original paper and results remain unchanged. This follow-up evaluates one fixed recipe; "
              "it does not prove augmentation always helps, resolve uncertain category labels, or establish a reliable field diagnostic.", "",
              "[All measurements and input fingerprints](comparison.json) · [Per-seed table](comparison.csv) · "
              "[Full error-pattern table](error-patterns.csv)", ""]
    (destination / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("docs/evaluation/final-results.json"))
    parser.add_argument("--augmented", type=Path, required=True)
    parser.add_argument("--baseline-runs", type=Path, required=True)
    parser.add_argument("--augmented-runs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = compare(read_json(args.baseline), read_json(args.augmented), args.baseline_runs, args.augmented_runs)
    result["input_sha256"] = {"baseline": digest(args.baseline), "augmented": digest(args.augmented)}
    write_report(result, args.output_dir)
    print(args.output_dir / "report.md")


if __name__ == "__main__":
    main()
