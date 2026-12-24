"""Averaged predictions of several trained runs (exploratory, no retraining).

Builds predictors from the saved predictions of the fine-tuned ViT-B/16,
DenseNet-121 and hybrid runs (single seeds, seed averages, ViT + DenseNet),
scores them at threshold 0.5 on every test dataset and writes
ensemble_runs.csv and ensemble_summary.csv.

Usage:
    python 04_experiments/src/ensemble_predictions.py --results RESULTS_FOLDER [...] [--out FOLDER]
"""

import argparse
import csv
import statistics
from pathlib import Path

import numpy as np

SEEDS = ["42", "1", "2"]
TRAIN_SETS = ["R1", "R2", "R3", "R4"]
RUN_NAMES = {
    "vit": "within_{t}_vit_b16_finetuned_seed{s}",
    "densenet": "within_{t}_densenet121_finetuned_seed{s}",
    "hybrid": "within_{t}_hybrid-densenet121-concat_finetuned_seed{s}_mixstyle",
}


def find_run(folders, name):
    """Return the predictions.csv of a run, looking in every results folder."""
    for folder in folders:
        path = Path(folder) / name / "predictions.csv"
        if path.exists():
            return path
    return None


def load_predictions(path):
    """Read one predictions.csv into {(test_dataset, image): (label, probability)}."""
    with open(path, encoding="utf-8") as f:
        return {(r["test_dataset"], r["image"]): (int(r["label"]), float(r["fire_probability"]))
                for r in csv.DictReader(f)}


def average(runs):
    """Mean fire probability of several runs, on the images they all share."""
    keys = set(runs[0])
    for run in runs[1:]:
        keys &= set(run)
    return {k: (runs[0][k][0], statistics.fmean(run[k][1] for run in runs)) for k in keys}


def scores(labels, probs):
    """Macro-F1, recall and specificity at threshold 0.5."""
    pred = probs >= 0.5
    tp = int(np.sum(pred & (labels == 1)))
    tn = int(np.sum(~pred & (labels == 0)))
    fp = int(np.sum(pred & (labels == 0)))
    fn = int(np.sum(~pred & (labels == 1)))
    f1_fire = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    f1_none = 2 * tn / (2 * tn + fn + fp) if tn + fn + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return (f1_fire + f1_none) / 2, recall, specificity


def score_predictor(predictions, train_set):
    """Scores per test dataset for one predictor."""
    result = {}
    for test_set in sorted({k[0] for k in predictions}):
        items = [v for k, v in predictions.items() if k[0] == test_set]
        labels = np.array([v[0] for v in items])
        probs = np.array([v[1] for v in items])
        result[test_set] = (len(items),) + scores(labels, probs)
    return result


def main():
    parser = argparse.ArgumentParser(description="Score ensembles of saved predictions")
    parser.add_argument("--results", nargs="+", default=["04_experiments/results_tf"],
                        help="folders that contain the run folders")
    parser.add_argument("--out", default="", help="output folder (default: the first --results folder)")
    options = parser.parse_args()
    out = Path(options.out or options.results[0])

    run_rows, summary_rows = [], []
    for train_set in TRAIN_SETS:
        runs = {}
        for model, pattern in RUN_NAMES.items():
            for seed in SEEDS:
                path = find_run(options.results, pattern.format(t=train_set, s=seed))
                if path:
                    runs[(model, seed)] = load_predictions(path)
        if not runs:
            continue

        predictors = []
        for model in RUN_NAMES:
            seeds = [s for s in SEEDS if (model, s) in runs]
            for s in seeds:
                predictors.append((model, s, [runs[(model, s)]]))
            if len(seeds) == 3:
                predictors.append((f"{model} x3", "all", [runs[(model, s)] for s in seeds]))
        for s in SEEDS:
            if ("vit", s) in runs and ("densenet", s) in runs:
                predictors.append(("vit+densenet", s, [runs[("vit", s)], runs[("densenet", s)]]))
        six = [runs[(m, s)] for m in ("vit", "densenet") for s in SEEDS if (m, s) in runs]
        if len(six) == 6:
            predictors.append(("all 6", "all", six))

        cross_by_name = {}
        for name, seed, members in predictors:
            per_test = score_predictor(average(members), train_set)
            for test_set, (images, macro_f1, recall, specificity) in per_test.items():
                run_rows.append({"predictor": name, "seed": seed, "train_dataset": train_set,
                                 "test_dataset": test_set, "kind": "within" if test_set == train_set else "cross",
                                 "images": images, "macro_f1": round(macro_f1, 4), "recall": round(recall, 4),
                                 "specificity": round(specificity, 4)})
            cross = [v for k, v in per_test.items() if k != train_set]
            entry = cross_by_name.setdefault(name, {"cross": [], "recall": [], "spec": [], "within": [], "seeds": []})
            entry["cross"].append(statistics.fmean(v[1] for v in cross))
            entry["recall"].append(statistics.fmean(v[2] for v in cross))
            entry["spec"].append(statistics.fmean(v[3] for v in cross))
            entry["within"].append(per_test[train_set][1])
            entry["seeds"].append(seed)

        for name, e in cross_by_name.items():
            summary_rows.append({
                "predictor": name, "train_dataset": train_set, "seeds": " ".join(e["seeds"]),
                "cross_macro_f1_mean": round(statistics.fmean(e["cross"]), 4),
                "cross_macro_f1_std": round(statistics.stdev(e["cross"]), 4) if len(e["cross"]) > 1 else "",
                "cross_recall": round(statistics.fmean(e["recall"]), 4),
                "cross_specificity": round(statistics.fmean(e["spec"]), 4),
                "within_macro_f1": round(statistics.fmean(e["within"]), 4)})

    for file_name, rows in (("ensemble_runs.csv", run_rows), ("ensemble_summary.csv", summary_rows)):
        with open(out / file_name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {out / file_name} ({len(rows)} rows)")

    print(f"\n{'predictor':14s} {'train':5s} {'new datasets':>14s} {'recall':>7s} {'spec.':>7s} {'own':>7s}")
    for r in summary_rows:
        spread = f" +-{r['cross_macro_f1_std']:.3f}" if r["cross_macro_f1_std"] != "" else "       "
        print(f"{r['predictor']:14s} {r['train_dataset']:5s} {r['cross_macro_f1_mean']:7.3f}{spread} "
              f"{r['cross_recall']:7.3f} {r['cross_specificity']:7.3f} {r['within_macro_f1']:7.3f}")


if __name__ == "__main__":
    main()
