"""Cross-dataset scores split into drone and non-drone test sets (exploratory, no retraining).

Groups the test sets by viewpoint (drone: R3, S3; not drone: R1, R2, R4, S1, S2;
S4 on its own), compares the hybrid steps with ViT-B/16 runs of the same seeds,
and lists all five baselines per training and test set. Writes
drone_split_runs.csv, drone_split_summary.csv and drone_split_baselines.csv.

Usage:
    python 04_experiments/src/drone_split.py --results RESULTS_FOLDER
"""

import argparse
import csv
import os
import statistics

GROUPS = {
    "drone": ["R3", "S3"],
    "not_drone": ["R1", "R2", "R4", "S1", "S2"],
    "mixed": ["ALT_WILDFIRE"],
}

TRAIN_DATASETS = ["R4", "R2"]

BASELINE_MODELS = ["resnet50", "mobilenet_v2", "efficientnet_b3", "densenet121", "vit_b16"]
TRAIN_VIEW = {"R1": "ground", "R2": "ground", "R3": "drone", "R4": "ground"}
TEST_ORDER = ["R1", "R2", "R3", "R4", "S1", "S2", "S3", "ALT_WILDFIRE"]

MODEL_ORDER = [
    "vit_b16",
    "densenet121",
    "hybrid concat",
    "hybrid transformer",
    "hybrid concat+mixstyle (final)",
    "hybrid concat+mixstyle+syn",
]

HYBRID_NAMES = {
    "densenet121-concat": "hybrid concat",
    "densenet121-transformer": "hybrid transformer",
    "densenet121-concat+mixstyle": "hybrid concat+mixstyle (final)",
    "densenet121-concat+mixstyle+syn": "hybrid concat+mixstyle+syn",
}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_rows(results):
    """All fine-tuned test rows of ViT-B/16, DenseNet-121 and the hybrid, with one 'model' name each."""
    rows = []
    for single in ["vit_b16", "densenet121"]:
        for row in read_csv(os.path.join(results, f"{single}_scores.csv")):
            if row["mode"] == "finetuned" and row["train_dataset"] in TRAIN_DATASETS:
                row["model_name"] = single
                rows.append(row)
    for row in read_csv(os.path.join(results, "hybrid_scores.csv")):
        if row["variant"] in HYBRID_NAMES and row["train_dataset"] in TRAIN_DATASETS:
            row["model_name"] = HYBRID_NAMES[row["variant"]]
            rows.append(row)
    return rows


def group_means(test_rows, train_dataset):
    """Mean macro-F1, recall and specificity per group, leaving out the training dataset."""
    by_dataset = {row["test_dataset"]: row for row in test_rows}
    result = {}
    for group, datasets in GROUPS.items():
        used = [d for d in datasets if d != train_dataset and d in by_dataset]
        for measure in ["macro_f1", "recall", "specificity"]:
            values = [float(by_dataset[d][measure]) for d in used]
            result[f"{group}_{measure}"] = statistics.mean(values) if values else None
        result[f"{group}_datasets"] = " ".join(used)
    return result


def per_run(rows):
    """One row per (model, training set, seed) with the group means."""
    runs = {}
    for row in rows:
        key = (row["model_name"], row["train_dataset"], int(row["seed"]))
        runs.setdefault(key, []).append(row)
    table = []
    for (model, train, seed), test_rows in runs.items():
        entry = {"model": model, "train_dataset": train, "seed": seed}
        entry.update(group_means(test_rows, train))
        table.append(entry)
    return table


def mean_sd(values):
    if len(values) == 1:
        return values[0], None
    return statistics.mean(values), statistics.stdev(values)


def summarize(run_table):
    """Mean and SD over seeds per (model, training set), and the change from ViT-B/16."""
    summary = []
    for train in TRAIN_DATASETS:
        vit_runs = {r["seed"]: r for r in run_table if r["model"] == "vit_b16" and r["train_dataset"] == train}
        for model in MODEL_ORDER:
            runs = [r for r in run_table if r["model"] == model and r["train_dataset"] == train]
            if not runs:
                continue
            seeds = sorted(r["seed"] for r in runs)
            entry = {"train_dataset": train, "model": model, "seeds": " ".join(str(s) for s in seeds)}
            for group in GROUPS:
                for measure in ["macro_f1", "recall", "specificity"]:
                    m, sd = mean_sd([r[f"{group}_{measure}"] for r in runs])
                    entry[f"{group}_{measure}_mean"] = round(m, 4)
                    entry[f"{group}_{measure}_sd"] = round(sd, 4) if sd is not None else ""
                vit_same, _ = mean_sd([vit_runs[s][f"{group}_macro_f1"] for s in seeds])
                entry[f"{group}_macro_f1_vs_vit"] = round(entry[f"{group}_macro_f1_mean"] - vit_same, 4)
                _, vit_sd = mean_sd([r[f"{group}_macro_f1"] for r in vit_runs.values()])
                entry[f"{group}_vit_seed_sd"] = round(vit_sd, 4) if vit_sd is not None else ""
            summary.append(entry)
    return summary


def baseline_table(results):
    """Macro-F1 per test set for every fine-tuned baseline, mean over its seeds."""
    table = []
    for model in BASELINE_MODELS:
        rows = [r for r in read_csv(os.path.join(results, f"{model}_scores.csv")) if r["mode"] == "finetuned"]
        for train in ["R3", "R1", "R2", "R4"]:
            train_rows = [r for r in rows if r["train_dataset"] == train]
            seeds = sorted({int(r["seed"]) for r in train_rows})
            entry = {"model": model, "train_dataset": train, "train_view": TRAIN_VIEW[train],
                     "seeds": " ".join(str(s) for s in seeds)}
            for test in TEST_ORDER:
                values = [float(r["macro_f1"]) for r in train_rows if r["test_dataset"] == test]
                entry[test] = round(statistics.mean(values), 4)
            for group in ["drone", "not_drone"]:
                used = [d for d in GROUPS[group] if d != train]
                entry[f"{group}_mean"] = round(statistics.mean(entry[d] for d in used), 4)
                entry[f"{group}_sets"] = " ".join(used)
            table.append(entry)
    return table


def print_baselines(table):
    print("\nBaselines, fine-tuned: macro-F1 per test set (mean over seeds); own training set in [ ]")
    names = [d if d != "ALT_WILDFIRE" else "S4" for d in TEST_ORDER]
    print(f"  {'model':16s} {'train':9s} " + " ".join(f"{n:>7s}" for n in names) + f" {'drone':>7s} {'ground':>7s}")
    for e in table:
        cells = []
        for d in TEST_ORDER:
            text = f"{e[d]:.3f}"
            cells.append(f"[{text}]" if d == e["train_dataset"] else f" {text} ")
        print(f"  {e['model']:16s} {e['train_dataset'] + ' ' + e['train_view']:9s} " + " ".join(f"{c:>7s}" for c in cells)
              + f" {e['drone_mean']:7.3f} {e['not_drone_mean']:7.3f}")


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summary):
    for train in TRAIN_DATASETS:
        print(f"\nTrained on {train}: macro-F1, mean over seeds (change from ViT-B/16 with the same seeds)")
        print(f"  {'model':34s} {'seeds':10s} {'drone':>16s} {'not drone':>16s} {'S4 mixed':>16s}")
        for e in summary:
            if e["train_dataset"] != train:
                continue
            cells = []
            for group in GROUPS:
                cells.append(f"{e[f'{group}_macro_f1_mean']:.3f} ({e[f'{group}_macro_f1_vs_vit']:+.3f})")
            print(f"  {e['model']:34s} {e['seeds']:10s} {cells[0]:>16s} {cells[1]:>16s} {cells[2]:>16s}")
        vit = [e for e in summary if e["train_dataset"] == train and e["model"] == "vit_b16"][0]
        print(f"  ViT-B/16 seed SD: drone {vit['drone_vit_seed_sd']}, not drone {vit['not_drone_vit_seed_sd']}, "
              f"S4 {vit['mixed_vit_seed_sd']}")


def main():
    parser = argparse.ArgumentParser(description="Hybrid on drone vs non-drone test sets")
    parser.add_argument("--results", required=True, help="folder with *_scores.csv and hybrid_scores.csv")
    options = parser.parse_args()

    rows = load_rows(options.results)
    run_table = per_run(rows)
    run_table.sort(key=lambda r: (r["train_dataset"], MODEL_ORDER.index(r["model"]), r["seed"]))
    summary = summarize(run_table)

    write_csv(os.path.join(options.results, "drone_split_runs.csv"), run_table)
    write_csv(os.path.join(options.results, "drone_split_summary.csv"), summary)
    print_summary(summary)

    baselines = baseline_table(options.results)
    write_csv(os.path.join(options.results, "drone_split_baselines.csv"), baselines)
    print_baselines(baselines)
    print(f"\nWrote drone_split_runs.csv ({len(run_table)} rows), drone_split_summary.csv ({len(summary)} rows) "
          f"and drone_split_baselines.csv ({len(baselines)} rows)")


if __name__ == "__main__":
    main()
