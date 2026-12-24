"""Scores of the nine models kept for the sealed Boreal test (no retraining).

Reads the final hybrid, ViT-B/16 and DenseNet-121 runs trained on R4 (seeds 42,
1, 2), gives macro-F1 on R4 and on the seven cross-dataset test sets with mean,
standard deviation, min and max over the seeds, and can print the earlier runs
of the same names next to them. Writes sealed_models_runs.csv and
sealed_models_summary.csv.

Usage:
    python 04_experiments/src/summarize_sealed_models.py --results RESULTS_FOLDER [--first EARLIER_RESULTS_FOLDER]
"""

import argparse
import csv
import json
import os
import statistics

MODELS = {
    "hybrid (final)": "within_R4_hybrid-densenet121-concat_finetuned_seed{seed}_mixstyle",
    "vit_b16": "within_R4_vit_b16_finetuned_seed{seed}",
    "densenet121": "within_R4_densenet121_finetuned_seed{seed}",
}
SEEDS = [42, 1, 2]

TRAIN = "R4"
CROSS = ["R1", "R2", "R3", "S1", "S2", "S3", "ALT_WILDFIRE"]


def read_run(folder):
    """Macro-F1 per test set of one run."""
    with open(os.path.join(folder, "test_metrics.json"), encoding="utf-8") as f:
        test = json.load(f)["test"]
    return {name: test[name]["macro_f1"] for name in [TRAIN] + CROSS}


def run_table(results):
    """One row per run."""
    rows = []
    for model, pattern in MODELS.items():
        for seed in SEEDS:
            run = pattern.format(seed=seed)
            scores = read_run(os.path.join(results, run))
            row = {"model": model, "seed": seed, "run": run}
            for name in [TRAIN] + CROSS:
                row[name] = scores[name]
            row["cross_mean"] = statistics.mean(scores[name] for name in CROSS)
            rows.append(row)
    return rows


def summary_table(rows):
    """One row per model: mean, standard deviation, min and max over the seeds."""
    table = []
    for model in MODELS:
        own = [r for r in rows if r["model"] == model]
        entry = {"model": model, "seeds": len(own)}
        for measure in [TRAIN, "cross_mean"]:
            values = [r[measure] for r in own]
            entry[f"{measure}_mean"] = statistics.mean(values)
            entry[f"{measure}_sd"] = statistics.stdev(values)
            entry[f"{measure}_min"] = min(values)
            entry[f"{measure}_max"] = max(values)
        for name in CROSS:
            entry[f"{name}_mean"] = statistics.mean(r[name] for r in own)
        table.append(entry)
    return table


def print_summary(title, table):
    print(title)
    for e in table:
        print(f"  {e['model']:15s} R4 {e['R4_mean']:.3f} +/- {e['R4_sd']:.3f}   "
              f"cross {e['cross_mean_mean']:.3f} +/- {e['cross_mean_sd']:.3f}   "
              f"(min {e['cross_mean_min']:.3f}, max {e['cross_mean_max']:.3f})")


def write_csv(path, rows):
    rounded = [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rounded[0].keys()))
        writer.writeheader()
        writer.writerows(rounded)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="folder with the nine kept runs")
    parser.add_argument("--first", default="", help="folder with the earlier runs of the same names")
    options = parser.parse_args()

    rows = run_table(options.results)
    table = summary_table(rows)

    print("Per run (macro-F1)")
    for r in rows:
        print(f"  {r['model']:15s} seed {r['seed']:<3d} R4 {r['R4']:.3f}   cross {r['cross_mean']:.3f}")
    print_summary("Kept models, mean over seeds 42, 1, 2", table)

    hybrid = table[0]
    for other in table[1:]:
        gap = hybrid["cross_mean_mean"] - other["cross_mean_mean"]
        print(f"  hybrid minus {other['model']}: cross {gap:+.3f}")

    if options.first:
        print_summary("Earlier runs of the same names (for comparison only)",
                      summary_table(run_table(options.first)))

    write_csv(os.path.join(options.results, "sealed_models_runs.csv"), rows)
    write_csv(os.path.join(options.results, "sealed_models_summary.csv"), table)
    print(f"Wrote sealed_models_runs.csv and sealed_models_summary.csv in {options.results}")


if __name__ == "__main__":
    main()
