"""Confusion matrices, error rates, ROC curves and training curves of the nine kept models.

Reads predictions.csv, history.csv and test_metrics.json of the final hybrid,
ViT-B/16 and DenseNet-121 runs trained on R4 (seeds 42, 1, 2). Draws the
confusion matrices (rows divided by their totals) on the R4 test part and as the
mean of the seven new test sets, the miss and false alarm rate per test set, the
ROC curves per test set with the 0.5 threshold marked, and training loss and
validation macro-F1 per epoch. Checks the confusion counts against
test_metrics.json and takes the ROC-AUC from there. Writes
sealed_models_confusion_auc.csv and the figures. CPU only.

Usage:
    python 04_experiments/src/plot_sealed_models.py [--results RESULTS_FOLDER]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score, roc_curve


SEEDS = [42, 1, 2]
TRAIN = "R4"
CROSS = ["R1", "R2", "R3", "S1", "S2", "S3", "ALT_WILDFIRE"]
SET_NAMES = {"R4": "R4 D-Fire (test part)", "R1": "R1 Forest Fire Images", "R2": "R2 FASDD_CV",
             "R3": "R3 FASDD_UAV", "S1": "S1 BoWFire", "S2": "S2 FESB MLID", "S3": "S3 UAVs-FFDB",
             "ALT_WILDFIRE": "S4 Wildfire Dataset"}

MODELS = {"hybrid": ("within_R4_hybrid-densenet121-concat_finetuned_seed{seed}_mixstyle", "Final hybrid"),
          "vit": ("within_R4_vit_b16_finetuned_seed{seed}", "ViT-B/16"),
          "densenet": ("within_R4_densenet121_finetuned_seed{seed}", "DenseNet-121")}

THRESHOLD = 0.5
FPR_GRID = np.linspace(0, 1, 201)

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
COLORS = {"hybrid": "#257de0", "vit": "#f47230", "densenet": "#00b894"}
LIGHT = {"hybrid": "#9dc8f7", "vit": "#f9b996", "densenet": "#8fdcc8"}
SHARE_COLORS = LinearSegmentedColormap.from_list(
    "share_blue", ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlesize": 8.5, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def read_options():
    parser = argparse.ArgumentParser(description="Figures of the nine kept R4 models.")
    parser.add_argument("--results", default="04_experiments/results_rerun")
    return parser.parse_args()


def read_runs(results):
    """predictions, history and stored test metrics of the nine runs."""
    runs = {}
    for model, (pattern, _) in MODELS.items():
        for seed in SEEDS:
            folder = Path(results) / pattern.format(seed=seed)
            if not folder.exists():
                raise SystemExit(f"Missing run folder {folder}")
            with open(folder / "test_metrics.json", encoding="utf-8") as f:
                stored = json.load(f)
            runs[(model, seed)] = {"predictions": pd.read_csv(folder / "predictions.csv"),
                                   "history": pd.read_csv(folder / "history.csv"),
                                   "stored": stored}
    return runs


def count_table(runs):
    """One row per run and test set: confusion counts, rates and ROC-AUC."""
    rows = []
    for (model, seed), run in runs.items():
        for test, part in run["predictions"].groupby("test_dataset"):
            label = part.label.to_numpy()
            said_fire = part.fire_probability.to_numpy() >= THRESHOLD
            tp = int(np.sum(said_fire & (label == 1)))
            fn = int(np.sum(~said_fire & (label == 1)))
            fp = int(np.sum(said_fire & (label == 0)))
            tn = int(np.sum(~said_fire & (label == 0)))
            stored = run["stored"]["test"][test]
            rows.append({"model": model, "seed": seed, "test_dataset": test, "images": len(part),
                         "TP": tp, "FN": fn, "FP": fp, "TN": tn,
                         "recall": tp / (tp + fn), "miss_rate": fn / (tp + fn),
                         "false_alarm_rate": fp / (fp + tn), "specificity": tn / (fp + tn),
                         "auc": stored["auc"],
                         "auc_rounded": roc_auc_score(label, part.fire_probability)})
    return pd.DataFrame(rows)


def check_against_stored(table, runs):
    """Counts from predictions.csv vs those in test_metrics.json, and the AUC difference due to rounding."""
    count_mismatches = 0
    for row in table.itertuples():
        stored = runs[(row.model, row.seed)]["stored"]["test"][row.test_dataset]
        if (row.TN, row.FP, row.FN) != (stored["true_negatives"], stored["false_positives"],
                                         stored["false_negatives"]):
            count_mismatches += 1
    return count_mismatches, float((table.auc - table.auc_rounded).abs().max())


def mean_roc(runs, model, test):
    """ROC curve averaged over the seeds at fixed false alarm rates, and the mean 0.5 point."""
    curves, points = [], []
    for seed in SEEDS:
        part = runs[(model, seed)]["predictions"]
        part = part[part.test_dataset == test]
        fpr, tpr, _ = roc_curve(part.label, part.fire_probability)
        curves.append(np.interp(FPR_GRID, fpr, tpr))
        said_fire = part.fire_probability >= THRESHOLD
        points.append((np.mean(said_fire[part.label == 0]), np.mean(said_fire[part.label == 1])))
    curve = np.mean(curves, axis=0)
    curve[0] = 0.0
    return curve, np.mean(points, axis=0)


def save(fig, path):
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def confusion_figure(table, path):
    """2 rows (R4 test part, mean of the new sets) x 3 models; rows of each matrix sum to 1."""
    groups = [("R4", "R4 D-Fire test part\n(training dataset)"),
              ("cross", "New datasets\n(mean of 7 test sets)")]
    fig, axes = plt.subplots(2, len(MODELS), figsize=(6.4, 4.4))
    for r, (group, group_label) in enumerate(groups):
        part = table[table.test_dataset == TRAIN] if group == "R4" else table[table.test_dataset.isin(CROSS)]
        for c, (model, (_, name)) in enumerate(MODELS.items()):
            ax = axes[r, c]
            per_seed = part[part.model == model].groupby("seed")[
                ["recall", "miss_rate", "false_alarm_rate", "specificity"]].mean()
            cells = [["recall", "miss_rate"], ["false_alarm_rate", "specificity"]]
            mean = np.array([[per_seed[k].mean() for k in row] for row in cells])
            ax.imshow(mean, cmap=SHARE_COLORS, vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    k = cells[i][j]
                    color = "white" if mean[i, j] > 0.55 else INK
                    ax.text(j, i - 0.08, f"{mean[i, j]:.2f}", ha="center", va="center", fontsize=11,
                            color=color, fontweight="bold")
                    ax.text(j, i + 0.22, f"{per_seed[k].min():.2f}-{per_seed[k].max():.2f}",
                            ha="center", va="center", fontsize=6.8, color=color)
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["fire", "no fire"] if r == 1 else ["", ""])
            ax.set_yticklabels(["fire", "no fire"] if c == 0 else ["", ""])
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(name, fontsize=9)
            if r == 1 and c == 1:
                ax.set_xlabel("predicted class", fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{group_label}\n\ntrue class", fontsize=8)
    fig.text(0.5, -0.02, "Each row of a matrix sums to 1: top row = recall and miss rate, bottom row = "
             "false alarm rate and specificity.\nBig number: mean of seeds 42, 1, 2; small: lowest and "
             "highest seed. Threshold 0.5.", ha="center", fontsize=7, color=INK_2)
    fig.tight_layout()
    save(fig, path)


def error_rate_figure(table, path):
    """Miss rate and false alarm rate per test set, one dot per model (mean of seeds)."""
    sets = [TRAIN] + CROSS
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    measures = [("miss_rate", "Missed fire\n(share of fire images)"),
                ("false_alarm_rate", "False alarms\n(share of no-fire images)")]
    offsets = {"hybrid": -0.22, "vit": 0.0, "densenet": 0.22}
    for ax, (measure, title) in zip(axes, measures):
        ax.set_xlim(-0.02, 0.82)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
        for t in ax.get_xticks():
            ax.axvline(t, color=GRID, lw=0.8, zorder=0)
        ax.axhspan(-0.5, 0.5, color="#f9f9f9", zorder=0, lw=0)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
        for y, test in enumerate(sets):
            for model in MODELS:
                values = table[(table.model == model) & (table.test_dataset == test)][measure]
                ax.scatter(values, [y + offsets[model]] * len(values), s=9, color=LIGHT[model], lw=0, zorder=2)
                ax.scatter(values.mean(), y + offsets[model], s=30, color=COLORS[model],
                           edgecolor="white", lw=1, zorder=3)
    axes[0].set_yticks(range(len(sets)))
    axes[0].set_yticklabels([SET_NAMES[s] for s in sets])
    axes[0].set_ylim(len(sets) - 0.5, -0.5)
    handles = [Line2D([], [], marker="o", ls="", color=COLORS[m], markersize=6, label=name)
               for m, (_, name) in MODELS.items()]
    handles.append(Line2D([], [], marker="o", ls="", color="#bbbbbb", markersize=4, label="light dots: single seeds"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.06), fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, path)


def roc_figure(runs, table, path):
    """ROC curve per test set (mean of seeds), dot = the 0.5 threshold the models use."""
    sets = [TRAIN] + CROSS
    fig, axes = plt.subplots(2, 4, figsize=(7.6, 4.5), sharex=True, sharey=True)
    for ax, test in zip(axes.ravel(), sets):
        ax.plot([0, 1], [0, 1], color=INK_2, lw=1, ls=(0, (6, 4)), zorder=1)
        ax.set_aspect("equal")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_title(SET_NAMES[test], loc="left", fontsize=8)
        for k, model in enumerate(MODELS):
            curve, point = mean_roc(runs, model, test)
            ax.plot(FPR_GRID, curve, color=COLORS[model], lw=1.8, solid_capstyle="round", zorder=2)
            ax.plot(*point, marker="o", markersize=5.5, color=COLORS[model], markeredgecolor="white",
                    markeredgewidth=1.2, zorder=3)
            auc = table[(table.model == model) & (table.test_dataset == test)].auc.mean()
            y = 0.30 - 0.11 * k
            ax.plot([0.52, 0.62], [y, y], color=COLORS[model], lw=1.8, transform=ax.transAxes)
            ax.text(0.66, y, f"AUC {auc:.3f}", transform=ax.transAxes, va="center", fontsize=6.8, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("false alarm rate", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("recall", fontsize=8)
    handles = [Line2D([], [], color=COLORS[m], lw=1.8, label=name) for m, (_, name) in MODELS.items()]
    handles += [Line2D([], [], marker="o", ls="", markerfacecolor="#999999", markeredgecolor="white",
                       markersize=6, label="threshold 0.5 (used)"),
                Line2D([], [], color=INK_2, lw=1, ls=(0, (6, 4)), label="guessing")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04), fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, path)


def training_figure(runs, path):
    """Training loss (top) and validation macro-F1 (bottom) per epoch, three seeds per model."""
    fig, axes = plt.subplots(2, len(MODELS), figsize=(7.2, 4.0), sharex=True, sharey="row")
    for c, (model, (_, name)) in enumerate(MODELS.items()):
        for seed in SEEDS:
            h = runs[(model, seed)]["history"]
            axes[0, c].plot(h.epoch, h.train_loss, color=COLORS[model], lw=1.5, alpha=0.85)
            axes[1, c].plot(h.epoch, h.val_macro_f1, color=COLORS[model], lw=1.5, alpha=0.85)
            best = h.loc[h.val_macro_f1.idxmax()]
            axes[1, c].plot(best.epoch, best.val_macro_f1, marker="o", markersize=5.5, color=COLORS[model],
                            markeredgecolor="white", markeredgewidth=1.2, zorder=3)
        axes[0, c].set_title(name, loc="left", fontsize=9)
        axes[1, c].set_xlabel("epoch", fontsize=8)
        for ax in axes[:, c]:
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            ax.set_xticks([1, 4, 7, 10])
    axes[0, 0].set_ylabel("training loss", fontsize=8)
    axes[1, 0].set_ylabel("validation macro-F1\n(R4 validation part)", fontsize=8)
    handles = [Line2D([], [], color=INK_2, lw=1.5, label="one line per seed (42, 1, 2)"),
               Line2D([], [], marker="o", ls="", markerfacecolor="#999999", markeredgecolor="white",
                      markersize=6, label="best epoch = weights kept")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03), fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, path)


def main():
    options = read_options()
    results = Path(options.results)
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    runs = read_runs(results)
    table = count_table(runs)
    mismatches, auc_difference = check_against_stored(table, runs)
    print(f"Check vs test_metrics.json: {mismatches} confusion counts differ; AUC from the rounded "
          f"probabilities differs by up to {auc_difference:.4f}, so the stored AUC is used")
    table.drop(columns="auc_rounded").round(4).to_csv(results / "sealed_models_confusion_auc.csv", index=False)

    confusion_figure(table, figures / "fig_confusion")
    error_rate_figure(table, figures / "fig_error_rates")
    roc_figure(runs, table, figures / "fig_roc")
    training_figure(runs, figures / "fig_training")

    print("\nMean of 3 seeds: R4 test part | mean of the 7 new test sets")
    print(f"  {'model':14s} {'recall':>13s} {'false alarms':>15s} {'AUC':>13s}")
    for model, (_, name) in MODELS.items():
        own = table[(table.model == model) & (table.test_dataset == TRAIN)]
        new = table[(table.model == model) & table.test_dataset.isin(CROSS)]
        print(f"  {name:14s} {own.recall.mean():.3f} | {new.recall.mean():.3f}   "
              f"{own.false_alarm_rate.mean():.3f} | {new.false_alarm_rate.mean():.3f}   "
              f"{own.auc.mean():.3f} | {new.auc.mean():.3f}")
    print("\nBest epoch per seed (42, 1, 2):")
    for model, (_, name) in MODELS.items():
        epochs = [int(runs[(model, s)]["stored"]["best_epoch"]) for s in SEEDS]
        print(f"  {name:14s} {epochs}")
    print(f"\nWritten to {figures} and {results / 'sealed_models_confusion_auc.csv'}")


if __name__ == "__main__":
    main()
