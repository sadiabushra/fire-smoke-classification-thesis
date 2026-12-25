"""Tables, charts and example pictures of the Grad-CAM results (RQ4).

Reads the gradcam_tf.py output of the nine kept R4 models (final hybrid,
ViT-B/16, DenseNet-121; seeds 42, 1, 2). Gives the pointing game and energy
share on found fire images against a centre and a flat-map baseline, the
pointing game on found vs missed fire images, the deletion check against its
control, the miss rate of fire images whose fire or smoke is cropped out of the
test view, and the S2 mask class under the map peak. Draws the charts and
example pictures with the seed-42 models (images drawn at random, fixed seed).
CPU only.

Usage:
    python 04_experiments/src/analyze_gradcam.py [--results RESULTS_FOLDER] [--data UPLOAD_FOLDER] [--annotations ANNOTATIONS_FOLDER] [--out OUT_FOLDER]
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image


SIZE = 224
SEEDS = [42, 1, 2]
TEST_SETS = ["R4", "R2", "R3", "S3", "S2"]
SET_NAMES = {"R4": "R4 D-Fire\n(training data)", "R2": "R2 FASDD_CV", "R3": "R3 FASDD_UAV",
             "S3": "S3 UAVs-FFDB", "S2": "S2 FESB MLID"}
NEW_SETS = ["R2", "R3", "S3", "S2"]

MODEL_NAMES = {"hybrid": "Final hybrid", "vit": "ViT-B/16", "densenet": "DenseNet-121"}

MAPS = [("densenet", "cnn_gradcam", "DenseNet-121, Grad-CAM"),
        ("densenet", "cnn_gradcampp", "DenseNet-121, Grad-CAM++"),
        ("hybrid", "cnn_gradcam", "Hybrid CNN branch, Grad-CAM"),
        ("hybrid", "cnn_gradcampp", "Hybrid CNN branch, Grad-CAM++"),
        ("hybrid", "vit_gradcam", "Hybrid ViT branch, Grad-CAM"),
        ("vit", "vit_gradcam", "ViT-B/16, Grad-CAM")]
MAIN_MAPS = [("densenet", "cnn_gradcam", "DenseNet-121"),
             ("hybrid", "cnn_gradcam", "Hybrid, CNN branch"),
             ("hybrid", "vit_gradcam", "Hybrid, ViT branch"),
             ("vit", "vit_gradcam", "ViT-B/16")]

EXAMPLE_SEED = 0
CROP_EXAMPLE_SETS = ["R4", "R2", "R3"]
ERROR_EXAMPLES = [("FN", "R2"), ("FN", "R3"), ("FN", "S3"), ("FP", "R2"), ("FP", "S3"), ("FP", "S2")]
SMOKE_CLASS = 1

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE = "#257de0"
BLUE_LIGHT = "#9dc8f7"
ORANGE = "#f47230"
ORANGE_LIGHT = "#f9b996"
MAP_COLORS = LinearSegmentedColormap.from_list(
    "map_blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlesize": 9, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def read_options():
    parser = argparse.ArgumentParser(description="Tables and figures of the Grad-CAM results.")
    parser.add_argument("--results", default="04_experiments/results_gradcam")
    parser.add_argument("--data", default="03_datasets/processed/upload")
    parser.add_argument("--annotations", default="03_datasets/processed/annotations")
    parser.add_argument("--out", default=None, help="default: <results>/analysis")
    return parser.parse_args()


def run_info(folder):
    """(model, seed) from a run folder name, e.g. within_R4_vit_b16_finetuned_seed2."""
    name = folder.name
    model = "hybrid" if "hybrid" in name else ("vit" if "vit_b16" in name else "densenet")
    seed = int(name.split("_seed")[1].split("_")[0])
    return model, seed


def read_runs(results):
    """All gradcam_scores.csv and deletion.csv files, with model and seed columns."""
    scores, deletion, folders = [], [], {}
    for folder in sorted(Path(results).glob("within_R4_*")):
        model, seed = run_info(folder)
        folders[(model, seed)] = folder
        s = pd.read_csv(folder / "gradcam_scores.csv", dtype={"peak_mask_class": str})
        d = pd.read_csv(folder / "deletion.csv")
        scores.append(s.assign(model=model, seed=seed))
        deletion.append(d.assign(model=model, seed=seed))
    found = sorted(folders)
    expected = sorted((m, s) for m in MODEL_NAMES for s in SEEDS)
    if found != expected:
        raise SystemExit(f"Expected the nine runs {expected}, found {found}")
    return pd.concat(scores, ignore_index=True), pd.concat(deletion, ignore_index=True), folders


def pointing_energy(scores):
    """Pointing game and energy share on found fire images (TP with fire or smoke in view)."""
    tp = scores[(scores.outcome == "TP") & (scores.has_region == 1)].copy()
    tp["pointing"] = tp.peak_in_region.fillna(0)
    rows = []
    for (model, method, test, seed), part in tp.groupby(["model", "method", "test_dataset", "seed"]):
        has_map = part[part.empty_map == 0]
        rows.append({"model": model, "map": method, "test_dataset": test, "seed": seed,
                     "images": len(part), "empty_maps": int(part.empty_map.sum()),
                     "pointing": part.pointing.mean(), "centre_baseline": part.centre_in_region.mean(),
                     "energy_share": has_map.energy_in_region.mean(),
                     "area_share": has_map.area_share.mean()})
    return pd.DataFrame(rows)


def summary_over_seeds(table):
    """Mean over the three seeds; for pointing also the lowest and highest seed."""
    keys = ["model", "map", "test_dataset"]
    grouped = table.groupby(keys)
    summary = grouped[["images", "empty_maps", "pointing", "centre_baseline",
                       "energy_share", "area_share"]].mean()
    summary["pointing_min"] = grouped.pointing.min()
    summary["pointing_max"] = grouped.pointing.max()
    return summary.reset_index()


def hits_misses(scores):
    """Pointing game on found (TP) and missed (FN) fire images with fire or smoke in view."""
    part = scores[scores.outcome.isin(["TP", "FN"]) & (scores.has_region == 1)].copy()
    part["pointing"] = part.peak_in_region.fillna(0)
    table = part.groupby(["model", "method", "test_dataset", "seed", "outcome"]).agg(
        images=("image", "size"), pointing=("pointing", "mean"),
        centre_baseline=("centre_in_region", "mean")).reset_index()
    return table.rename(columns={"method": "map"})


def deletion_table(deletion):
    """Mean drop in fire probability (own map vs another image's map), images called fire."""
    called = deletion[deletion.outcome.isin(["TP", "FP"])].copy()
    called["group"] = np.where(called.test_dataset == "R4", "R4", "new")
    called["drop_own"] = called.probability - called.probability_own_removed
    called["drop_control"] = called.probability - called.probability_other_removed
    called["flip_own"] = called.probability_own_removed < 0.5
    called["flip_control"] = called.probability_other_removed < 0.5
    table = called.groupby(["model", "method", "group", "share", "seed"]).agg(
        images=("image", "size"), drop_own=("drop_own", "mean"), drop_control=("drop_control", "mean"),
        below_half_own=("flip_own", "mean"), below_half_control=("flip_control", "mean")).reset_index()
    return table.rename(columns={"method": "map"})


def cropped_out(scores):
    """Miss rate of fire images with and without annotated fire or smoke in the center square."""
    first = {model: method for model, method, _ in reversed(MAPS)}
    part = scores[(scores.label == 1) & (scores.method == scores.model.map(first))]
    table = part.groupby(["model", "test_dataset", "seed", "has_region"]).agg(
        images=("image", "size"), missed=("outcome", lambda o: (o == "FN").mean())).reset_index()
    return table.rename(columns={"has_region": "fire_in_view"})


def s2_peak_classes(scores):
    """S2: mask class under the map peak per outcome, the three seeds pooled."""
    part = scores[(scores.test_dataset == "S2") & (scores.empty_map == 0)]
    counts = part.groupby(["model", "method", "outcome", "peak_mask_class"]).size().rename("images").reset_index()
    counts["share"] = counts.images / counts.groupby(["model", "method", "outcome"]).images.transform("sum")
    return counts.rename(columns={"method": "map"})


def write_csv(table, path):
    table.round(4).to_csv(path, index=False)


def light_grid(ax, ticks):
    """Hairline vertical gridlines at the x ticks."""
    ax.set_xticks(ticks)
    for t in ticks:
        ax.axvline(t, color=GRID, lw=0.8, zorder=0)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)


def dumbbell_figure(table, rows, value, baseline, xlabel, value_label, baseline_label, path,
                    second=None, second_label=None):
    """One panel per test set, one line per map type: baseline (gray ring) or second value (orange) -> measured value (blue)."""
    fig, axes = plt.subplots(1, len(TEST_SETS), figsize=(7.6, 0.36 * len(rows) + 1.3), sharey=True)
    for ax, test in zip(axes, TEST_SETS):
        light_grid(ax, [0, 0.5, 1])
        ax.set_xlim(-0.04, 1.04)
        ax.set_title(SET_NAMES[test], loc="left", fontsize=8.5)
        for y, (model, method, _) in enumerate(rows):
            part = table[(table.model == model) & (table["map"] == method) & (table.test_dataset == test)]
            if second is None:
                left = part[baseline].mean()
                left_seeds = None
            else:
                left = part[part.outcome == second][value].mean()
                left_seeds = part[part.outcome == second][value]
                part = part[part.outcome != second]
            mean = part[value].mean()
            if not np.isnan(left):
                ax.plot([left, mean], [y, y], color=AXIS, lw=1.5, zorder=1, solid_capstyle="round")
            ax.scatter(part[value], [y] * len(part), s=12, color=BLUE_LIGHT, lw=0, zorder=2)
            if left_seeds is None:
                ax.scatter(left, y, s=34, facecolor="white", edgecolor=INK_2, lw=1.3, zorder=3)
            else:
                ax.scatter(left_seeds, [y] * len(left_seeds), s=12, color=ORANGE_LIGHT, lw=0, zorder=2)
                ax.scatter(left, y, s=44, color=ORANGE, edgecolor="white", lw=1.2, zorder=3)
            ax.scatter(mean, y, s=44, color=BLUE, edgecolor="white", lw=1.2, zorder=4)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([label for _, _, label in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.6)
    fig.supxlabel(xlabel, fontsize=8.5, color=INK_2, y=0.08)
    if second is None:
        left_handle = Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK_2,
                             markersize=6, label=baseline_label)
    else:
        left_handle = Line2D([], [], marker="o", ls="", color=ORANGE, markersize=6, label=second_label)
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, markersize=6, label=value_label),
               left_handle,
               Line2D([], [], marker="o", ls="", color=BLUE_LIGHT, markersize=4, label="light dots: single seeds")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.04), fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, path)


def deletion_figure(table, path):
    """Drop in fire probability against the share of pixels removed: own map vs control."""
    groups = [("R4", "R4 D-Fire (training data)"), ("new", "New datasets (R2, R3, S3, S2)")]
    fig, axes = plt.subplots(len(groups), len(MAIN_MAPS), figsize=(7.6, 4.3), sharex=True, sharey=True)
    for r, (group, group_label) in enumerate(groups):
        for c, (model, method, label) in enumerate(MAIN_MAPS):
            ax = axes[r, c]
            part = table[(table.model == model) & (table["map"] == method) & (table.group == group)]
            for column, color in (("drop_own", BLUE), ("drop_control", INK_2)):
                by_share = part.groupby("share")[column]
                x = [0] + [100 * s for s in by_share.mean().index]
                mean = [0] + list(by_share.mean())
                low = [0] + list(by_share.min())
                high = [0] + list(by_share.max())
                ax.fill_between(x, low, high, color=color, alpha=0.12, lw=0)
                ax.plot(x, mean, color=color, lw=2, marker="o", markersize=4,
                        markeredgecolor="white", markeredgewidth=1, solid_capstyle="round")
            ax.set_ylim(0, 0.6)
            ax.set_xticks([0, 5, 10, 20])
            ax.set_yticks([0, 0.2, 0.4, 0.6])
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            if r == 0:
                ax.set_title(label, loc="left", fontsize=8.5)
            if c == 0:
                ax.set_ylabel(f"{group_label}\n\ndrop in fire probability", fontsize=8)
    fig.supxlabel("Pixels removed (% of the image, highest map values first)", fontsize=8.5, color=INK_2, y=0.06)
    handles = [Line2D([], [], color=BLUE, lw=2, label="pixels highlighted by the image's own map"),
               Line2D([], [], color=INK_2, lw=2, label="control: pixels highlighted by another image's map"),
               Patch(color=INK_2, alpha=0.15, label="range over the three seeds")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03), fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, path)


def cropped_out_figure(table, counts, path):
    """Share of fire images missed, with the fire in view vs cropped out of the test view."""
    fig, axes = plt.subplots(1, len(CROP_EXAMPLE_SETS), figsize=(7.6, 2.0), sharey=True)
    models = ["densenet", "hybrid", "vit"]
    for ax, test in zip(axes, CROP_EXAMPLE_SETS):
        light_grid(ax, [0, 0.5, 1])
        ax.set_xlim(-0.04, 1.04)
        out, total = counts[test]
        ax.set_title(f"{SET_NAMES[test].splitlines()[0]}: {out:,} of {total:,} fire images\ncropped out",
                     loc="left", fontsize=8.5)
        for y, model in enumerate(models):
            part = table[(table.model == model) & (table.test_dataset == test)]
            inside = part[part.fire_in_view == 1].missed
            outside = part[part.fire_in_view == 0].missed
            ax.plot([inside.mean(), outside.mean()], [y, y], color=AXIS, lw=1.5, zorder=1)
            ax.scatter(inside, [y] * len(inside), s=12, color=BLUE_LIGHT, lw=0, zorder=2)
            ax.scatter(outside, [y] * len(outside), s=12, color=ORANGE_LIGHT, lw=0, zorder=2)
            ax.scatter(inside.mean(), y, s=44, color=BLUE, edgecolor="white", lw=1.2, zorder=3)
            ax.scatter(outside.mean(), y, s=44, color=ORANGE, edgecolor="white", lw=1.2, zorder=3)
    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels([MODEL_NAMES[m] for m in models])
    axes[0].set_ylim(len(models) - 0.5, -0.6)
    fig.supxlabel("Share of fire images missed (threshold 0.5)", fontsize=8.5, color=INK_2, y=0.1)
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, markersize=6, label="fire or smoke inside the test view"),
               Line2D([], [], marker="o", ls="", color=ORANGE, markersize=6, label="all of it cropped out"),
               Line2D([], [], marker="o", ls="", color=BLUE_LIGHT, markersize=4, label="light dots: single seeds")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.1), fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, path)


def save(fig, path):
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def view_geometry(width, height):
    """Same as gradcam_tf.view_geometry: short side to 224, then the center square."""
    factor = SIZE / min(width, height)
    new_w, new_h = math.ceil(width * factor), math.ceil(height * factor)
    return {"sx": new_w / width, "sy": new_h / height, "new_w": new_w, "new_h": new_h,
            "left": (new_w - SIZE) // 2, "top": (new_h - SIZE) // 2}


def test_view(path):
    """The image as the models saw it (224 x 224) and the full image."""
    full = Image.open(path).convert("RGB")
    g = view_geometry(*full.size)
    resized = full.resize((g["new_w"], g["new_h"]), Image.BILINEAR)
    view = resized.crop((g["left"], g["top"], g["left"] + SIZE, g["top"] + SIZE))
    return np.asarray(view), full, g


def annotation_in_view(note, boxes, annotations, g):
    """Boxes (in 224 view pixels, clipped) and the S2 smoke mask, as gradcam_tf.regions."""
    rectangles = []
    region = np.zeros((SIZE, SIZE), bool)
    smoke = None
    if isinstance(note["mask"], str) and note["mask"]:
        mask = Image.open(Path(annotations) / note["mask"]).resize((g["new_w"], g["new_h"]), Image.NEAREST)
        smoke = np.array(mask)[g["top"]:g["top"] + SIZE, g["left"]:g["left"] + SIZE] == SMOKE_CLASS
        region |= smoke
    for b in boxes:
        c0 = max(0, math.floor(b["x0"] * g["sx"] - g["left"]))
        c1 = min(SIZE, math.ceil(b["x1"] * g["sx"] - g["left"]))
        r0 = max(0, math.floor(b["y0"] * g["sy"] - g["top"]))
        r1 = min(SIZE, math.ceil(b["y1"] * g["sy"] - g["top"]))
        if c1 > c0 and r1 > r0:
            rectangles.append((c0, r0, c1, r1))
            region[r0:r1, c0:c1] = True
    return rectangles, smoke, region


def upsample(small):
    """Small map (7 x 7 or 14 x 14) -> 224 x 224, bilinear."""
    image = Image.fromarray(small.astype(np.float32))
    return np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR))


def draw_annotation(ax, rectangles, smoke):
    for c0, r0, c1, r1 in rectangles:
        ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0, fill=False, edgecolor=ORANGE, lw=1.4))
    if smoke is not None and smoke.any():
        ax.contour(smoke.astype(float), levels=[0.5], colors=[ORANGE], linewidths=1.4)


def draw_map(ax, view, small):
    """Gray, lightened test view with the map in blue on top; white dot = map peak."""
    gray = np.asarray(Image.fromarray(view).convert("L"), dtype=float) / 255
    ax.imshow(0.3 + 0.6 * gray, cmap="gray", vmin=0, vmax=1)
    big = upsample(small)
    if big.max() > 0:
        colors = MAP_COLORS(big)
        colors[..., 3] = 0.85 * big
        ax.imshow(colors)
        row, col = np.unravel_index(np.argmax(big), big.shape)
        ax.plot(col, row, marker="o", markersize=6, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1)
    return big


def blank(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


class Examples:
    """Everything needed to draw example rows with the seed-42 models."""

    def __init__(self, scores, folders, data, annotations):
        self.data = Path(data)
        self.annotations = Path(annotations)
        self.notes = pd.read_csv(self.annotations / "images.csv").set_index("image")
        boxes = pd.read_csv(self.annotations / "boxes.csv")
        self.boxes = {image: part.to_dict("records") for image, part in boxes.groupby("image")}
        self.seed42 = scores[scores.seed == 42]
        self.maps = {}
        for model in MODEL_NAMES:
            stored = np.load(folders[(model, 42)] / "maps.npz")
            index = {name: i for i, name in enumerate(stored["image"])}
            self.maps[model] = (stored, index)
        self.geometry_mismatches = 0

    def outcome_table(self):
        """One row per image: outcome of each seed-42 model, label, test set, fire in view."""
        first = self.seed42.drop_duplicates(["model", "image"])
        table = first.pivot(index="image", columns="model", values="outcome")
        info = first.drop_duplicates("image").set_index("image")[["test_dataset", "label", "has_region"]]
        return table.join(info)

    def scored(self, image, model, method):
        rows = self.seed42[(self.seed42.image == image) & (self.seed42.model == model) & (self.seed42.method == method)]
        return rows.iloc[0]

    def draw_row(self, axes, image, row_label):
        view, _, g = test_view(self.data / image)
        note = self.notes.loc[image]
        rectangles, smoke, region = annotation_in_view(note, self.boxes.get(image, []), self.annotations, g)
        axes[0].imshow(view)
        draw_annotation(axes[0], rectangles, smoke)
        axes[0].set_ylabel(row_label, fontsize=8, rotation=0, ha="right", va="center", labelpad=6)
        for ax in axes:
            blank(ax)
        for ax, (model, method, _) in zip(axes[1:], MAIN_MAPS):
            stored, index = self.maps[model]
            big = draw_map(ax, view, stored[method][index[image]].astype(np.float32))
            draw_annotation(ax, rectangles, smoke)
            entry = self.scored(image, model, method)
            text = f"p(fire) {entry.probability:.2f}"
            if entry.empty_map == 1:
                text += ", empty map"
            elif entry.has_region == 1:
                text += ", peak inside" if entry.peak_in_region == 1 else ", peak outside"
                here = bool(region[np.unravel_index(np.argmax(big), big.shape)])
                if here != bool(entry.peak_in_region):
                    self.geometry_mismatches += 1
            ax.set_xlabel(text, fontsize=6.8, color=INK_2, labelpad=2)

    def figure(self, rows, path):
        """rows: list of (image, row label)."""
        fig, axes = plt.subplots(len(rows), 1 + len(MAIN_MAPS), figsize=(7.6, 1.75 * len(rows) + 0.6))
        axes = np.atleast_2d(axes)
        titles = ["Test view and annotation"] + [label for _, _, label in MAIN_MAPS]
        for ax, title in zip(axes[0], titles):
            ax.set_title(title, fontsize=8.5)
        for axes_row, (image, label) in zip(axes, rows):
            self.draw_row(axes_row, image, label)
        handles = [Patch(facecolor="none", edgecolor=ORANGE, lw=1.4, label="annotated fire or smoke"),
                   Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK,
                          markersize=6, label="map peak (inside or outside the annotation)")]
        fig.legend(handles=handles, loc="lower left", ncol=2, bbox_to_anchor=(0.02, -0.01), fontsize=8)
        fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.6, w_pad=0.3)
        bar = fig.add_axes([0.62, 0.012, 0.3, 0.012])
        fig.colorbar(plt.cm.ScalarMappable(cmap=MAP_COLORS), cax=bar, orientation="horizontal")
        bar.set_xticks([0, 1])
        bar.set_xticklabels(["0", "map maximum"])
        bar.tick_params(labelsize=7, length=0)
        bar.set_title("map value (seed-42 models)", fontsize=7, color=INK_2)
        fig.savefig(path, dpi=200)
        plt.close(fig)


def pick(rng, candidates):
    candidates = sorted(candidates)
    return candidates[rng.integers(len(candidates))] if candidates else None


def cropped_out_examples(examples, outcomes, rng, path):
    """Full image with the boxes and the center square the models see, then the test view."""
    chosen = [(test, pick(rng, outcomes[(outcomes.test_dataset == test) & (outcomes.label == 1)
                                        & (outcomes.has_region == 0)].index)) for test in CROP_EXAMPLE_SETS]
    fig, axes = plt.subplots(2, len(chosen), figsize=(7.6, 4.6),
                             gridspec_kw={"height_ratios": [1, 1]})
    for c, (test, image) in enumerate(chosen):
        view, full, g = test_view(examples.data / image)
        axes[0, c].imshow(full)
        for b in examples.boxes.get(image, []):
            axes[0, c].add_patch(Rectangle((b["x0"], b["y0"]), b["x1"] - b["x0"], b["y1"] - b["y0"],
                                           fill=False, edgecolor=ORANGE, lw=1.4))
        side_x, side_y = SIZE / g["sx"], SIZE / g["sy"]
        axes[0, c].add_patch(Rectangle((g["left"] / g["sx"], g["top"] / g["sy"]), side_x, side_y,
                                       fill=False, edgecolor="white", lw=2.2))
        axes[0, c].add_patch(Rectangle((g["left"] / g["sx"], g["top"] / g["sy"]), side_x, side_y,
                                       fill=False, edgecolor=INK, lw=0.8))
        axes[0, c].set_title(SET_NAMES[test].splitlines()[0], fontsize=8.5)
        axes[1, c].imshow(view)
        outcome_text = ", ".join(f"{MODEL_NAMES[m]} {outcomes.loc[image, m]}" for m in ["densenet", "hybrid", "vit"])
        axes[1, c].set_xlabel(outcome_text.replace("Final hybrid", "hybrid"), fontsize=6.5, color=INK_2)
        for ax in axes[:, c]:
            blank(ax)
    axes[0, 0].set_ylabel("full image", fontsize=8)
    axes[1, 0].set_ylabel("test view (224 x 224)", fontsize=8)
    handles = [Patch(facecolor="none", edgecolor=ORANGE, lw=1.4, label="annotated fire or smoke"),
               Patch(facecolor="none", edgecolor=INK, lw=1.2, label="part of the image in the test view")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01), fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return chosen


def main():
    options = read_options()
    out = Path(options.out or Path(options.results) / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    scores, deletion, folders = read_runs(options.results)
    print(f"Read {len(folders)} runs: {len(scores):,} score rows, {len(deletion):,} deletion rows")

    per_seed = pointing_energy(scores)
    summary = summary_over_seeds(per_seed)
    hm = hits_misses(scores)
    dele = deletion_table(deletion)
    crop = cropped_out(scores)
    s2 = s2_peak_classes(scores)
    write_csv(per_seed, out / "pointing_energy.csv")
    write_csv(summary, out / "pointing_energy_summary.csv")
    write_csv(hm, out / "hits_misses.csv")
    write_csv(dele, out / "deletion.csv")
    write_csv(crop, out / "cropped_out.csv")
    write_csv(s2, out / "s2_peak_classes.csv")

    dumbbell_figure(per_seed, MAPS, "pointing", "centre_baseline",
                    "Share of found fire images whose map peak lies on the annotated fire or smoke",
                    "map (mean of three seeds)", "image center (baseline)", out / "fig_pointing")
    dumbbell_figure(per_seed, MAPS, "energy_share", "area_share",
                    "Share of the map's total inside the annotated fire or smoke",
                    "map (mean of three seeds)", "flat map = area of the annotation (baseline)",
                    out / "fig_energy")
    dumbbell_figure(hm, MAIN_MAPS, "pointing", None,
                    "Share of fire images whose map peak lies on the annotated fire or smoke",
                    "found (TP)", None, out / "fig_hits_misses", second="FN", second_label="missed (FN)")
    deletion_figure(dele, out / "fig_deletion")
    counts = {}
    for test in CROP_EXAMPLE_SETS:
        part = crop[(crop.model == "densenet") & (crop.seed == 42) & (crop.test_dataset == test)]
        counts[test] = (int(part[part.fire_in_view == 0].images.sum()), int(part.images.sum()))
    cropped_out_figure(crop, counts, out / "fig_cropped_out")

    examples = Examples(scores, folders, options.data, options.annotations)
    outcomes = examples.outcome_table()
    rng = np.random.default_rng(EXAMPLE_SEED)
    models = list(MODEL_NAMES)
    all_found = outcomes[(outcomes[models] == "TP").all(axis=1) & (outcomes.has_region == 1)]
    hit_rows = []
    for test in TEST_SETS:
        image = pick(rng, all_found[all_found.test_dataset == test].index)
        hit_rows.append((image, f"{test}\nall found"))
    examples.figure(hit_rows, out / "examples_hits.png")

    error_rows = []
    for kind, test in ERROR_EXAMPLES:
        same = outcomes[(outcomes[models] == kind).all(axis=1) & (outcomes.test_dataset == test)]
        if kind == "FN":
            same = same[same.has_region == 1]
        image = pick(rng, same.index)
        if image is None:
            print(f"  no image that all three models got as {kind} in {test}; row left out")
            continue
        error_rows.append((image, f"{test}\nall {'missed' if kind == 'FN' else 'false alarm'}"))
    examples.figure(error_rows, out / "examples_errors.png")
    crop_rows = cropped_out_examples(examples, outcomes, rng, out / "examples_cropped_out.png")

    print("\nPointing game on found fire images (mean of 3 seeds; center baseline in brackets):")
    for model, method, label in MAPS:
        line = []
        for test in TEST_SETS:
            row = summary[(summary.model == model) & (summary["map"] == method) & (summary.test_dataset == test)].iloc[0]
            line.append(f"{test} {row.pointing:.2f} ({row.centre_baseline:.2f})")
        print(f"  {label:32s} " + "  ".join(line))
    print("\nDeletion, 10% removed, images called fire: drop own map vs control (mean of 3 seeds):")
    ten = dele[dele.share == 0.1].groupby(["model", "map", "group"])[["drop_own", "drop_control"]].mean()
    for model, method, label in MAIN_MAPS:
        parts = [f"{g} {ten.loc[(model, method, g)].drop_own:.2f} vs {ten.loc[(model, method, g)].drop_control:.2f}"
                 for g in ("R4", "new")]
        print(f"  {label:20s} " + "   ".join(parts))
    print("\nFire images missed (mean of 3 seeds): fire in view vs cropped out")
    miss = crop.groupby(["model", "test_dataset", "fire_in_view"]).missed.mean()
    for model in ["densenet", "hybrid", "vit"]:
        parts = [f"{t} {miss.loc[(model, t, 1)]:.2f} vs {miss.loc[(model, t, 0)]:.2f}" for t in CROP_EXAMPLE_SETS]
        print(f"  {MODEL_NAMES[model]:14s} " + "   ".join(parts))
    print("\nExample images:", ", ".join(image.split("/")[-1] for image, _ in hit_rows + error_rows),
          "| cropped out:", ", ".join(image.split("/")[-1] for _, image in crop_rows))
    print(f"Peak checks that disagree with gradcam_scores.csv: {examples.geometry_mismatches}")
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
