"""Weight of large near-duplicate clusters (one camera, many frames) in the R4 parts and test sets.

Gives, for every test set and the R4 validation part, the two largest clusters
and the share of images in clusters of 50 or more; lists the largest clusters
of the R4 validation and test parts; and, for the nine kept R4 models, the false
alarm rate inside the largest no-fire test cluster and the R4 test macro-F1 with
and without the two largest test clusters. Does the same for R3: its clusters of
50 or more with their classes and accuracy range over the nine models, and the
R3 macro-F1 and cross-dataset mean with and without those clusters. Draws a
contact sheet of random frames from the largest clusters of each set. Writes
r4_cluster_sets.csv, r4_cluster_models.csv, r3_clusters.csv,
r3_cluster_models.csv, figures/r4_large_clusters.jpg and
figures/r3_large_clusters.jpg. CPU only.

Usage:
    python 04_experiments/src/check_r4_clusters.py [--splits SPLITS_CSV] [--data UPLOAD_FOLDER] [--results RESULTS_FOLDER]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.metrics import f1_score

SEEDS = [42, 1, 2]
SETS = ["R4", "R1", "R2", "R3", "S1", "S2", "S3", "ALT_WILDFIRE"]
TRAINING_SETS = ["R1", "R2", "R3", "R4"]
MODELS = {"hybrid": "within_R4_hybrid-densenet121-concat_finetuned_seed{seed}_mixstyle",
          "vit": "within_R4_vit_b16_finetuned_seed{seed}",
          "densenet": "within_R4_densenet121_finetuned_seed{seed}"}
BIG = 50
SHEET_SEED = 0
FRAMES_PER_ROW = 6


def read_options():
    parser = argparse.ArgumentParser(description="Large near-duplicate clusters in the R4 parts and test sets.")
    parser.add_argument("--splits", default="03_datasets/processed/splits/within_dataset.csv")
    parser.add_argument("--data", default="03_datasets/processed/upload")
    parser.add_argument("--results", default="04_experiments/results_rerun")
    return parser.parse_args()


def set_rows(splits, name):
    """The images of one test set as the R4 models were tested on it."""
    rows = splits[splits.dataset == name]
    return rows[rows.split == "test"] if name in TRAINING_SETS else rows


def cluster_shares(splits):
    rows = []
    parts = [(name, set_rows(splits, name)) for name in SETS]
    parts.append(("R4 validation", splits[(splits.dataset == "R4") & (splits.split == "val")]))
    for name, part in parts:
        sizes = part.groupby("cluster_id").size().sort_values(ascending=False)
        rows.append({"set": name, "images": len(part), "clusters": len(sizes),
                     "largest": int(sizes.iloc[0]), "largest_share": sizes.iloc[0] / len(part),
                     "second": int(sizes.iloc[1]), "second_share": sizes.iloc[1] / len(part),
                     f"share_in_clusters_{BIG}_plus": sizes[sizes >= BIG].sum() / len(part)})
    return pd.DataFrame(rows)


def largest_clusters(splits, split, n=3):
    part = splits[(splits.dataset == "R4") & (splits.split == split)]
    table = part.groupby("cluster_id").agg(images=("rel_path", "size"),
                                           classes=("l4", lambda x: x.value_counts().to_dict()))
    return table.sort_values("images", ascending=False).head(n)


def model_table(splits, results, no_fire_cluster, big_clusters):
    cluster_of = splits[["image", "cluster_id"]]
    rows = []
    for model, pattern in MODELS.items():
        for seed in SEEDS:
            p = pd.read_csv(Path(results) / pattern.format(seed=seed) / "predictions.csv")
            p = p[p.test_dataset == "R4"].merge(cluster_of, on="image")
            said_fire = (p.fire_probability >= 0.5).astype(int)
            no_fire = p.label == 0
            inside = p.cluster_id == no_fire_cluster
            keep = ~p.cluster_id.isin(big_clusters)
            rows.append({"model": model, "seed": seed, "images": len(p),
                         "false_alarms_in_big_no_fire_cluster": int(said_fire[no_fire & inside].sum()),
                         "false_alarm_rate_in_cluster": said_fire[no_fire & inside].mean(),
                         "false_alarm_rate_other_no_fire": said_fire[no_fire & ~inside].mean(),
                         "macro_f1_all": f1_score(p.label, said_fire, average="macro"),
                         "images_without_big_clusters": int(keep.sum()),
                         "macro_f1_without_big_clusters": f1_score(p.label[keep], said_fire[keep], average="macro")})
    return pd.DataFrame(rows)


def r3_tables(splits, results):
    """Large R3 test clusters and the R3 / cross-dataset scores of the nine runs with and without them."""
    r3 = set_rows(splits, "R3")
    sizes = r3.groupby("cluster_id").size().sort_values(ascending=False)
    big = list(sizes[sizes >= BIG].index)
    cluster_of = splits[["image", "cluster_id"]]
    accuracy = {c: [] for c in big}
    rows = []
    for model, pattern in MODELS.items():
        for seed in SEEDS:
            folder = Path(results) / pattern.format(seed=seed)
            p = pd.read_csv(folder / "predictions.csv")
            p = p[p.test_dataset == "R3"].merge(cluster_of, on="image")
            said_fire = (p.fire_probability >= 0.5).astype(int)
            for c in big:
                inside = p.cluster_id == c
                accuracy[c].append((said_fire[inside] == p.label[inside]).mean())
            top2 = ~p.cluster_id.isin(big[:2])
            small = ~p.cluster_id.isin(big)
            r3_all = f1_score(p.label, said_fire, average="macro")
            r3_small = f1_score(p.label[small], said_fire[small], average="macro")
            stored = pd.read_json(folder / "test_metrics.json", typ="series")["test"]
            others = [stored[name]["macro_f1"] for name in SETS if name not in ("R4", "R3")]
            rows.append({"model": model, "seed": seed, "images": len(p),
                         "r3_macro_f1_all": r3_all,
                         "r3_macro_f1_without_two_largest": f1_score(p.label[top2], said_fire[top2], average="macro"),
                         "images_in_small_clusters": int(small.sum()),
                         "r3_macro_f1_without_large_clusters": r3_small,
                         "cross_mean_all": np.mean(others + [r3_all]),
                         "cross_mean_r3_without_large_clusters": np.mean(others + [r3_small])})
    clusters = pd.DataFrame([{"cluster_id": c, "images": int(sizes[c]), "share": sizes[c] / len(r3),
                              "classes": r3[r3.cluster_id == c].l4.value_counts().to_dict(),
                              "accuracy_lowest_run": min(accuracy[c]), "accuracy_highest_run": max(accuracy[c])}
                             for c in big])
    return clusters, pd.DataFrame(rows), r3


def contact_sheet(splits, data, rows, path):
    """rows: list of (label, image paths)."""
    rng = np.random.default_rng(SHEET_SEED)
    w, h = 200, 150
    sheet = Image.new("RGB", (w * FRAMES_PER_ROW + 190, h * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (label, images) in enumerate(rows):
        draw.text((6, i * h + h // 2 - 12), label, fill="black")
        for j, image in enumerate(rng.choice(sorted(images), size=FRAMES_PER_ROW, replace=False)):
            frame = Image.open(Path(data) / image).convert("RGB").resize((w - 4, h - 4))
            sheet.paste(frame, (190 + j * w, i * h))
    sheet.save(path, quality=88)


def main():
    options = read_options()
    results = Path(options.results)
    (results / "figures").mkdir(parents=True, exist_ok=True)
    splits = pd.read_csv(options.splits)
    splits["image"] = "images/" + splits.rel_path

    shares = cluster_shares(splits)
    shares.round(4).to_csv(results / "r4_cluster_sets.csv", index=False)
    print("Share of each set in its largest clusters:")
    for r in shares.itertuples():
        print(f"  {r.set:13s} {r.images:6d} images  largest {r.largest:5d} ({r.largest_share:.0%})  "
              f"second {r.second:4d} ({r.second_share:.0%})  in clusters >= {BIG}: {r[-1]:.0%}")

    val_big = largest_clusters(splits, "val")
    test_big = largest_clusters(splits, "test")
    print("\nLargest clusters, R4 validation part:\n" + val_big.to_string())
    print("\nLargest clusters, R4 test part:\n" + test_big.to_string())

    big_clusters = list(test_big.index[:2])
    no_fire_cluster = next(c for c in big_clusters if set(test_big.loc[c, "classes"]) == {"none"})
    models = model_table(splits, results, no_fire_cluster, big_clusters)
    models.round(4).to_csv(results / "r4_cluster_models.csv", index=False)
    print(f"\nR4 test part, per seed: false alarms in no-fire cluster {no_fire_cluster} | macro-F1 all | "
          f"without clusters {big_clusters}")
    for r in models.itertuples():
        print(f"  {r.model:8s} seed {r.seed:2d}: {r.false_alarms_in_big_no_fire_cluster:3d} "
              f"({r.false_alarm_rate_in_cluster:.3f}, other no-fire {r.false_alarm_rate_other_no_fire:.3f}) | "
              f"{r.macro_f1_all:.3f} | {r.macro_f1_without_big_clusters:.3f}")
    summary = models.groupby("model")[["macro_f1_all", "macro_f1_without_big_clusters"]].agg(["mean", "min", "max"])
    print("\nMean (lowest, highest seed):")
    for model in MODELS:
        a = summary.loc[model, "macro_f1_all"]
        b = summary.loc[model, "macro_f1_without_big_clusters"]
        print(f"  {model:8s} all {a['mean']:.3f} ({a['min']:.3f}-{a['max']:.3f})   "
              f"without {b['mean']:.3f} ({b['min']:.3f}-{b['max']:.3f})")

    val_cluster = val_big.index[0]
    r4 = splits[splits.dataset == "R4"]
    val_rows = r4[r4.cluster_id == val_cluster]
    sheet_rows = [(f"validation {val_cluster}\nsmoke ({(val_rows.l4 == 'smoke').sum()})",
                   val_rows[val_rows.l4 == "smoke"].image),
                  (f"validation {val_cluster}\nno fire ({(val_rows.l4 == 'none').sum()})",
                   val_rows[val_rows.l4 == "none"].image)]
    for c in big_clusters:
        part = r4[r4.cluster_id == c]
        sheet_rows.append((f"test {c}\n{len(part)} images", part.image))
    contact_sheet(splits, options.data, sheet_rows, results / "figures" / "r4_large_clusters.jpg")

    r3_clusters, r3_models, r3 = r3_tables(splits, results)
    r3_clusters.round(4).to_csv(results / "r3_clusters.csv", index=False)
    r3_models.round(4).to_csv(results / "r3_cluster_models.csv", index=False)
    print(f"\nR3 test part: {len(r3_clusters)} clusters of {BIG}+ images hold "
          f"{r3_clusters.images.sum()} of {len(r3)} images ({r3_clusters.images.sum() / len(r3):.0%})")
    for r in r3_clusters.itertuples():
        print(f"  {r.cluster_id}: {r.images:4d} ({r.share:.0%})  {r.classes}  accuracy of the nine runs "
              f"{r.accuracy_lowest_run:.2f}-{r.accuracy_highest_run:.2f}")
    print("\nR3 macro-F1, mean (lowest-highest seed): all | without the two largest | without all large clusters"
          " ;  cross-dataset mean: all | with R3 without large clusters")
    columns = ["r3_macro_f1_all", "r3_macro_f1_without_two_largest", "r3_macro_f1_without_large_clusters",
               "cross_mean_all", "cross_mean_r3_without_large_clusters"]
    for model in MODELS:
        part = r3_models[r3_models.model == model]
        text = [f"{part[c].mean():.3f} ({part[c].min():.3f}-{part[c].max():.3f})" for c in columns]
        print(f"  {model:8s} {' | '.join(text[:3])} ;  {' | '.join(text[3:])}")
    r3_only = r3.copy()
    sheet_rows = []
    for r in r3_clusters.head(FRAMES_PER_ROW).itertuples():
        part = r3_only[r3_only.cluster_id == r.cluster_id]
        classes = ", ".join(f"{k} {v}" for k, v in r.classes.items())
        sheet_rows.append((f"R3 {r.cluster_id}\n{r.images} images\n{classes}", part.image))
    contact_sheet(splits, options.data, sheet_rows, results / "figures" / "r3_large_clusters.jpg")
    print(f"\nWritten in {results}: r4_cluster_sets.csv, r4_cluster_models.csv, r3_clusters.csv, "
          f"r3_cluster_models.csv, figures/r4_large_clusters.jpg, figures/r3_large_clusters.jpg")


if __name__ == "__main__":
    main()
