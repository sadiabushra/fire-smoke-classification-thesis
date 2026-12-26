"""Weight of large near-duplicate clusters (one camera, many frames) in the R4 parts and test sets.

Gives, for every test set and the R4 validation part, the two largest clusters
and the share of images in clusters of 50 or more; lists the largest clusters
of the R4 validation and test parts; and, for the nine kept R4 models, the false
alarm rate inside the largest no-fire test cluster and the R4 test macro-F1 with
and without the two largest test clusters. Draws a contact sheet of random
frames from those clusters. Writes r4_cluster_sets.csv, r4_cluster_models.csv
and figures/r4_large_clusters.jpg. CPU only.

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
    print(f"\nWritten: {results / 'r4_cluster_sets.csv'}, {results / 'r4_cluster_models.csv'}, "
          f"{results / 'figures' / 'r4_large_clusters.jpg'}")


if __name__ == "__main__":
    main()
