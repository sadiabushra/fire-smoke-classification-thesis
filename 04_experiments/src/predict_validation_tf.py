"""Predictions of one trained run on its validation part and again on its own test part.

Builds the model of the run with the training code (same number format and XLA
choice as in training), loads its weights and predicts every image of the
validation part and the own test part, chosen and ordered as in training.
Stops if the validation macro-F1 of the kept epoch is not reproduced or the test
probabilities differ from the run's saved predictions. Reports the macro-F1 of
both parts with and without the clusters of 500 or more images, and the
accuracy, false alarm rate and recall inside each of those clusters. Writes
predictions.csv, check.json and log.txt.

Usage:
    python 04_experiments/src/predict_validation_tf.py --data UPLOAD_FOLDER --run-folder RUN_FOLDER --out OUT_FOLDER [--quick]
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
import keras

import train_tf as base
import train_hybrid_tf as hybrid


VAL_CHECK = 0.005
PREDICTION_CHECK = 0.01

BIG_CLUSTER = 500

QUICK_IMAGES = 24


def read_options():
    parser = argparse.ArgumentParser(description="Predictions of one run on its validation part.")
    parser.add_argument("--data", required=True, help="the unzipped upload folder (has images/ and splits/)")
    parser.add_argument("--run-folder", required=True,
                        help="folder of the run (settings.json, test_metrics.json, predictions.csv, best.weights.h5)")
    parser.add_argument("--out", required=True, help="a folder <run name> is made in here")
    parser.add_argument("--quick", action="store_true", help=f"code test: {QUICK_IMAGES} images per part")
    return parser.parse_args()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_model(settings):
    """The model of the run, built and compiled as in training (same layers, same names)."""
    name = settings["model"]
    if name.startswith("hybrid-"):
        options = SimpleNamespace(image_size=settings["image_size"], cnn=settings["cnn"],
                                  fusion=settings["fusion"], mixstyle=settings["mixstyle"],
                                  freeze=settings["freeze"], branch_dropout=settings["branch_dropout"], model=name)
        model = hybrid.make_hybrid(options)
        jit = False if settings["mixstyle"] else "auto"
    else:
        model = base.make_model(name, settings["image_size"], settings["freeze"])
        jit = "auto"
    model.compile(jit_compile=jit)
    return model


def choose_parts(settings, data, quick):
    """The validation part and the own test part, chosen and ordered as in training."""
    options = SimpleNamespace(dataset=settings["dataset"], quick=False, seed=settings["seed"])
    parts, test_sets = base.choose_images(base.read_rows(data), options)
    chosen = {"val": parts["val"], "test": test_sets[settings["dataset"]]}
    if quick:
        rng = random.Random(0)
        for part, rows in chosen.items():
            keep = sorted(rng.sample(range(len(rows)), QUICK_IMAGES))
            chosen[part] = [rows[i] for i in keep]
    return chosen


def predict(model, rows, settings, data):
    """Fire probabilities in the test view, in batches of the training batch size."""
    options = SimpleNamespace(data=data, model=settings["model"], image_size=settings["image_size"],
                              batch_size=settings["batch_size"], augment=settings["augment"],
                              seed=settings["seed"])
    return base.predict(model, rows, options)


def summary(rows, labels, probs):
    """Macro-F1 of all images and without the big clusters; size, accuracy, false alarms and recall of each big cluster."""
    clusters = np.array([r["cluster"] for r in rows])
    sizes = Counter(clusters.tolist())
    big = [c for c, n in sizes.most_common() if n >= BIG_CLUSTER]
    keep = ~np.isin(clusters, big)
    result = {"images": len(rows), "macro_f1": base.scores(labels, probs)["macro_f1"],
              "images_without_big_clusters": int(keep.sum()),
              "macro_f1_without_big_clusters": base.scores(labels[keep], probs[keep])["macro_f1"] if keep.any() else None,
              "big_clusters": []}
    for c in big:
        inside = clusters == c
        said_fire = probs[inside] >= 0.5
        truth = labels[inside] == 1
        result["big_clusters"].append({
            "cluster": c, "images": int(inside.sum()), "fire_images": int(truth.sum()),
            "accuracy": float(np.mean(said_fire == truth)),
            "false_alarm_rate": float(np.mean(said_fire[~truth])) if (~truth).any() else None,
            "recall": float(np.mean(said_fire[truth])) if truth.any() else None})
    return result


def rate(value):
    return "n/a" if value is None else f"{value:.3f}"


def main():
    options = read_options()
    run_folder = Path(options.run_folder)
    with open(run_folder / "settings.json", encoding="utf-8") as f:
        settings = json.load(f)
    if settings.get("synthetic"):
        sys.exit("Runs with synthetic images are not supported (their test part is not the plain one).")

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    policy = "mixed_float16" if settings["mixed_precision"] and gpus else "float32"
    keras.mixed_precision.set_global_policy(policy)

    out_folder = Path(options.out) / (run_folder.name + ("_QUICK" if options.quick else ""))
    out_folder.mkdir(parents=True, exist_ok=True)
    log = base.Log(out_folder / "log.txt")
    start = time.time()
    log(f"Validation predictions of {run_folder.name} ({settings['model']}), {policy}, "
        f"TensorFlow {tf.__version__}, Keras {keras.__version__}")

    model = build_model(settings)
    weights_file = run_folder / "best.weights.h5"
    if weights_file.exists():
        model.load_weights(weights_file)
        log(f"  weights loaded from {weights_file}")
    elif options.quick:
        log("  no best.weights.h5: CODE TEST ONLY (untrained output layer), the checks are not applied")
    else:
        sys.exit(f"No weights in {run_folder}")

    parts = choose_parts(settings, options.data, options.quick)
    labels, probs = {}, {}
    for part, rows in parts.items():
        labels[part], probs[part] = predict(model, rows, settings, options.data)
        log(f"  {part}: {len(rows)} images ({int(labels[part].sum())} fire_or_smoke), "
            f"{(time.time() - start) / 60:.1f} min")

    with open(run_folder / "test_metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    val_f1 = base.scores(labels["val"], probs["val"])["macro_f1"]
    saved_f1 = metrics["best_val_macro_f1"]
    log(f"  check 1: validation macro-F1 {val_f1:.5f}, saved for the kept epoch {metrics['best_epoch']}: {saved_f1:.5f}")
    if options.quick:
        log("           (not applied with --quick: only part of the validation images)")
    elif abs(val_f1 - saved_f1) > VAL_CHECK:
        sys.exit("Check 1 failed: the validation macro-F1 of the kept epoch is not reproduced.")

    saved = {r["image"]: float(r["fire_probability"]) for r in read_csv(run_folder / "predictions.csv")
             if r["test_dataset"] == settings["dataset"]}
    missing = [r["image"] for r in parts["test"] if r["image"] not in saved]
    if missing:
        sys.exit(f"{len(missing)} test images are not in predictions.csv, e.g. {missing[0]}")
    saved_test = np.array([saved[r["image"]] for r in parts["test"]])
    difference = np.abs(probs["test"] - saved_test)
    flips = int(np.sum((probs["test"] >= 0.5) != (saved_test >= 0.5)))
    log(f"  check 2: test vs saved predictions, mean difference {difference.mean():.5f}, "
        f"largest {difference.max():.5f}, {flips} images change side of 0.5")
    if weights_file.exists() and difference.mean() > PREDICTION_CHECK:
        sys.exit("Check 2 failed: these are not the weights that made predictions.csv.")

    with open(out_folder / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["part", "image", "cluster", "label", "fire_probability"])
        for part, rows in parts.items():
            for row, prob in zip(rows, probs[part]):
                writer.writerow([part, row["image"], row["cluster"], row["label"], float(prob)])

    summaries = {part: summary(parts[part], labels[part], probs[part]) for part in parts}
    for part, s in summaries.items():
        log(f"  {part}: macro-F1 {s['macro_f1']:.4f} ({s['images']} images), without clusters of "
            f"{BIG_CLUSTER}+ images {rate(s['macro_f1_without_big_clusters'])} ({s['images_without_big_clusters']} images)")
        for c in s["big_clusters"]:
            log(f"    cluster {c['cluster']}: {c['images']} images ({c['fire_images']} fire_or_smoke), "
                f"accuracy {c['accuracy']:.3f}, false alarm rate {rate(c['false_alarm_rate'])}, "
                f"recall {rate(c['recall'])}")

    check = {"run": run_folder.name, "model": settings["model"], "policy": policy,
             "images": {part: len(rows) for part, rows in parts.items()},
             "weights_loaded": weights_file.exists(), "quick": options.quick,
             "val_macro_f1": val_f1, "saved_best_val_macro_f1": saved_f1, "best_epoch": metrics["best_epoch"],
             "test_check_mean_difference": float(difference.mean()),
             "test_check_max_difference": float(difference.max()), "test_flips": flips,
             "big_cluster_size": BIG_CLUSTER, "summary": summaries,
             "minutes": round((time.time() - start) / 60, 1),
             "tensorflow": tf.__version__, "keras": keras.__version__}
    base.write_json(out_folder / "check.json", check)
    log(f"Done in {(time.time() - start) / 60:.1f} min. Results in {out_folder}")


if __name__ == "__main__":
    main()
