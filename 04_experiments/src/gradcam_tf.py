"""Grad-CAM maps of one trained run, scored against the fire and smoke annotations (RQ4).

Builds the model of the run with the training code and loads its weights, then
computes Grad-CAM and Grad-CAM++ on the last DenseNet-121 feature map and
Grad-CAM on the tokens entering the last ViT-B/16 block, always for the fire
class (log-odds). Scores every annotated test image of R4, R2, R3, S3 and S2
(pointing game, energy share, area share, centre baseline) and runs a deletion
check on a fixed sample. Stops if the step-by-step model or the probabilities
differ from the run's saved predictions. Writes gradcam_scores.csv,
deletion.csv, maps.npz, check.json and log.txt.

Usage:
    python 04_experiments/src/gradcam_tf.py --data UPLOAD_FOLDER --annotations ANNOTATIONS_FOLDER --run-folder RUN_FOLDER --out OUT_FOLDER [--quick]
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
import keras
from PIL import Image

import train_tf as base
import train_hybrid_tf as hybrid


SIZE = 224
TEST_SETS = ["R4", "R2", "R3", "S3", "S2"]
BATCH = 32

STEP_CHECK = 1e-4
PREDICTION_CHECK = 0.01

DELETION_SHARES = [0.05, 0.10, 0.20]
DELETION_PER_SET = 500
DELETION_SEED = 0

UPSAMPLE_CHUNK = 256

QUICK_PER_SET = 6

MASK_CLASSES = ["unknown", "smoke", "clouds_fog", "sun", "sky", "sea", "distant_landscape",
                "rocks", "distant_vegetation", "close_vegetation", "low_vegetation", "buildings"]
SMOKE_CLASS = 1


def read_options():
    parser = argparse.ArgumentParser(description="Grad-CAM maps of one run, scored against the annotations.")
    parser.add_argument("--data", required=True, help="the unzipped upload folder (has images/ and splits/)")
    parser.add_argument("--annotations", required=True, help="folder with images.csv, boxes.csv and masks/")
    parser.add_argument("--run-folder", required=True, help="folder of the run (settings.json, predictions.csv, best.weights.h5)")
    parser.add_argument("--out", required=True, help="a folder <run name> is made in here")
    parser.add_argument("--batch-size", type=int, default=BATCH)
    parser.add_argument("--quick", action="store_true", help=f"code test: {QUICK_PER_SET} images per test set")
    return parser.parse_args()


def build_model(settings):
    """The model of the run, built with the training code (same layers, same names)."""
    name = settings["model"]
    if name.startswith("hybrid-"):
        if settings["fusion"] != "concat" or settings["cnn"] != "densenet121":
            sys.exit("Only the kept hybrid (DenseNet-121 + ViT-B/16, concat) is supported.")
        options = SimpleNamespace(image_size=SIZE, cnn=settings["cnn"], fusion=settings["fusion"],
                                  mixstyle=settings["mixstyle"], freeze=settings["freeze"],
                                  branch_dropout=settings["branch_dropout"], model=name)
        return hybrid.make_hybrid(options)
    if name not in ("densenet121", "vit_b16"):
        sys.exit(f"Model {name} is not supported (only densenet121, vit_b16 and the hybrid).")
    return base.make_model(name, SIZE, settings["freeze"])


def find_parts(model):
    """The pieces of the model needed to run it step by step."""
    parts = {"head": model.get_layer("fire_output")}
    nested = [layer for layer in model.layers if isinstance(layer, keras.Model)]
    for sub in nested:
        if any(layer.name == "vit_encoder" for layer in sub.layers):
            parts["vit"] = sub
        elif len(sub.output.shape) == 4:
            parts["cnn"] = sub
        else:
            parts["cnn"] = keras.Model(sub.input, sub.get_layer("relu").output)
    for layer in model.layers:
        if isinstance(layer, keras.layers.Rescaling):
            parts["rescale"] = layer
        if isinstance(layer, keras.layers.Normalization):
            parts["normalize"] = layer
    return parts


def vit_steps(vit, images):
    """ViT-B/16 block by block."""
    embed = vit.get_layer("vit_patching_and_embedding")
    encoder = vit.get_layer("vit_encoder")
    x = embed(images)
    for block in encoder.encoder_layers[:-1]:
        x = block(x)
    last = encoder.encoder_layers[-1]
    normed = last.layer_norm_1(x)
    x = last.mha(normed, normed) + x
    x = x + last.mlp(last.layer_norm_2(x))
    x = encoder.layer_norm(x)
    return normed, x[:, 0, :]


def forward(parts, images):
    """Returns ({"cnn" and/or "vit": activations to explain}, fire log-odds) for model-ready images."""
    activations, pooled = {}, []
    if "cnn" in parts:
        x = images
        if "normalize" in parts:
            x = parts["normalize"](parts["rescale"](images))
        feature_map = parts["cnn"](x, training=False)
        activations["cnn"] = feature_map
        pooled.append(tf.reduce_mean(feature_map, axis=[1, 2]))
    if "vit" in parts:
        tokens, class_token = vit_steps(parts["vit"], images)
        activations["vit"] = tokens
        pooled.append(class_token)
    features = tf.concat(pooled, axis=1)
    logits = tf.matmul(features, parts["head"].kernel) + parts["head"].bias
    return activations, logits[:, 1] - logits[:, 0]


def gradcam(acts, grads):
    """Selvaraju et al.: channel weight = mean gradient; map = ReLU(weighted sum of the channels)."""
    weights = tf.reduce_mean(grads, axis=[1, 2])
    return tf.nn.relu(tf.einsum("bhwc,bc->bhw", acts, weights))


def gradcam_pp(acts, grads):
    """Chattopadhay et al.: per-position weights from the 2nd and 3rd powers of the gradient."""
    g2 = grads ** 2
    g3 = grads ** 3
    total = tf.reduce_sum(acts, axis=[1, 2], keepdims=True)
    alpha = g2 / (2 * g2 + total * g3 + 1e-7)
    alpha = tf.where(grads != 0, alpha, tf.zeros_like(alpha))
    weights = tf.reduce_sum(alpha * tf.nn.relu(grads), axis=[1, 2])
    return tf.nn.relu(tf.einsum("bhwc,bc->bhw", acts, weights))


def make_explainer(parts):
    """A fast (graph) function: model-ready images -> ({map name: small maps}, fire probability)."""

    @tf.function(reduce_retracing=True)
    def explain(images):
        with tf.GradientTape() as tape:
            activations, score = forward(parts, images)
        grads = tape.gradient(score, activations)
        maps = {}
        if "cnn" in activations:
            maps["cnn_gradcam"] = gradcam(activations["cnn"], grads["cnn"])
            maps["cnn_gradcampp"] = gradcam_pp(activations["cnn"], grads["cnn"])
        if "vit" in activations:
            channels = activations["vit"].shape[-1]
            grid = int(round(math.sqrt(activations["vit"].shape[1] - 1)))
            acts = tf.reshape(activations["vit"][:, 1:, :], [-1, grid, grid, channels])
            grads_grid = tf.reshape(grads["vit"][:, 1:, :], [-1, grid, grid, channels])
            maps["vit_gradcam"] = gradcam(acts, grads_grid)
        return maps, tf.sigmoid(score)

    return explain


def normalise(small):
    """Each map divided by its maximum (0-1)."""
    peak = small.reshape(len(small), -1).max(axis=1)
    safe = np.where(peak > 0, peak, 1.0)
    return small / safe[:, None, None], peak


def upsample(small):
    """Small maps (n, h, w) -> (n, 224, 224), bilinear."""
    return tf.image.resize(small[..., None].astype(np.float32), (SIZE, SIZE), method="bilinear")[..., 0].numpy()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def choose_images(run_folder, annotations, quick):
    """The run's test images of the annotated test sets that have a usable annotation row."""
    notes = {r["image"]: r for r in read_csv(Path(annotations) / "images.csv")}
    boxes = {}
    for b in read_csv(Path(annotations) / "boxes.csv"):
        boxes.setdefault(b["image"], []).append(b)

    chosen = []
    for p in read_csv(Path(run_folder) / "predictions.csv"):
        if p["test_dataset"] not in TEST_SETS:
            continue
        note = notes.get(p["image"])
        if note is None or note["status"] != "ok":
            continue
        label = int(p["label"])
        if label != (note["l2"] == "fire_or_smoke"):
            sys.exit(f"Label of {p['image']} differs between predictions.csv and images.csv")
        chosen.append({"test_dataset": p["test_dataset"], "image": p["image"], "label": label,
                       "saved_probability": float(p["fire_probability"]),
                       "width": int(note["width"]), "height": int(note["height"]),
                       "mask": note["mask"], "boxes": boxes.get(p["image"], [])})
    if quick:
        few = []
        for name in TEST_SETS:
            for label in (1, 0):
                few += [r for r in chosen if r["test_dataset"] == name and r["label"] == label][:QUICK_PER_SET // 2]
        chosen = few
    return chosen


def view_geometry(width, height):
    """Scale and crop of the test view (train_tf.eval_view): short side to 224, then the centre square."""
    factor = SIZE / min(width, height)
    new_w, new_h = math.ceil(width * factor), math.ceil(height * factor)
    return {"sx": new_w / width, "sy": new_h / height, "new_w": new_w, "new_h": new_h,
            "left": (new_w - SIZE) // 2, "top": (new_h - SIZE) // 2}


def regions(row, annotations):
    """Ground truth in the 224 x 224 view: (fire mask, smoke mask, S2 class map or None)."""
    g = view_geometry(row["width"], row["height"])
    fire = np.zeros((SIZE, SIZE), bool)
    smoke = np.zeros((SIZE, SIZE), bool)
    classes = None
    if row["mask"]:
        mask = Image.open(Path(annotations) / row["mask"]).resize((g["new_w"], g["new_h"]), Image.NEAREST)
        classes = np.array(mask)[g["top"]:g["top"] + SIZE, g["left"]:g["left"] + SIZE]
        smoke = classes == SMOKE_CLASS
    for b in row["boxes"]:
        c0 = max(0, math.floor(float(b["x0"]) * g["sx"] - g["left"]))
        c1 = min(SIZE, math.ceil(float(b["x1"]) * g["sx"] - g["left"]))
        r0 = max(0, math.floor(float(b["y0"]) * g["sy"] - g["top"]))
        r1 = min(SIZE, math.ceil(float(b["y1"]) * g["sy"] - g["top"]))
        if c1 > c0 and r1 > r0:
            (fire if b["kind"] == "fire" else smoke)[r0:r1, c0:c1] = True
    return fire, smoke, classes


def image_batches(rows, data, batch_size):
    """Batches of images in the test view, pixels 0-255 (scaled for the model later)."""
    paths = [str(Path(data) / r["image"]) for r in rows]
    dataset = tf.data.Dataset.from_tensor_slices(paths)
    dataset = dataset.map(lambda p: base.eval_view(base.load_image(p), SIZE), num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def outcome(label, probability):
    """TP = fire found, FN = missed fire, TN = correct no-fire, FP = false alarm (threshold 0.5)."""
    said_fire = probability >= 0.5
    if label == 1:
        return "TP" if said_fire else "FN"
    return "FP" if said_fire else "TN"


def score_row(row, method, small_max, big, fire, smoke, classes):
    """One row of gradcam_scores.csv."""
    region = fire | smoke
    empty = small_max <= 0
    peak = np.unravel_index(np.argmax(big), big.shape)
    entry = {"test_dataset": row["test_dataset"], "image": row["image"], "label": row["label"],
             "saved_probability": row["saved_probability"], "probability": round(row["probability"], 5),
             "outcome": outcome(row["label"], row["saved_probability"]), "method": method,
             "map_max": round(float(small_max), 6), "empty_map": int(empty),
             "annotation": "mask" if row["mask"] else ("boxes" if row["boxes"] else ""),
             "has_region": int(region.any()), "area_share": "", "centre_in_region": "",
             "peak_in_region": "", "peak_in_fire": "", "peak_in_smoke": "", "energy_in_region": "",
             "peak_mask_class": ""}
    if classes is not None and not empty:
        entry["peak_mask_class"] = MASK_CLASSES[int(classes[peak])] if classes[peak] < len(MASK_CLASSES) else "other"
    if region.any():
        entry["area_share"] = round(float(region.mean()), 5)
        entry["centre_in_region"] = int(region[SIZE // 2, SIZE // 2])
        if not empty:
            entry["peak_in_region"] = int(region[peak])
            entry["peak_in_fire"] = int(fire[peak])
            entry["peak_in_smoke"] = int(smoke[peak])
            entry["energy_in_region"] = round(float(big[region].sum() / big.sum()), 5)
    return entry


def deletion_sample(rows, quick):
    """Up to DELETION_PER_SET images per test set, drawn with a fixed seed (same images for every R4 model)."""
    rng = np.random.default_rng(DELETION_SEED)
    sample = []
    for name in TEST_SETS:
        index = sorted((i for i, r in enumerate(rows) if r["test_dataset"] == name), key=lambda i: rows[i]["image"])
        size = len(index) if quick else min(DELETION_PER_SET, len(index))
        picked = sorted(rng.choice(index, size=size, replace=False).tolist()) if index else []
        sample += list(zip(picked, picked[1:] + picked[:1]))
    return sample


def remove_top(images, big, share, tie_noise):
    """Set the top `share` of each map's pixels to the image's mean colour."""
    k = int(round(share * SIZE * SIZE))
    flat = (big + tie_noise).reshape(len(big), -1)
    threshold = np.partition(flat, -k, axis=1)[:, -k][:, None]
    removed = (flat >= threshold).reshape(len(big), SIZE, SIZE, 1).astype(np.float32)
    mean_colour = images.mean(axis=(1, 2), keepdims=True)
    return images * (1 - removed) + mean_colour * removed


def main():
    options = read_options()
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    keras.mixed_precision.set_global_policy("float32")

    run_folder = Path(options.run_folder)
    with open(run_folder / "settings.json", encoding="utf-8") as f:
        settings = json.load(f)
    out_folder = Path(options.out) / (run_folder.name + ("_QUICK" if options.quick else ""))
    out_folder.mkdir(parents=True, exist_ok=True)
    log = base.Log(out_folder / "log.txt")
    start = time.time()
    log(f"Grad-CAM of {run_folder.name} ({settings['model']}), TensorFlow {tf.__version__}, Keras {keras.__version__}")

    model = build_model(settings)
    weights_file = run_folder / "best.weights.h5"
    if weights_file.exists():
        model.load_weights(weights_file)
        log(f"  weights loaded from {weights_file}")
    elif options.quick:
        log("  no best.weights.h5: CODE TEST ONLY (untrained output layer), the prediction check is skipped")
    else:
        sys.exit(f"No weights in {run_folder}")
    parts = find_parts(model)
    explain = make_explainer(parts)
    scale = base.scale_for_model(settings["model"])
    whole_model = tf.function(lambda x: model(x, training=False)[:, 1], reduce_retracing=True)

    rows = choose_images(run_folder, options.annotations, options.quick)
    counts = {name: sum(r["test_dataset"] == name for r in rows) for name in TEST_SETS}
    log("  images: " + ", ".join(f"{name} {n}" for name, n in counts.items()))

    small_maps = {}
    probabilities = []
    for number, raw in enumerate(image_batches(rows, options.data, options.batch_size)):
        images = scale(raw)
        maps, probability = explain(images)
        if number == 0:
            step_difference = float(tf.reduce_max(tf.abs(probability - whole_model(images))))
            log(f"  check 1: step-by-step vs whole model, largest difference {step_difference:.2e}")
            if step_difference > STEP_CHECK:
                sys.exit("Check 1 failed: the step-by-step model does not give the model's output.")
        for name, value in maps.items():
            small_maps.setdefault(name, []).append(value.numpy())
        probabilities.append(probability.numpy())
        if number % 50 == 0:
            log(f"  batch {number + 1}: {(number + 1) * options.batch_size} images, {(time.time() - start) / 60:.1f} min")
    probabilities = np.concatenate(probabilities)
    for r, p in zip(rows, probabilities):
        r["probability"] = float(p)

    saved = np.array([r["saved_probability"] for r in rows])
    difference = np.abs(probabilities - saved)
    flips = int(np.sum((probabilities >= 0.5) != (saved >= 0.5)))
    log(f"  check 2: vs saved predictions, mean difference {difference.mean():.5f}, "
        f"largest {difference.max():.5f}, {flips} images change side of 0.5")
    if weights_file.exists() and difference.mean() > PREDICTION_CHECK:
        sys.exit("Check 2 failed: these are not the weights that made predictions.csv.")

    method_names = list(small_maps)
    normalised, maxima = {}, {}
    for name in method_names:
        normalised[name], maxima[name] = normalise(np.concatenate(small_maps[name]))
    score_rows = []
    for begin in range(0, len(rows), UPSAMPLE_CHUNK):
        bigs = {name: upsample(normalised[name][begin:begin + UPSAMPLE_CHUNK]) for name in method_names}
        for k, row in enumerate(rows[begin:begin + UPSAMPLE_CHUNK]):
            fire, smoke, classes = regions(row, options.annotations)
            for name in method_names:
                score_rows.append(score_row(row, name, maxima[name][begin + k], bigs[name][k], fire, smoke, classes))
    with open(out_folder / "gradcam_scores.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(score_rows[0]))
        writer.writeheader()
        writer.writerows(score_rows)
    np.savez_compressed(out_folder / "maps.npz", image=np.array([r["image"] for r in rows]),
                        test_dataset=np.array([r["test_dataset"] for r in rows]),
                        probability=probabilities.astype(np.float32),
                        **{name: normalised[name].astype(np.float16) for name in method_names},
                        **{f"{name}_max": maxima[name].astype(np.float32) for name in method_names})
    log(f"  scores written: {len(score_rows)} rows ({len(rows)} images x {len(method_names)} maps), "
        f"{(time.time() - start) / 60:.1f} min")

    sample = deletion_sample(rows, options.quick)
    tie_noise = np.random.default_rng(DELETION_SEED).random((SIZE, SIZE)).astype(np.float32) * 1e-6
    deletion_rows = []
    for begin in range(0, len(sample), options.batch_size):
        pairs = sample[begin:begin + options.batch_size]
        own = [i for i, _ in pairs]
        other = [j for _, j in pairs]
        raw = next(iter(image_batches([rows[i] for i in own], options.data, len(own)))).numpy()
        for name in method_names:
            own_big = upsample(normalised[name][own])
            other_big = upsample(normalised[name][other])
            for share in DELETION_SHARES:
                p_own = whole_model(scale(tf.constant(remove_top(raw, own_big, share, tie_noise)))).numpy()
                p_other = whole_model(scale(tf.constant(remove_top(raw, other_big, share, tie_noise)))).numpy()
                for k, i in enumerate(own):
                    deletion_rows.append({"test_dataset": rows[i]["test_dataset"], "image": rows[i]["image"],
                                          "label": rows[i]["label"],
                                          "outcome": outcome(rows[i]["label"], rows[i]["saved_probability"]),
                                          "method": name, "empty_map": int(maxima[name][i] <= 0), "share": share,
                                          "probability": round(rows[i]["probability"], 5),
                                          "probability_own_removed": round(float(p_own[k]), 5),
                                          "probability_other_removed": round(float(p_other[k]), 5)})
    with open(out_folder / "deletion.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(deletion_rows[0]))
        writer.writeheader()
        writer.writerows(deletion_rows)
    log(f"  deletion check: {len(sample)} images, {len(deletion_rows)} rows")

    for name in method_names:
        for test in TEST_SETS:
            own = [r for r in score_rows if r["method"] == name and r["test_dataset"] == test and r["peak_in_region"] != ""]
            if own:
                hit = np.mean([r["peak_in_region"] for r in own])
                energy = np.mean([r["energy_in_region"] for r in own])
                area = np.mean([r["area_share"] for r in own])
                log(f"  {name:14s} {test}: pointing {hit:.3f}, energy {energy:.3f} (area {area:.3f}), {len(own)} images")

    check = {"run": run_folder.name, "model": settings["model"], "images": counts,
             "maps": method_names, "step_check_max_difference": step_difference,
             "prediction_check_mean_difference": float(difference.mean()),
             "prediction_check_max_difference": float(difference.max()), "prediction_flips": flips,
             "weights_loaded": weights_file.exists(), "deletion_images": len(sample),
             "deletion_shares": DELETION_SHARES, "minutes": round((time.time() - start) / 60, 1),
             "tensorflow": tf.__version__, "keras": keras.__version__}
    base.write_json(out_folder / "check.json", check)
    log(f"Done in {(time.time() - start) / 60:.1f} min. Results in {out_folder}")


if __name__ == "__main__":
    main()
