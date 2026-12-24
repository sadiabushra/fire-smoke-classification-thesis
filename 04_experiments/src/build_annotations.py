"""Fire and smoke boxes and masks of the test images, scaled to the upload images.

Reads the boxes (VOC xml for R2, R3, S3; YOLO txt for R4) and the FESB MLID pixel
masks (S2), scales them to the upload images (short side 256 px), skips images
with an EXIF rotation, and writes images.csv, boxes.csv, masks/ and
annotations.zip to 03_datasets/processed/annotations/ for the Grad-CAM scoring.

Usage:
    python 04_experiments/src/build_annotations.py [--test]
"""

import argparse
import csv
import random
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


THESIS = Path(__file__).resolve().parents[2]
RAW = THESIS / "03_datasets" / "raw"
UPLOAD = THESIS / "03_datasets" / "processed" / "upload"
SPLIT_FILE = UPLOAD / "splits" / "within_dataset.csv"
MANIFEST_FOLDER = THESIS / "03_datasets" / "processed" / "manifest"
OUT = THESIS / "03_datasets" / "processed" / "annotations"

TEST_PART_ONLY = ["R2", "R3", "R4"]
ALL_IMAGES = ["S3", "S2"]
BOX_DATASETS = ["R2", "R3", "R4", "S3"]
MASK_DATASETS = ["S2"]

DFIRE_CLASSES = {"0": "smoke", "1": "fire"}

MASK_STEP = 23
MASK_CLASSES = ["unknown", "smoke", "clouds_fog", "sun", "sky", "sea", "distant_landscape",
                "rocks", "distant_vegetation", "close_vegetation", "low_vegetation", "buildings"]

MAX_SCALE_DIFFERENCE = 0.02

TEST_IMAGES_PER_DATASET = 50
RANDOM_SEED = 0
CHECK_TILES = 24
CHECK_TILE = 256


def read_options():
    parser = argparse.ArgumentParser(description="Collect boxes and masks of the test images for Grad-CAM")
    parser.add_argument("--test", action="store_true", help="50 images per dataset, written to annotations_test/")
    return parser.parse_args()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_voc_boxes(path):
    """FASDD and UAVs-FFDB: list of (kind, xmin, ymin, xmax, ymax) in raw pixels."""
    boxes = []
    root = ET.parse(path).getroot()
    for obj in root.iter("object"):
        name = obj.findtext("name", "").strip().lower()
        if name not in ("fire", "smoke"):
            continue
        b = obj.find("bndbox")
        boxes.append((name, float(b.findtext("xmin")), float(b.findtext("ymin")),
                      float(b.findtext("xmax")), float(b.findtext("ymax"))))
    return boxes


def read_yolo_boxes(path, width, height):
    """D-Fire: YOLO lines 'class x_center y_center w h' (0-1), turned into raw pixels."""
    boxes = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) != 5 or parts[0] not in DFIRE_CLASSES:
            continue
        xc, yc, w, h = (float(p) for p in parts[1:])
        boxes.append((DFIRE_CLASSES[parts[0]],
                      (xc - w / 2) * width, (yc - h / 2) * height,
                      (xc + w / 2) * width, (yc + h / 2) * height))
    return boxes


def raw_size_and_rotation(path):
    """Size of the raw image as stored, and its EXIF orientation (1 = no rotation)."""
    with Image.open(path) as im:
        orientation = im.getexif().get(274, 1)
        return im.size, orientation


def upload_size(image_path):
    with Image.open(UPLOAD / image_path) as im:
        return im.size


def scale_box(box, sx, sy, width, height):
    """Raw box to upload pixels, clipped to the image."""
    kind, x0, y0, x1, y1 = box
    x0 = min(max(x0 * sx, 0), width)
    x1 = min(max(x1 * sx, 0), width)
    y0 = min(max(y0 * sy, 0), height)
    y1 = min(max(y1 * sy, 0), height)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return kind, round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)


def chosen_images(test_mode):
    """Split rows of the images to annotate, joined with their manifest row."""
    manifest = {}
    for dataset in BOX_DATASETS + MASK_DATASETS:
        for row in read_csv(MANIFEST_FOLDER / f"{dataset}.csv"):
            manifest[row["rel_path"]] = row

    chosen = []
    for row in read_csv(SPLIT_FILE):
        dataset = row["dataset"]
        if dataset in TEST_PART_ONLY and row["split"] == "test":
            chosen.append((row, manifest.get(row["rel_path"])))
        elif dataset in ALL_IMAGES:
            chosen.append((row, manifest.get(row["rel_path"])))

    if test_mode:
        rng = random.Random(RANDOM_SEED)
        sample = []
        for dataset in BOX_DATASETS + MASK_DATASETS:
            rows = [c for c in chosen if c[0]["dataset"] == dataset]
            sample += rng.sample(rows, min(TEST_IMAGES_PER_DATASET, len(rows)))
        chosen = sample
    return chosen


def annotate(row, m, out_folder):
    """Returns (image row, list of box rows)."""
    up_w, up_h = upload_size(row["image"])
    info = {"image": row["image"], "dataset": row["dataset"], "split": row["split"],
            "l2": row["l2"], "l4": row["l4"], "cluster_id": row["cluster_id"],
            "width": up_w, "height": up_h, "fire_boxes": 0, "smoke_boxes": 0,
            "mask": "", "smoke_share": "", "status": "ok"}
    if m is None:
        info["status"] = "not_in_manifest"
        return info, []

    (raw_w, raw_h), orientation = raw_size_and_rotation(RAW / row["rel_path"])
    if orientation != 1:
        info["status"] = "exif_rotated"
        return info, []
    sx = up_w / raw_w
    sy = up_h / raw_h
    if abs(sx - sy) > MAX_SCALE_DIFFERENCE * sx:
        info["status"] = "size_mismatch"
        return info, []

    if row["dataset"] in MASK_DATASETS:
        gray = np.array(Image.open(RAW / m["ann_path"]).convert("L"))
        classes = np.rint(gray / MASK_STEP).astype(np.uint8)
        small = Image.fromarray(classes).resize((up_w, up_h), Image.NEAREST)
        mask_path = Path("masks") / Path(row["image"]).with_suffix(".png")
        (out_folder / mask_path).parent.mkdir(parents=True, exist_ok=True)
        small.save(out_folder / mask_path)
        info["mask"] = mask_path.as_posix()
        info["smoke_share"] = round(float((np.array(small) == 1).mean()), 4)
        return info, []

    if not m["ann_path"]:
        if row["l2"] == "fire_or_smoke":
            info["status"] = "no_boxes"
        return info, []
    ann = RAW / m["ann_path"]
    if row["dataset"] == "R4":
        raw_boxes = read_yolo_boxes(ann, raw_w, raw_h)
    else:
        raw_boxes = read_voc_boxes(ann)

    box_rows = []
    for box in raw_boxes:
        scaled = scale_box(box, sx, sy, up_w, up_h)
        if scaled is None:
            continue
        kind, x0, y0, x1, y1 = scaled
        info[f"{kind}_boxes"] += 1
        box_rows.append({"image": row["image"], "dataset": row["dataset"], "kind": kind,
                         "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    if row["l2"] == "fire_or_smoke" and not box_rows:
        info["status"] = "no_boxes"
    if row["l2"] == "none" and box_rows:
        info["status"] = "boxes_on_negative"
    return info, box_rows


def check_sheet(image_rows, box_rows, out_folder):
    """Random annotated images with their boxes (red fire, blue smoke) or smoke mask (cyan)."""
    rng = random.Random(RANDOM_SEED)
    boxes_by_image = {}
    for b in box_rows:
        boxes_by_image.setdefault(b["image"], []).append(b)
    with_boxes = [r for r in image_rows if r["image"] in boxes_by_image]
    with_mask = [r for r in image_rows if r["mask"] and r["smoke_share"] and r["smoke_share"] > 0]
    picks = rng.sample(with_boxes, min(CHECK_TILES - 6, len(with_boxes)))
    picks += rng.sample(with_mask, min(6, len(with_mask)))

    columns = 6
    rows_needed = (len(picks) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * CHECK_TILE, rows_needed * CHECK_TILE), "white")
    for i, r in enumerate(picks):
        im = Image.open(UPLOAD / r["image"]).convert("RGB")
        draw = ImageDraw.Draw(im)
        for b in boxes_by_image.get(r["image"], []):
            color = (255, 0, 0) if b["kind"] == "fire" else (0, 90, 255)
            draw.rectangle([b["x0"], b["y0"], b["x1"], b["y1"]], outline=color, width=2)
        if r["mask"]:
            smoke = np.array(Image.open(out_folder / r["mask"])) == 1
            pixels = np.array(im)
            pixels[smoke] = (0.5 * pixels[smoke] + 0.5 * np.array([0, 255, 255])).astype(np.uint8)
            im = Image.fromarray(pixels)
        im.thumbnail((CHECK_TILE, CHECK_TILE))
        sheet.paste(im, ((i % columns) * CHECK_TILE, (i // columns) * CHECK_TILE))
    sheet.save(out_folder / "check_annotations.jpg", quality=90)


def main():
    options = read_options()
    out_folder = OUT.parent / "annotations_test" if options.test else OUT
    out_folder.mkdir(parents=True, exist_ok=True)

    chosen = chosen_images(options.test)
    print(f"images to annotate: {len(chosen)}")

    image_rows = []
    box_rows = []
    for i, (row, m) in enumerate(chosen, start=1):
        info, boxes = annotate(row, m, out_folder)
        image_rows.append(info)
        box_rows.extend(boxes)
        if i % 2000 == 0:
            print(f"  {i} / {len(chosen)}")

    write_csv(out_folder / "images.csv", image_rows)
    write_csv(out_folder / "boxes.csv", box_rows)
    check_sheet(image_rows, box_rows, out_folder)

    lines = ["# Annotations for the explanation analysis (RQ4)", "",
             "Boxes and masks scaled to the upload images (short side 256 px).", "",
             "| Dataset | Images | Positive | With boxes or smoke | Fire boxes | Smoke boxes | Status other than ok |",
             "|---|---|---|---|---|---|---|"]
    for dataset in BOX_DATASETS + MASK_DATASETS:
        rows = [r for r in image_rows if r["dataset"] == dataset]
        positive = sum(1 for r in rows if r["l2"] == "fire_or_smoke")
        if dataset in MASK_DATASETS:
            annotated = sum(1 for r in rows if r["smoke_share"] not in ("", 0, 0.0))
        else:
            annotated = sum(1 for r in rows if r["fire_boxes"] + r["smoke_boxes"] > 0)
        fire = sum(r["fire_boxes"] for r in rows)
        smoke = sum(r["smoke_boxes"] for r in rows)
        other = Counter(r["status"] for r in rows if r["status"] != "ok")
        other_text = ", ".join(f"{k} {v}" for k, v in sorted(other.items())) or "-"
        lines.append(f"| {dataset} | {len(rows)} | {positive} | {annotated} | {fire} | {smoke} | {other_text} |")
    lines += ["", f"S2 mask classes (pixel value): " + ", ".join(f"{i} {n}" for i, n in enumerate(MASK_CLASSES))]
    (out_folder / "step_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    if not options.test:
        zip_path = OUT.parent / "annotations.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(out_folder.rglob("*")):
                if path.is_file():
                    z.write(path, Path("annotations") / path.relative_to(out_folder))
        print(f"written: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    print(f"written: {out_folder}")


if __name__ == "__main__":
    main()
