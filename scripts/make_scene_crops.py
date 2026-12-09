#!/usr/bin/env python3
"""Training images for the identifier that look like what the web app feeds it.

Each consumer photo is pasted into an everyday scene the same way scripts/make_detection_data.py
builds its e2e set (rotation, lighting, shadow, camera blur/noise, JPEG), then the app's own
pill detector and crop policy (scripts/pill_detector.py) cut it out again. The crop, resized
to 224x224 like the dataset's images, becomes an extra consumer image of the same pill.

  train  consumer photos of the training folds, on the training backgrounds (first 4000)
  val    consumer photos of validation fold 3, on the held-out backgrounds, so the best epoch
         is chosen on close-ups and scene crops together
Test fold 4 is not touched (its scenes are the e2e set of evaluate_pipeline.py).

Scenes where the detector finds no pill (the app would then use the whole photo) are skipped.

Writes crops to <data>/classification_data/scene_crops/ and, in datasets/scene_crops_folds/,
all.csv (the original list plus every crop) and val.csv (fold 3 plus its crops), for
train_nocv.py --all_imgs_csv / --val_imgs_csv.

Usage:
    python scripts/make_scene_crops.py [--per_image 2] [--seed 1]
"""
import argparse
import io
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from make_detection_data import (BACKGROUNDS, CANVAS, FOLDS, IMAGES, N_TRAIN_BG, PREFIX,  # noqa: E402
                                 background, finish, pill_cutout, place)
from pill_detector import PillDetector  # noqa: E402

CROP_DIR = "scene_crops"
OUT_CSV = PROJECT / "datasets/scene_crops_folds"
VAL_FOLD, TEST_FOLD = 3, 4


def scene(path, bgs, rng):
    """One consumer photo pasted into a scene, through JPEG like a saved photo. PIL RGB."""
    pill, mask = pill_cutout(path)
    if mask is None:
        mask = np.ones(pill.shape[:2], np.uint8)
    size = CANVAS[rng.integers(len(CANVAS))]
    canvas = background(bgs[rng.integers(len(bgs))], size, rng)
    box = None
    while box is None:
        box = place(canvas, pill, mask, min(size) * rng.uniform(0.15, 0.5), rng, [])
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(finish(canvas, rng), cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 96))])
    return Image.open(io.BytesIO(jpg.tobytes())).convert("RGB")


def make(rows, bgs, per_image, detector, rng, tag):
    out_dir = IMAGES / CROP_DIR
    out_dir.mkdir(exist_ok=True)
    new, skipped, t0 = [], 0, time.time()
    for i, (_, row) in enumerate(rows.iterrows()):
        for j in range(per_image):
            crop, info = detector.crop(scene(IMAGES / row["image_path"], bgs, rng))
            if not info["found"]:
                skipped += 1
                continue
            name = f"{CROP_DIR}/{tag}_{Path(row['image_path']).stem}_{j}.jpg"
            crop.resize((224, 224), Image.BICUBIC).save(IMAGES / name, quality=95)
            new.append({**row.to_dict(), "image_path": name})
        if (i + 1) % 200 == 0:
            print(f"  {tag}: {i + 1}/{len(rows)} photos, {len(new)} crops, {skipped} skipped, "
                  f"{time.time() - t0:.0f} s", flush=True)
    print(f"{tag}: {len(new)} crops from {len(rows)} photos ({skipped} scenes without a pill skipped)", flush=True)
    return pd.DataFrame(new)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per_image", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    all_df = pd.read_csv(FOLDS / f"{PREFIX}_all.csv")
    val_df = pd.read_csv(FOLDS / f"{PREFIX}_{VAL_FOLD}.csv")
    test_df = pd.read_csv(FOLDS / f"{PREFIX}_{TEST_FOLD}.csv")
    held = set(val_df["image_path"]) | set(test_df["image_path"])
    train_cons = all_df[~all_df["image_path"].isin(held) & ~all_df["is_ref"]]
    val_cons = val_df[~val_df["is_ref"]]

    bgs = sorted(BACKGROUNDS.glob("*.jpg"))
    train_bgs, test_bgs = bgs[:N_TRAIN_BG], bgs[N_TRAIN_BG:]
    detector = PillDetector()
    print(f"{len(train_cons)} training / {len(val_cons)} validation consumer photos, "
          f"{args.per_image} scenes each", flush=True)

    train_new = make(train_cons, train_bgs, args.per_image, detector, rng, "train")
    val_new = make(val_cons, test_bgs, args.per_image, detector, rng, "val")

    OUT_CSV.mkdir(parents=True, exist_ok=True)
    pd.concat([all_df, train_new, val_new], ignore_index=True).to_csv(OUT_CSV / "all.csv", index=False)
    pd.concat([val_df, val_new], ignore_index=True).to_csv(OUT_CSV / "val.csv", index=False)
    print(f"written: {OUT_CSV}/all.csv, val.csv")


if __name__ == "__main__":
    main()
