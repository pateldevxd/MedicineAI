#!/usr/bin/env python3
"""Training images for the identifier that look like what the web app feeds it.

Each consumer photo is pasted into an everyday scene the same way scripts/make_detection_data.py
builds its e2e set (rotation, lighting, shadow, camera blur/noise, JPEG), then the app's own
pill detector and crop policy (scripts/pill_detector.py) cut it out again. The crop, resized
to 224x224 like the dataset's images, becomes an extra consumer image of the same pill.

Crops are made once for every consumer photo outside test fold 4, on the training backgrounds
(the first 4000; the e2e test scenes use the others), and then split per validation fold k:
  training    crops of every photo not in fold k
  validation  fold k plus one crop per photo of fold k (its other crops are not used at all)
so each of the cross-validation runs can be fine-tuned without validation photos in training.
Test fold 4 is not touched (its scenes are the e2e set of evaluate_pipeline.py).

Scenes where the app would not crop a pill (none found, or taken as a close-up) are skipped.

Writes crops to <data>/classification_data/scene_crops/sc_*.jpg and, per validation fold k,
datasets/scene_crops_folds/val<k>/{all,val}.csv for train_nocv.py --all_imgs_csv / --val_imgs_csv.

Usage:
    python scripts/make_scene_crops.py [--per_image 4] [--seed 2] [--val_folds 0,1,2,3]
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
TEST_FOLD = 4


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
            if info["used"] != "detected pill":         # no pill, or the whole scene taken as a close-up
                skipped += 1
                continue
            name = f"{CROP_DIR}/{tag}_{Path(row['image_path']).stem}_{j}.jpg"
            crop.resize((224, 224), Image.BICUBIC).save(IMAGES / name, quality=95)
            new.append({**row.to_dict(), "image_path": name, "source_path": row["image_path"]})
        if (i + 1) % 200 == 0:
            print(f"  {tag}: {i + 1}/{len(rows)} photos, {len(new)} crops, {skipped} skipped, "
                  f"{time.time() - t0:.0f} s", flush=True)
    print(f"{tag}: {len(new)} crops from {len(rows)} photos ({skipped} scenes without a pill skipped)", flush=True)
    return pd.DataFrame(new)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per_image", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--val_folds", default="0,1,2,3", help="validation folds to write CSVs for")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    all_df = pd.read_csv(FOLDS / f"{PREFIX}_all.csv")
    test_df = pd.read_csv(FOLDS / f"{PREFIX}_{TEST_FOLD}.csv")
    cons = all_df[~all_df["image_path"].isin(set(test_df["image_path"])) & ~all_df["is_ref"]]

    bgs = sorted(BACKGROUNDS.glob("*.jpg"))[:N_TRAIN_BG]
    detector = PillDetector()
    print(f"{len(cons)} consumer photos outside test fold {TEST_FOLD}, {args.per_image} scenes each", flush=True)
    crops = make(cons, bgs, args.per_image, detector, rng, "sc")
    crops["source"] = crops.pop("source_path")

    for k in [int(f) for f in args.val_folds.split(",")]:
        val_df = pd.read_csv(FOLDS / f"{PREFIX}_{k}.csv")
        in_val = crops["source"].isin(set(val_df["image_path"]))
        # validation: the fold plus one crop per photo; the fold's other crops are left out entirely,
        # so no scene of a validation photo reaches training
        val_crops = crops[in_val].drop_duplicates("source")
        out = OUT_CSV / f"val{k}"
        out.mkdir(parents=True, exist_ok=True)
        keep = pd.concat([crops[~in_val], val_crops]).drop(columns="source")
        pd.concat([all_df, keep], ignore_index=True).to_csv(out / "all.csv", index=False)
        pd.concat([val_df, val_crops.drop(columns="source")], ignore_index=True).to_csv(out / "val.csv", index=False)
        print(f"val fold {k}: {int((~in_val).sum())} training crops, {len(val_crops)} validation crops -> {out}", flush=True)


if __name__ == "__main__":
    main()
