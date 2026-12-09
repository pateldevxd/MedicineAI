#!/usr/bin/env python3
"""Make synthetic pill-detection data: cut-out pills pasted onto everyday photos.

ePillID has no photos with pill boxes, but its pills come cut out on black: the NIH
reference pills (segmented_nih_pills_224) and the consumer crops (fcn_mix_weight/dc_224,
black-padded). A brightness threshold gives each pill's outline, so pills can be pasted onto
background photos at any size, angle and lighting, with an exact box for free.

Sets (written to datasets/pill_detection/<set>/, images/*.jpg + labels.json):
  train   NIH pills on the training backgrounds, 1-4 pills per photo
  val     NIH pills on held-out backgrounds (detector validation)
  e2e     held-out test fold 4: each consumer photo of each benchmark front/back query pair,
          pasted alone onto a held-out background, to test the whole pipeline (detect -> crop ->
          identify) against the 94.25% the identifier gets on the dataset's own crops

Backgrounds: COCO val2017 (datasets/backgrounds/val2017); sorted file names, the first 4000
for training and the rest held out.

Usage:
    python scripts/make_detection_data.py [--n_train 12000] [--n_val 1000] [--seed 0]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code/ePillID-benchmark/src"))
DATA = PROJECT / "datasets/ePillID/ePillID_data"
IMAGES = DATA / "classification_data"
FOLDS = DATA / "folds/pilltypeid_nih_sidelbls0.01_metric_5folds/base"
PREFIX = "pilltypeid_nih_sidelbls0.01_metric_5folds"
BACKGROUNDS = PROJECT / "datasets/backgrounds/val2017"
OUT = PROJECT / "datasets/pill_detection"
N_TRAIN_BG = 4000
CANVAS = [(640, 480), (480, 640), (640, 640)]


def pill_cutout(path, thresh=25):
    """RGB image and 0/1 mask of the pill: the largest bright component, holes filled."""
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    m = (img.max(axis=2) > thresh).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return img, None
    m = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, contours, -1, 1, -1)
    ys, xs = np.nonzero(filled)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return img[y0:y1, x0:x1], filled[y0:y1, x0:x1]


def background(path, size, rng):
    """A random crop of a background photo, resized to the canvas; sometimes a plain surface."""
    w, h = size
    if rng.random() < 0.15:                                   # plain table, paper or cloth
        base = rng.uniform(40, 240, 3)
        bg = np.ones((h, w, 3), np.float32) * base
        bg += rng.normal(0, rng.uniform(2, 12), (h, w, 1))
        gx = np.linspace(-1, 1, w)[None, :, None] * rng.uniform(-30, 30)
        bg += gx
        return np.clip(bg, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    ih, iw = img.shape[:2]
    scale = max(w / iw, h / ih) * rng.uniform(1.0, 1.6)
    img = cv2.resize(img, (int(iw * scale) + 1, int(ih * scale) + 1), interpolation=cv2.INTER_AREA)
    y = rng.integers(0, img.shape[0] - h + 1)
    x = rng.integers(0, img.shape[1] - w + 1)
    return img[y:y + h, x:x + w].copy()


def place(canvas, pill, mask, size_px, rng, boxes, angle=None):
    """Paste a pill (scaled so its longer side is size_px, rotated, lit) without heavy overlap.
    Returns its box [x0, y0, x1, y1] or None if it did not fit."""
    h, w = mask.shape
    s = size_px / max(h, w)
    pill = cv2.resize(pill, (max(2, int(w * s)), max(2, int(h * s))), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask.astype(np.float32), (pill.shape[1], pill.shape[0]), interpolation=cv2.INTER_LINEAR)
    angle = rng.uniform(0, 360) if angle is None else angle
    ph, pw = mask.shape
    M = cv2.getRotationMatrix2D((pw / 2, ph / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(ph * sin + pw * cos) + 2, int(ph * cos + pw * sin) + 2
    M[0, 2] += nw / 2 - pw / 2
    M[1, 2] += nh / 2 - ph / 2
    pill = cv2.warpAffine(pill, M, (nw, nh), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(mask, M, (nw, nh), flags=cv2.INTER_LINEAR)
    H, W = canvas.shape[:2]
    if nw >= W or nh >= H:
        return None
    for _ in range(30):
        x, y = int(rng.integers(0, W - nw)), int(rng.integers(0, H - nh))
        ys, xs = np.nonzero(mask > 0.5)
        box = [x + xs.min(), y + ys.min(), x + xs.max() + 1, y + ys.max() + 1]
        if all(iou(box, b) < 0.05 for b in boxes):
            break
    else:
        return None
    # lighting of the pill, then a soft shadow, then a feathered paste
    pill = np.clip(pill.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20), 0, 255)
    alpha = cv2.GaussianBlur(mask, (0, 0), rng.uniform(0.5, 1.2))[..., None]
    region = canvas[y:y + nh, x:x + nw].astype(np.float32)
    if rng.random() < 0.7:
        dx, dy = rng.integers(-6, 7, 2)
        shadow = np.roll(np.roll(cv2.GaussianBlur(mask, (0, 0), rng.uniform(3, 8)), dy, 0), dx, 1)[..., None]
        region *= 1 - shadow * rng.uniform(0.2, 0.5)
    canvas[y:y + nh, x:x + nw] = (region * (1 - alpha) + pill * alpha).astype(np.uint8)
    return [int(v) for v in box]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def finish(canvas, rng):
    """Whole-photo camera effects: white balance, blur, noise. JPEG happens on save."""
    img = canvas.astype(np.float32) * rng.uniform(0.9, 1.1, 3)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.5))
    img += rng.normal(0, rng.uniform(0, 5), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def save(set_dir, name, img, rng):
    cv2.imwrite(str(set_dir / "images" / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 96))])


def make_scenes(set_name, n, pills, bgs, rng):
    set_dir = OUT / set_name
    (set_dir / "images").mkdir(parents=True, exist_ok=True)
    labels = []
    for i in range(n):
        size = CANVAS[rng.integers(len(CANVAS))]
        canvas = background(bgs[rng.integers(len(bgs))], size, rng)
        k = int(rng.choice([1, 1, 1, 2, 2, 3, 4]))
        boxes = []
        for _ in range(k):
            pill, mask = pill_cutout(pills[rng.integers(len(pills))])
            if mask is None:
                continue
            side = min(size) * rng.uniform(0.08, 0.55 if k == 1 else 0.35)
            b = place(canvas, pill, mask, side, rng, boxes)
            if b:
                boxes.append(b)
        name = f"{set_name}_{i:06d}.jpg"
        save(set_dir, name, finish(canvas, rng), rng)
        labels.append({"file": name, "boxes": boxes})
        if (i + 1) % 1000 == 0:
            print(f"  {set_name}: {i + 1}/{n}", flush=True)
    (set_dir / "labels.json").write_text(json.dumps(labels))
    print(f"{set_name}: {n} photos, {sum(len(l['boxes']) for l in labels)} pills -> {set_dir}")


def make_e2e(bgs, rng):
    """Every image of the benchmark's simulated front/back query pairs of test fold 4, each
    pasted alone onto a held-out background. Pair list identical to evaluate_search.py."""
    from metric_test_eval import create_simul_query_pairids
    test = pd.read_csv(FOLDS / f"{PREFIX}_4.csv")
    types = {t: i for i, t in enumerate(sorted(test["pilltype_id"].unique()))}
    truth = torch.as_tensor([types[t] for t in test["pilltype_id"]])
    pairs, _ = create_simul_query_pairids(truth, torch.as_tensor(test["is_front"].to_numpy()))
    set_dir = OUT / "e2e"
    (set_dir / "images").mkdir(parents=True, exist_ok=True)
    scenes = {}
    for idx in sorted(set(pairs.flatten().tolist())):
        row = test.iloc[idx]
        pill, mask = pill_cutout(IMAGES / row["image_path"])
        size = CANVAS[rng.integers(len(CANVAS))]
        canvas = background(bgs[rng.integers(len(bgs))], size, rng)
        box = None
        while box is None:
            box = place(canvas, pill, mask, min(size) * rng.uniform(0.15, 0.5), rng, [])
        name = f"e2e_{idx:04d}.jpg"
        save(set_dir, name, finish(canvas, rng), rng)
        scenes[idx] = {"file": name, "box": box, "image_path": row["image_path"],
                       "pilltype_id": row["pilltype_id"], "is_front": bool(row["is_front"])}
    out = {"scenes": [scenes[i] for i in sorted(scenes)],
           "pairs": [[scenes[int(a)]["file"], scenes[int(b)]["file"]] for a, b in pairs.tolist()]}
    (set_dir / "labels.json").write_text(json.dumps(out, indent=1))
    print(f"e2e: {len(scenes)} photos, {len(out['pairs'])} front/back pairs -> {set_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_train", type=int, default=12000)
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sets", default="train,val,e2e")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    bgs = sorted(BACKGROUNDS.glob("*.jpg"))
    if len(bgs) <= N_TRAIN_BG:
        raise SystemExit(f"need more than {N_TRAIN_BG} background photos in {BACKGROUNDS}")
    train_bgs, test_bgs = bgs[:N_TRAIN_BG], bgs[N_TRAIN_BG:]
    sets = args.sets.split(",")
    if {"train", "val"} & set(sets):
        pills = sorted((IMAGES / "segmented_nih_pills_224").glob("*.jpg"))   # cut out when used
        print(f"{len(pills)} NIH pills, {len(train_bgs)} training / {len(test_bgs)} held-out backgrounds")
        if "train" in sets:
            make_scenes("train", args.n_train, pills, train_bgs, rng)
        if "val" in sets:
            make_scenes("val", args.n_val, pills, test_bgs, rng)
    if "e2e" in sets:
        make_e2e(test_bgs, rng)


if __name__ == "__main__":
    main()
