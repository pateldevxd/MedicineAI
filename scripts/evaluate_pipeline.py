#!/usr/bin/env python3
"""End-to-end test: detect -> crop -> identify on the e2e scenes from make_detection_data.py.

Each scene is one consumer photo of held-out test fold 4, pasted alone (rotated, lit, shadowed)
onto a held-out background photo. Most consumer photos are not cut out: the pill fills most of
the frame but the table around it is kept, so the whole photo is pasted as a rotated square and
the scene's true box is that square ("sticker"), not the pill. The detector, trained on cut-out
NIH pills, boxes the pill inside it. Detection is therefore scored as "on target": the top box
lies at least 90% inside the sticker (IoU with the sticker is reported too, but it is low by
construction). The pairs are the benchmark's simulated front/back query
pairs, so the two-sided top-1 is directly comparable with the identifier on the dataset's own
crops (scripts/evaluate_search.py on the same run_dir).

The detector's highest-scoring box is the pill. Crops (all made square, then 224x224 like the
dataset's crops, where the pill fills the frame on black):
  square   square crop around the box, side = its longer side (background fills the rest)
  pad      the box itself, padded to a square with black
  grabcut  the box, background inside it set to black by GrabCut, padded with black
  square_mX  the square crop with its side multiplied by X (some surface around the pill)
"sticker" crops the true box (the pasted photo, rotated) and "full" feeds the whole scene with
no detection, for reference; the det_* variants use the detector's box.

Usage:
    python scripts/evaluate_pipeline.py [--run_dir classification_results/ensemble_resnet101x2_rot4]
        [--detector classification_results/detector/best_model.pth]
Writes classification_results/detector/pipeline_eval.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code/ePillID-benchmark/src"))
sys.path.insert(0, str(PROJECT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision.transforms.functional as TF  # noqa: E402
from PIL import Image  # noqa: E402

from evaluate_search import topk_acc  # noqa: E402
from pill_search import PillSearcher, preprocess, l2_normalize  # noqa: E402

E2E = PROJECT / "datasets/pill_detection/e2e"


def square_crop(img, box, margin=1.0):
    """Square around the box centre, side = longer box side x margin; outside the photo is black."""
    x0, y0, x1, y1 = box
    side = max(int(round(max(x1 - x0, y1 - y0) * margin)), 2)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sx, sy = int(round(cx - side / 2)), int(round(cy - side / 2))
    out = np.zeros((side, side, 3), np.uint8)
    H, W = img.shape[:2]
    ax0, ay0, ax1, ay1 = max(sx, 0), max(sy, 0), min(sx + side, W), min(sy + side, H)
    out[ay0 - sy:ay1 - sy, ax0 - sx:ax1 - sx] = img[ay0:ay1, ax0:ax1]
    return out


def pad_square(crop):
    h, w = crop.shape[:2]
    side = max(h, w)
    out = np.zeros((side, side, 3), np.uint8)
    y, x = (side - h) // 2, (side - w) // 2
    out[y:y + h, x:x + w] = crop
    return out


def box_crop(img, box):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    H, W = img.shape[:2]
    return img[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)]


def grabcut_crop(img, box, margin=0.15):
    """Segment the pill inside the box with GrabCut (seeded by the box plus a margin of
    background around it), black out the rest, return the box padded to a square."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    H, W = img.shape[:2]
    m = int(max(x1 - x0, y1 - y0) * margin) + 2
    X0, Y0, X1, Y1 = max(x0 - m, 0), max(y0 - m, 0), min(x1 + m, W), min(y1 + m, H)
    region = np.ascontiguousarray(img[Y0:Y1, X0:X1])
    mask = np.zeros(region.shape[:2], np.uint8)
    rect = (x0 - X0, y0 - Y0, max(x1 - x0, 1), max(y1 - y0, 1))
    try:
        cv2.grabCut(region, mask, rect, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
        fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:
        fg = np.zeros(region.shape[:2], np.uint8)
    if fg.sum() < 0.1 * rect[2] * rect[3]:          # failed: keep the whole box
        fg[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]] = 1
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n > 1:                                      # largest component, holes filled
        fg = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fg = np.zeros_like(fg)
        cv2.drawContours(fg, contours, -1, 1, -1)
    ys, xs = np.nonzero(fg)
    cut = (region * fg[..., None])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return pad_square(cut)


# crops of the detector's box; the margins put back some of the surface around the pill,
# as in the dataset's consumer crops (real photos where the pill fills most of the frame)
CROPS = {
    "square": square_crop,
    "square_m1.2": lambda img, box: square_crop(img, box, 1.2),
    "square_m1.4": lambda img, box: square_crop(img, box, 1.4),
    "square_m1.6": lambda img, box: square_crop(img, box, 1.6),
    "pad": lambda img, box: pad_square(box_crop(img, box)),
    "grabcut": grabcut_crop,
}


def inside(det, gt):
    """Share of the detected box that lies inside the true box."""
    ix = max(0, min(det[2], gt[2]) - max(det[0], gt[0]))
    iy = max(0, min(det[3], gt[3]) - max(det[1], gt[1]))
    area = (det[2] - det[0]) * (det[3] - det[1])
    return ix * iy / area if area else 0.0


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


@torch.no_grad()
def detect(images, checkpoint):
    from train_detector import build_model
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model"])
    model = model.cuda().eval()
    model(TF.to_tensor(images[0]).cuda()[None].unbind(0))     # warm-up
    boxes, scores, secs = [], [], []
    for img in images:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model([TF.to_tensor(img).cuda()])[0]
        torch.cuda.synchronize()
        secs.append(time.perf_counter() - t0)
        if len(out["boxes"]):
            boxes.append(out["boxes"][0].tolist())            # sorted by score
            scores.append(float(out["scores"][0]))
        else:
            boxes.append(None)
            scores.append(0.0)
    del model
    torch.cuda.empty_cache()
    return boxes, scores, secs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", default=str(PROJECT / "classification_results/ensemble_resnet101x2_rot4"))
    ap.add_argument("--detector", default=str(PROJECT / "classification_results/detector/best_model.pth"))
    ap.add_argument("--out", default=str(PROJECT / "classification_results/detector/pipeline_eval.json"))
    args = ap.parse_args()

    labels = json.loads((E2E / "labels.json").read_text())
    scenes = labels["scenes"]
    images = [np.array(Image.open(E2E / "images" / s["file"]).convert("RGB")) for s in scenes]
    gt = [s["box"] for s in scenes]
    print(f"{len(scenes)} scenes, {len(labels['pairs'])} front/back pairs", flush=True)

    det, det_score, det_secs = detect(images, args.detector)
    ious = np.array([iou(d, g) if d else 0.0 for d, g in zip(det, gt)])
    on_target = np.array([inside(d, g) >= 0.9 if d else False for d, g in zip(det, gt)])
    print(f"detector: top box on target (>=90% inside the sticker) on {on_target.mean():.2%} of scenes, "
          f"IoU>=0.5 with the sticker {np.mean(ious >= 0.5):.2%}, {1000 * np.median(det_secs):.1f} ms/photo",
          flush=True)

    searcher = PillSearcher(args.run_dir)
    type_idx = {t: i for i, t in enumerate(searcher.types)}
    truth = np.array([type_idx[s["pilltype_id"]] for s in scenes])
    row = {s["file"]: i for i, s in enumerate(scenes)}
    pairs = np.array([[row[a], row[b]] for a, b in labels["pairs"]])
    pair_truth = truth[pairs[:, 0]]

    def score(crops):
        x = torch.stack([preprocess(Image.fromarray(c)) for c in crops])
        emb = np.concatenate([l2_normalize(searcher.embed(c)) for c in x.split(32)])
        s, _ = searcher.type_scores(emb)
        ps = (s[pairs[:, 0]] + s[pairs[:, 1]]) / 2
        return {"two_sided_top1": topk_acc(ps, pair_truth, 1), "two_sided_top5": topk_acc(ps, pair_truth, 5),
                "single_photo_top1": topk_acc(s, truth, 1)}

    results = {"full": score(images), "sticker": score([square_crop(i, b) for i, b in zip(images, gt)])}
    for key in results:
        print(f"  {key:16s} {results[key]}", flush=True)
    for name, fn in CROPS.items():
        t0 = time.perf_counter()
        crops = [fn(img, b if b else [0, 0, img.shape[1], img.shape[0]]) for img, b in zip(images, det)]
        crop_ms = 1000 * (time.perf_counter() - t0) / len(images)
        key = f"det_{name}"
        results[key] = {**score(crops), "crop_ms_per_photo": round(crop_ms, 2)}
        print(f"  {key:16s} {results[key]}", flush=True)

    out = {
        "run_dir": str(Path(args.run_dir).relative_to(PROJECT)) if Path(args.run_dir).is_absolute() else args.run_dir,
        "detector": str(Path(args.detector).relative_to(PROJECT)) if Path(args.detector).is_absolute() else args.detector,
        "n_scenes": len(scenes), "n_pairs": int(len(pairs)),
        "detection": {"top_box_on_target": float(on_target.mean()),
                      "top_box_iou50_with_sticker": float(np.mean(ious >= 0.5)),
                      "median_iou_with_sticker": float(np.median(ious)),
                      "missed": int(sum(d is None for d in det)),
                      "median_ms_per_photo": round(1000 * float(np.median(det_secs)), 1)},
        "identification": results,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
