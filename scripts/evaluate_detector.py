#!/usr/bin/env python3
"""Score pill detectors on the e2e scenes as the web app uses them, clean and distorted.

For every scene of datasets/pill_detection/e2e (one pill on a held-out background, test fold 4),
clean and after blur, JPEG quality 30 and dimming (the distortions of scripts/screen_models.py),
the detector's top box is judged as pill_detector.PillDetector.crop uses it:
  found     top score >= MIN_SCORE (else the app falls back to the whole photo)
  hit       found and IoU >= 0.5 with the true pill box (the crop shows the right pill)
plus the detection AP50 on the validation set with the same distortions.

Usage:
    python scripts/evaluate_detector.py classification_results/detector/best_model.pth [...] [--out det.json]
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torchvision.ops import box_iou  # noqa: E402

import pill_detector  # noqa: E402
from train_detector import Scenes, collate, distort, evaluate  # noqa: E402

E2E = PROJECT / "datasets/pill_detection/e2e"
VARIANTS = ("clean", "blur", "jpeg30", "dim")


def score_e2e(det, variant):
    scenes = json.loads((E2E / "labels.json").read_text())["scenes"]
    found = hit = 0
    for s in scenes:
        img = distort(Image.open(E2E / "images" / s["file"]).convert("RGB"), variant)
        boxes, scores = det.detect(img)
        if len(boxes) and scores[0] >= pill_detector.MIN_SCORE:
            found += 1
            iou = box_iou(torch.tensor(boxes[:1]), torch.tensor([s["box"]], dtype=torch.float32))[0, 0]
            hit += float(iou) >= 0.5
    n = len(scenes)
    return {"found": round(found / n, 4), "hit": round(hit / n, 4), "n": n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--out")
    args = ap.parse_args()
    results = {}
    for ckpt in args.checkpoints:
        det = pill_detector.PillDetector(ckpt)
        r = {}
        for v in VARIANTS:
            loader = DataLoader(Scenes("val", False, variant=None if v == "clean" else v),
                                batch_size=8, num_workers=2, collate_fn=collate)
            r[v] = {"val_ap50": round(evaluate(det.model, loader, "cuda")["ap50"], 4)} | score_e2e(det, v)
            print(ckpt, v, r[v], flush=True)
        results[ckpt] = r
        del det
        torch.cuda.empty_cache()
    for ckpt, r in results.items():
        print(f"\n{ckpt}\n{'':8} {'valAP50':>8} {'found':>7} {'hit':>7}")
        for v in VARIANTS:
            print(f"{v:8} {r[v]['val_ap50']:8.4f} {r[v]['found']:7.4f} {r[v]['hit']:7.4f}")
        print(f"{'mean':8} {np.mean([r[v]['val_ap50'] for v in VARIANTS]):8.4f} "
              f"{np.mean([r[v]['found'] for v in VARIANTS]):7.4f} {np.mean([r[v]['hit'] for v in VARIANTS]):7.4f}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"written: {args.out}")


if __name__ == "__main__":
    main()
