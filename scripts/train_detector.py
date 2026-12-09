#!/usr/bin/env python3
"""Train the pill detector on the synthetic scenes from scripts/make_detection_data.py.

Model: torchvision Faster R-CNN with a MobileNetV3-Large FPN backbone, COCO-pretrained, with
a new head for one class (pill). torchvision is BSD-licensed, which keeps this MIT project
free of copyleft code. Mixed precision; a checkpoint after every epoch (resumes from it);
validation AP@0.5 and recall on the held-out-background set after every epoch.

Usage:
    python scripts/train_detector.py [--out classification_results/detector] [--epochs 12]
Writes <out>/{last_checkpoint.pth, best_model.pth, log.csv, config.json}.
"""
import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou
import torchvision.transforms.functional as TF

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "datasets/pill_detection"


class Scenes(Dataset):
    def __init__(self, set_name, train):
        self.dir = DATA / set_name / "images"
        self.items = json.loads((DATA / set_name / "labels.json").read_text())
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = TF.to_tensor(Image.open(self.dir / it["file"]).convert("RGB"))
        boxes = torch.tensor(it["boxes"], dtype=torch.float32).reshape(-1, 4)
        if self.train:
            if random.random() < 0.5:
                img = img.flip(-1)
                w = img.shape[-1]
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
            if random.random() < 0.5:
                img = img.flip(-2)
                h = img.shape[-2]
                boxes[:, [1, 3]] = h - boxes[:, [3, 1]]
        return img, {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64)}


def collate(batch):
    return tuple(zip(*batch))


def build_model(pretrained=True):
    model = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT" if pretrained else None,
                                              weights_backbone="DEFAULT" if pretrained else None)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    return model


@torch.no_grad()
def evaluate(model, loader, device, iou_thr=0.5, score_thr=0.5):
    """AP@0.5 (all-point interpolation) over every predicted box, and recall / precision at score_thr."""
    model.eval()
    scores, hits, n_gt, tp_at, fp_at = [], [], 0, 0, 0
    for imgs, targets in loader:
        outs = model([im.to(device) for im in imgs])
        for out, t in zip(outs, targets):
            gt = t["boxes"].to(device)
            n_gt += len(gt)
            order = out["scores"].argsort(descending=True)
            pb, ps = out["boxes"][order], out["scores"][order]
            used = torch.zeros(len(gt), dtype=torch.bool, device=device)
            ious = box_iou(pb, gt) if len(gt) and len(pb) else torch.zeros(len(pb), len(gt), device=device)
            for j in range(len(pb)):
                hit = False
                if len(gt):
                    iou, k = (ious[j] * ~used).max(0)
                    if iou >= iou_thr:
                        used[k] = True
                        hit = True
                scores.append(float(ps[j]))
                hits.append(hit)
                if ps[j] >= score_thr:
                    tp_at += hit
                    fp_at += not hit
    order = np.argsort(-np.array(scores))
    h = np.array(hits)[order]
    tp, fp = np.cumsum(h), np.cumsum(~h)
    recall = tp / max(n_gt, 1)
    precision = tp / np.maximum(tp + fp, 1)
    mpre = np.concatenate([[0], precision, [0]])
    mrec = np.concatenate([[0], recall, [1]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return {"ap50": ap, f"recall@{score_thr}": tp_at / max(n_gt, 1),
            f"precision@{score_thr}": tp_at / max(tp_at + fp_at, 1), "n_gt": n_gt}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(PROJECT / "classification_results/detector"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args) | {"model": "fasterrcnn_mobilenet_v3_large_fpn"}, indent=2))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    train = DataLoader(Scenes("train", True), batch_size=args.batch_size, shuffle=True,
                       num_workers=args.workers, collate_fn=collate, drop_last=True)
    val = DataLoader(Scenes("val", False), batch_size=8, num_workers=args.workers, collate_fn=collate)
    model = build_model().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    steps = args.epochs * len(train)
    warmup = min(500, len(train))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / (steps - warmup))))
    scaler = torch.amp.GradScaler("cuda")
    start, best = 0, -1.0

    ckpt = out / "last_checkpoint.pth"
    if ckpt.exists():
        c = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        scaler.load_state_dict(c["scaler"])
        start, best = c["epoch"] + 1, c["best"]
        print(f"resumed after epoch {c['epoch']} (best AP50 {best:.4f})", flush=True)

    log = out / "log.csv"
    for epoch in range(start, args.epochs):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for i, (imgs, targets) in enumerate(train):
            imgs = [im.to(device, non_blocking=True) for im in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast("cuda", dtype=torch.float16):
                losses = model(imgs, targets)
                loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(loss)
            n += 1
            if i % 200 == 0:
                print(f"epoch {epoch} step {i}/{len(train)} loss {total / n:.4f} lr {sched.get_last_lr()[0]:.5f} "
                      f"{(time.time() - t0) / (i + 1):.2f} s/step", flush=True)
        metrics = evaluate(model, val, device)
        row = {"epoch": epoch, "train_loss": round(total / n, 4), "seconds": round(time.time() - t0)} | \
              {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}
        print(row, flush=True)
        new = not log.exists()
        with log.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        if metrics["ap50"] > best:
            best = metrics["ap50"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": metrics}, out / "best_model.pth")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best}, ckpt)
    (out / "training_done").write_text(f"best AP50 {best:.4f}\n")
    print(f"done, best val AP50 {best:.4f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
