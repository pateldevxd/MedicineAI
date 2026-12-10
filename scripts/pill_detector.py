#!/usr/bin/env python3
"""Find the pill in a photo and crop it the way the identifier expects.

The detector (scripts/train_detector.py: Faster R-CNN, MobileNetV3-Large FPN, one class) boxes
the pill; the crop is that box padded to a square with black, the best of the crops tried in
scripts/evaluate_pipeline.py (67.7% two-sided top-1 on the e2e scenes, against 0.6% for the
whole scene). A photo that is already a close-up of the pill (box at least FULL_FRAME of the
photo's shorter side) is used as it is, like the dataset's own crops.

Usage:
    python scripts/pill_detector.py photo.jpg [--out crop.jpg]
"""
import argparse
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision.transforms.functional as TF  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

DEFAULT_CHECKPOINT = PROJECT / "classification_results/detector/best_model.pth"
# below this, no pill was found and the whole photo is used. Low on purpose: with the scene
# fine-tuned R101, 0.05 gives 77.5% two-sided top-1 on the e2e scenes (0.5: 67.4%, as 28% of the
# photos fell back to the whole photo) for 92.3% on the dataset's close-ups (0.5: 93.3%)
MIN_SCORE = 0.05
FULL_FRAME = 0.6         # box side / photo shorter side at or above which the photo is a close-up
MAX_SIDE = 1024          # phone photos are downscaled for detection; the crop uses full resolution


def open_photo(path_or_file):
    """RGB image upright as the camera held it (phone photos store rotation in EXIF)."""
    img = path_or_file if isinstance(path_or_file, Image.Image) else Image.open(path_or_file)
    return ImageOps.exif_transpose(img).convert("RGB")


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


def pad_crop(img, box):
    """The box, padded to a square with black (numpy RGB in, numpy RGB out)."""
    return pad_square(box_crop(img, box))


class PillDetector:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, device="cuda"):
        from train_detector import build_model
        self.device = device
        model = build_model(pretrained=False)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model"])
        self.model = model.to(device).eval()

    @torch.no_grad()
    def detect(self, img):
        """PIL RGB image -> (boxes (n,4) in image pixels, scores (n,)), best first."""
        scale = min(1.0, MAX_SIDE / max(img.size))
        small = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR) if scale < 1 else img
        out = self.model([TF.to_tensor(small).to(self.device)])[0]
        return out["boxes"].cpu().numpy() / scale, out["scores"].cpu().numpy()

    def crop(self, img):
        """PIL RGB image -> (PIL crop for the identifier, info dict)."""
        t0 = time.perf_counter()
        boxes, scores = self.detect(img)
        info = {"detect_ms": None, "found": False, "score": 0.0, "box": None, "used": "whole photo"}
        crop = img
        if len(boxes) and scores[0] >= MIN_SCORE:
            box = boxes[0]
            info.update(found=True, score=round(float(scores[0]), 3), box=[round(float(v)) for v in box])
            if max(box[2] - box[0], box[3] - box[1]) < FULL_FRAME * min(img.size):
                crop = Image.fromarray(pad_crop(np.asarray(img), box))
                info["used"] = "detected pill"
            else:
                info["used"] = "whole photo (close-up)"
        info["detect_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        return crop, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo")
    ap.add_argument("--out", help="write the crop here")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    args = ap.parse_args()
    det = PillDetector(args.checkpoint)
    img = open_photo(args.photo)
    det.crop(img)                                  # warm-up
    crop, info = det.crop(img)
    print(info)
    if args.out:
        crop.save(args.out, quality=95)
        print(f"written: {args.out}")


if __name__ == "__main__":
    main()
