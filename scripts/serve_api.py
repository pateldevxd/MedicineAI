#!/usr/bin/env python3
"""Pill identification web app and REST API (FastAPI + the TensorRT/FAISS search pipeline).

    python scripts/serve_api.py --run_dir classification_results/<run_dir> [--host 127.0.0.1] [--port 8000]

Open http://127.0.0.1:8000 for the web page (upload a front and/or back photo, or try a
held-out test example). Endpoints:
    GET  /            web page (scripts/web/index.html)
    GET  /health      model/gallery status
    POST /identify    multipart form: front=<image> (required), back=<image> (optional), k=<int, default 5>,
                      detect=<bool, default true>
                      -> top-k pill types: drug name, NDC product code, score, best-matching reference image;
                      with detection, per photo the pill found (box, score) and the crop identified
    GET  /example     identify a random front+back pair from the held-out test fold (for demos);
                      scene=true: the same pills pasted into everyday photos
                      (datasets/pill_detection/e2e), through the detector
    GET  /image       a dataset image by its path; only images of the gallery and the test fold are served
Interactive API docs at /docs.

Detection (scripts/pill_detector.py): each uploaded photo goes through the pill detector first,
so a photo of a pill on a table works too; the pill is cropped and padded with black like the
dataset's crops. Close-ups, and photos where no pill is found, are used whole. --no_detector
turns it off.

The server binds to 127.0.0.1 by default. To use it from another machine, go through an
SSH tunnel or a private network such as Tailscale rather than exposing it publicly.
This is a research demo, not a medical device: never use it to decide what medication to take.
"""
import argparse
import base64
import io
import random
import sys
import threading
from pathlib import Path
from urllib.parse import quote

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))

import pandas as pd  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

from pill_detector import PillDetector, open_photo  # noqa: E402
from pill_search import PillSearcher  # noqa: E402

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
DISCLAIMER = "Research demo, not a medical device. Do not use it to identify medication for real use."
DATA_ROOT = PROJECT / "datasets/ePillID/ePillID_data"
TEST_CSV = DATA_ROOT / "folds/pilltypeid_nih_sidelbls0.01_metric_5folds/base/pilltypeid_nih_sidelbls0.01_metric_5folds_4.csv"
PAGE = PROJECT / "scripts/web/index.html"
SCENES = PROJECT / "datasets/pill_detection/e2e"      # scripts/make_detection_data.py


def image_url(path):
    return "/image?path=" + quote(path)


def data_url(img, size=224):
    """Small JPEG of a crop, inline, so the page can show what was identified."""
    img = img.copy()
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def create_app(searcher: PillSearcher, detector: PillDetector | None = None) -> FastAPI:
    app = FastAPI(title="MedicineAI pill identification",
                  description="Identify a pill type from a front and/or back photo. " + DISCLAIMER,
                  version="1.2")
    lock = threading.Lock()          # one TensorRT execution context: serialize GPU work
    image_root = (DATA_ROOT / "classification_data").resolve()

    # held-out test pairs for /example, and the allow-list of servable images
    test = pd.read_csv(TEST_CSV)
    pairs = []
    for label, g in test.groupby("pilltype_id"):
        fronts, backs = g[g["is_front"]]["image_path"].tolist(), g[~g["is_front"]]["image_path"].tolist()
        pairs += [(label, f, b) for f in fronts for b in backs]
    servable = set(searcher.gallery["image_path"]) | set(test["image_path"])

    # scene pairs for /example?scene=true (only when the e2e set exists and the detector is on)
    scene_pairs, scene_files = [], set()
    if detector is not None and (SCENES / "labels.json").exists():
        import json
        labels = json.loads((SCENES / "labels.json").read_text())
        label_of = {sc["file"]: sc["pilltype_id"] for sc in labels["scenes"]}
        scene_pairs = [(label_of[a], a, b) for a, b in labels["pairs"]]
        scene_files = set(label_of)

    def detect_and_identify(photos, k, detect=True):
        crops = []
        if detector is not None and detect:
            for i, photo in enumerate(photos):
                crop, info = detector.crop(photo)
                photos[i] = crop
                crops.append({**info, "crop_url": data_url(crop)})
        out = searcher.identify(photos, k=k)
        if crops:
            out["detection"] = crops
            out["elapsed_ms"] = round(out["elapsed_ms"] + sum(c["detect_ms"] for c in crops), 1)
        return out

    def with_urls(out):
        for r in out["results"]:
            r["reference_image_url"] = image_url(r["best_matching_reference"])
        out["disclaimer"] = DISCLAIMER
        return out

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE.read_text()

    @app.get("/health")
    def health():
        return {"status": "ok", "gallery_vectors": int(searcher.index.ntotal),
                "pill_types": int(len(searcher.types)), "backend": searcher.meta.get("backend"),
                "drug_names": len(searcher.names), "detector": detector is not None}

    @app.post("/identify")
    def identify(front: UploadFile = File(...), back: UploadFile | None = File(None), k: int = Form(5),
                 detect: bool = Form(True)):
        if not 1 <= k <= 50:
            raise HTTPException(422, "k must be between 1 and 50")
        photos = []
        for upload in (front, back):
            if upload is None:
                continue
            data = upload.file.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"{upload.filename}: file larger than 10 MB")
            photos.append(io.BytesIO(data))
        try:
            photos = [open_photo(p) for p in photos]
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "could not read the uploaded file as an image")
        with lock:
            out = detect_and_identify(photos, k, detect)
        return with_urls(out)

    @app.get("/example")
    def example(k: int = 5, scene: bool = False):
        if not 1 <= k <= 50:
            raise HTTPException(422, "k must be between 1 and 50")
        if scene:
            if not scene_pairs:
                raise HTTPException(404, "no scene photos (run scripts/make_detection_data.py) or detector off")
            label, f, b = random.choice(scene_pairs)
            with lock:
                out = detect_and_identify([open_photo(SCENES / "images" / f), open_photo(SCENES / "images" / b)], k)
            out["query_image_urls"] = ["/scene?file=" + quote(f), "/scene?file=" + quote(b)]
        else:
            label, f, b = random.choice(pairs)
            with lock:
                out = searcher.identify([image_root / f, image_root / b], k=k)
            out["query_image_urls"] = [image_url(f), image_url(b)]
        ndc = searcher.ndc[label]
        drug = searcher.names.get(ndc, {})
        out["truth"] = {"pilltype_id": label, "ndc_product": ndc, "name": drug.get("name", ""),
                        "strength": drug.get("strength", ""), "labeler": drug.get("labeler", "")}
        out["truth_rank"] = next((r["rank"] for r in out["results"] if r["pilltype_id"] == label), None)
        return with_urls(out)

    @app.get("/scene")
    def scene_image(file: str):
        if file not in scene_files:
            raise HTTPException(404, "unknown scene")
        return FileResponse(SCENES / "images" / file, media_type="image/jpeg",
                            headers={"Cache-Control": "max-age=86400"})

    @app.get("/image")
    def image(path: str):
        if path not in servable:
            raise HTTPException(404, "unknown image")
        full = (image_root / path).resolve()
        if image_root not in full.parents or not full.is_file():
            raise HTTPException(404, "unknown image")
        return FileResponse(full, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--pytorch", action="store_true", help="use the PyTorch checkpoint instead of TensorRT")
    ap.add_argument("--detector", default=str(PROJECT / "classification_results/detector/best_model.pth"))
    ap.add_argument("--no_detector", action="store_true", help="identify uploads as they are, without cropping")
    args = ap.parse_args()

    searcher = PillSearcher(args.run_dir, use_pytorch=args.pytorch)
    detector = None
    if not args.no_detector:
        detector = PillDetector(args.detector)
        detector.crop(Image.new("RGB", (640, 480)))      # warm-up (CUDA init)
    uvicorn.run(create_app(searcher, detector), host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
