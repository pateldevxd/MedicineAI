#!/usr/bin/env python3
"""Identify a pill from one or two photos (front and/or back) with the fine-tuned model.

Pipeline: photo -> resize/center-crop 224 -> embedding network (TensorRT fp16 engine,
or the PyTorch checkpoint with --pytorch) -> L2-normalized 2048-d embedding -> exact
cosine search over the reference gallery (FAISS IndexFlatIP, built by
scripts/build_gallery.py) -> per pill type, the best-matching reference image ->
with two photos, the mean of the front and back scores. This is the same scoring as
the benchmark evaluator (cosine, max over a type's references, post_mean over sides).
Drug names come from the FDA NDC directory (data/pill_names.csv, built by
scripts/build_ndc_names.py).

Usage:
    python scripts/pill_search.py front.jpg [back.jpg] --run_dir classification_results/<run_dir> [-k 5]

--run_dir can also be an ensemble directory (ensemble.json listing run directories and
test-time augmentation, plus its own gallery), e.g. classification_results/ensemble_resnet101x2_rot4.

Photos should show a single pill, roughly centered and filling most of the frame, like
the ePillID consumer images (which are segmented 224x224 crops).
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code/ePillID-benchmark/src"))
sys.path.insert(0, str(PROJECT / "scripts"))

import faiss  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torchvision.transforms as T  # noqa: E402
from PIL import Image  # noqa: E402

IMG_SIZE = 224
NAMES_CSV = PROJECT / "data/pill_names.csv"      # built by scripts/build_ndc_names.py (FDA NDC directory)
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# identical to the benchmark's torch_transform for its 224x224 crops; other sizes are
# resized (shorter side) and center-cropped first
preprocess = T.Compose([
    T.Resize(IMG_SIZE),
    T.CenterCrop(IMG_SIZE),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def load_image(image):
    """A path, file object or PIL image -> normalized tensor; EXIF rotation applied."""
    from PIL import ImageOps
    img = image if isinstance(image, Image.Image) else Image.open(image)
    return preprocess(ImageOps.exif_transpose(img).convert("RGB"))


ENSEMBLE_FILE = "ensemble.json"


def load_ensemble(run_dir):
    """An ensemble directory holds ensemble.json: {"run_dirs": [...], "tta": "none"|"rot4"}
    (run_dirs relative to the project) and its own gallery/. None for a single run."""
    f = Path(run_dir) / ENSEMBLE_FILE
    return json.loads(f.read_text()) if f.exists() else None


def tta_views(x, tta):
    """Same views as scripts/evaluate_ensemble.py: rot4 = 0/90/180/270 degree rotations."""
    if tta == "none":
        return [x]
    if tta == "rot4":
        return [torch.rot90(x, k, dims=(2, 3)) for k in range(4)]
    raise ValueError(f"unsupported tta {tta!r}")


def make_ensemble_embedder(spec, use_pytorch=False):
    """Embed like evaluate_ensemble.EnsembleTTA: per model, the normalized mean of its
    normalized embeddings over the TTA views; models concatenated and scaled by
    1/sqrt(n), so the cosine of two ensemble embeddings is the mean of the models' cosines."""
    import torch.nn.functional as F
    members = [make_embedder(PROJECT / d, use_pytorch=use_pytorch) for d in spec["run_dirs"]]
    tta = spec.get("tta", "none")

    @torch.no_grad()
    def embed(x):
        x = x.cuda()
        views = tta_views(x, tta)
        n = len(x)
        parts = []
        for m in members:
            e = F.normalize(m(torch.cat(views)).float(), dim=1)          # (views*n, d)
            e = e.view(len(views), n, -1).mean(0)
            parts.append(F.normalize(e, dim=1))
        return torch.cat(parts, dim=1) / len(parts) ** 0.5
    return embed


def make_embedder(run_dir, engine=None, use_pytorch=False,
                  checkpoint="best_model.pth"):
    """Return a callable: normalized image batch (N,3,224,224) -> embeddings (N,d) on GPU.
    For an ensemble directory (see load_ensemble), the concatenated ensemble embedding."""
    run_dir = Path(run_dir)
    spec = load_ensemble(run_dir)
    if spec is not None:
        return make_ensemble_embedder(spec, use_pytorch=use_pytorch)
    if not use_pytorch:
        from trt_embedder import TRTEmbedder
        from export_onnx import default_engine
        return TRTEmbedder(run_dir / (engine or default_engine(run_dir)))
    from export_onnx import load_embedding_model
    model = load_embedding_model(run_dir, checkpoint, PROJECT / "datasets/ePillID/ePillID_data")
    model = model.embedding_model.cuda().eval()

    @torch.no_grad()
    def embed(x):
        return model(x.cuda()).float()
    return embed


def l2_normalize(emb):
    emb = emb.detach().float().cpu().numpy() if torch.is_tensor(emb) else np.asarray(emb, np.float32)
    return emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-12)


class PillSearcher:
    def __init__(self, run_dir, use_pytorch=False, engine=None):
        gallery_dir = Path(run_dir) / "gallery"
        self.index = faiss.read_index(str(gallery_dir / "index.faiss"))
        self.gallery = pd.read_csv(gallery_dir / "gallery.csv")
        if self.index.ntotal != len(self.gallery):
            raise RuntimeError("index and gallery.csv are out of sync; rebuild with build_gallery.py")
        self.meta = json.loads((gallery_dir / "meta.json").read_text())
        self.types, self.type_of_row = np.unique(self.gallery["pilltype_id"].to_numpy(), return_inverse=True)
        # NDC product code (labeler-product) per type; NIH pill types have hash ids, so build it from the codes
        codes = self.gallery.groupby("pilltype_id")[["label_code_id", "prod_code_id"]].first()
        self.ndc = {t: f"{int(r.label_code_id):05d}-{int(r.prod_code_id):04d}" for t, r in codes.iterrows()}
        # drug names per NDC product (optional)
        self.names = {}
        if NAMES_CSV.exists():
            names = pd.read_csv(NAMES_CSV, dtype=str).fillna("")
            self.names = {r["ndc_product"]: r for r in names.to_dict("records")}
        self.embed = make_embedder(run_dir, engine=engine, use_pytorch=use_pytorch)

    def type_scores(self, emb):
        """(n, 2048) normalized query embeddings -> (n, n_types) cosine score of each pill
        type's best-matching reference image. Exact search over the whole gallery."""
        sims, rows = self.index.search(np.ascontiguousarray(emb, dtype=np.float32), self.index.ntotal)
        scores = np.full((len(emb), len(self.types)), -np.inf, dtype=np.float32)
        best_row = np.zeros((len(emb), len(self.types)), dtype=np.int64)
        for q in range(len(emb)):
            t = self.type_of_row[rows[q]]
            # results are sorted by similarity, so the first hit per type is its max
            first = np.unique(t, return_index=True)[1]
            scores[q, t[first]] = sims[q, first]
            best_row[q, t[first]] = rows[q, first]
        return scores, best_row

    def identify(self, images, k=5):
        """images: list of 1 or 2 photos (paths, file objects or PIL images) of the same pill.
        Returns the top-k pill types with scores and their best-matching reference image."""
        if not 1 <= len(images) <= 2:
            raise ValueError("give one photo, or two (front and back) of the same pill")
        t0 = time.perf_counter()
        batch = torch.stack([load_image(im) for im in images])
        emb = l2_normalize(self.embed(batch))
        scores, best_row = self.type_scores(emb)
        combined = scores.mean(axis=0)                     # post_mean over the two sides
        top = np.argsort(-combined)[:k]
        results = []
        for rank, t in enumerate(top, 1):
            per_photo = [float(s) for s in scores[:, t]]
            ref = self.gallery.iloc[best_row[int(np.argmax(scores[:, t])), t]]
            ndc = self.ndc[self.types[t]]
            drug = self.names.get(ndc, {})
            results.append({
                "rank": rank,
                "pilltype_id": str(self.types[t]),
                "ndc_product": ndc,
                "name": drug.get("name", ""),
                "generic_name": drug.get("generic_name", ""),
                "strength": drug.get("strength", ""),
                "dosage_form": drug.get("dosage_form", ""),
                "labeler": drug.get("labeler", ""),
                "score": round(float(combined[t]), 4),
                "score_per_photo": [round(s, 4) for s in per_photo],
                "best_matching_reference": str(ref["image_path"]),
            })
        return {"results": results, "n_photos": len(images),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+", help="one photo, or front and back photos of the same pill")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--pytorch", action="store_true", help="use the PyTorch checkpoint instead of TensorRT")
    ap.add_argument("--json", action="store_true", help="print the raw JSON result")
    args = ap.parse_args()

    searcher = PillSearcher(args.run_dir, use_pytorch=args.pytorch)
    searcher.identify(args.photos[:1], k=1)                # warm-up (CUDA/TensorRT init)
    out = searcher.identify(args.photos, k=args.k)
    if args.json:
        print(json.dumps(out, indent=2))
        return
    print(f"{out['n_photos']} photo(s), {out['elapsed_ms']} ms, gallery of "
          f"{searcher.index.ntotal} reference images / {len(searcher.types)} pill types\n")
    print(f"{'rank':<5}{'score':>6}  {'NDC product':<12}{'drug (FDA NDC directory)':<34}labeler")
    for r in out["results"]:
        drug = " ".join(x for x in (r["name"], r["strength"]) if x) or "(no FDA record)"
        drug = drug if len(drug) <= 32 else drug[:29] + "..."
        print(f"{r['rank']:<5}{r['score']:>6.3f}  {r['ndc_product']:<12}{drug:<34}{r['labeler'][:30]}")
    print("\nResearch demo, not a medical device: confirm any pill with a pharmacist.")


if __name__ == "__main__":
    main()
