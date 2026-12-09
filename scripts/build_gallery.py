#!/usr/bin/env python3
"""Build the reference gallery: embed every ePillID reference image with the fine-tuned
model and store the L2-normalized embeddings in a FAISS inner-product index (cosine).

Usage:
    python scripts/build_gallery.py classification_results/<run_dir> [--pytorch]
Writes <run_dir>/gallery/{index.faiss, gallery.csv, meta.json}. <run_dir> can also be an
ensemble directory (see pill_search.load_ensemble).
Rows of gallery.csv line up with the index: row i is vector i.
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))

import faiss  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from export_onnx import default_engine  # noqa: E402
from pill_search import load_ensemble, load_image, make_embedder, l2_normalize  # noqa: E402

FOLDS = "folds/pilltypeid_nih_sidelbls0.01_metric_5folds/base"
PREFIX = "pilltypeid_nih_sidelbls0.01_metric_5folds"


class Images(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return load_image(self.paths[i])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--data_root", default=str(PROJECT / "datasets/ePillID/ePillID_data"))
    ap.add_argument("--engine", help="engine inside run_dir (default: export/embedding_<backbone>_fp16.engine)")
    ap.add_argument("--pytorch", action="store_true", help="embed with the PyTorch checkpoint instead")
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    root = Path(args.data_root)
    df = pd.read_csv(root / FOLDS / f"{PREFIX}_all.csv")
    ref = df[df["is_ref"]].reset_index(drop=True)
    paths = [str(root / "classification_data" / p) for p in ref["image_path"]]
    print(f"{len(ref)} reference images of {ref['pilltype_id'].nunique()} pill types")

    spec = load_ensemble(args.run_dir)
    if spec is None:
        args.engine = args.engine or default_engine(args.run_dir)
    embed = make_embedder(args.run_dir, engine=args.engine, use_pytorch=args.pytorch)
    loader = DataLoader(Images(paths), batch_size=args.batch_size, num_workers=2)
    t0 = time.time()
    chunks = [l2_normalize(embed(batch)) for batch in loader]
    emb = np.concatenate(chunks).astype(np.float32)
    secs = time.time() - t0

    index = faiss.IndexFlatIP(emb.shape[1])     # exact cosine search on normalized vectors
    index.add(emb)

    out = Path(args.run_dir) / "gallery"
    out.mkdir(exist_ok=True)
    faiss.write_index(index, str(out / "index.faiss"))
    ref[["pilltype_id", "label_code_id", "prod_code_id", "is_front", "image_path"]].to_csv(
        out / "gallery.csv", index=False)
    meta = {
        "backend": ("pytorch" if args.pytorch else "tensorrt") + (
            f" ensemble of {len(spec['run_dirs'])}, tta {spec.get('tta', 'none')}" if spec else
            ("" if args.pytorch else f" ({args.engine})")),
        "n_vectors": int(index.ntotal), "dim": int(emb.shape[1]),
        "n_pill_types": int(ref["pilltype_id"].nunique()),
        "index": "faiss.IndexFlatIP over L2-normalized embeddings (cosine), exact search",
        "embed_seconds": round(secs, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"embedded in {secs:.1f} s ({len(ref) / secs:.0f} img/s incl. JPEG decoding) -> {out}")


if __name__ == "__main__":
    main()
