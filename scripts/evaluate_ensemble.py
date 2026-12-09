#!/usr/bin/env python3
"""Held-out evaluation of a model ensemble and/or test-time augmentation (TTA).

Same protocol as evaluate_holdout.py (benchmark MetricEmbeddingEvaluator, cosine
similarity, simulated two-sided pairs, post_mean), but the embedding of an image is:

  * TTA: the mean of the L2-normalised embeddings of several views of the image
    (rot4 = 0/90/180/270 degree rotations, rot4flip = those plus their mirror images).
    Pills lie at arbitrary angles, so averaging over rotations removes orientation noise.
  * Ensemble: the concatenation of each model's L2-normalised (TTA) embedding,
    scaled by 1/sqrt(n_models). Cosine similarity of the concatenation equals the
    mean of the per-model cosine similarities.

The fold CSVs contain consumer photos only, so all models share the same reference
gallery and can be combined, whatever their validation fold was.

Usage:
    python scripts/evaluate_ensemble.py RUN_DIR [RUN_DIR ...] [--tta none|rot4|rot4flip] [--out results.json]
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code/ePillID-benchmark/src"))
os.environ.setdefault("MEDICINEAI_LOG_DIR", str(Path("/tmp") / "medicineai_eval_logs"))

import pickle  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import sklearn.preprocessing._label as _label  # noqa: E402
sys.modules["sklearn.preprocessing.label"] = _label  # label encoder pickled with scikit-learn 0.19

from models.embedding_model import EmbeddingModel  # noqa: E402
from models.multihead_model import MultiheadModel  # noqa: E402
from metric_test_eval import MetricEmbeddingEvaluator  # noqa: E402
from sanitytest_eval import create_eval_dataloaders  # noqa: E402
from multihead_trainer import torch_transform  # noqa: E402

FOLDS = "folds/pilltypeid_nih_sidelbls0.01_metric_5folds/base"
PREFIX = "pilltypeid_nih_sidelbls0.01_metric_5folds"


def views(x, tta):
    if tta == "none":
        return [x]
    out = [torch.rot90(x, k, dims=(2, 3)) for k in range(4)]
    if tta == "rot4flip":
        out += [torch.flip(v, dims=(3,)) for v in out]
    return out


class EnsembleTTA:
    """Stand-in for MultiheadModel inside MetricEmbeddingEvaluator."""

    def __init__(self, models, n_original_classes, tta):
        self.models, self.n, self.tta = models, n_original_classes, tta

    def eval(self):
        for m in self.models:
            m.eval()
        return self

    @torch.no_grad()
    def get_embedding(self, x, **kwargs):
        parts = []
        for m in self.models:
            with torch.autocast("cuda", dtype=torch.float16):
                embs = [F.normalize(m.get_embedding(v).float(), dim=1) for v in views(x, self.tta)]
            parts.append(F.normalize(torch.stack(embs).mean(0), dim=1))
        return torch.cat(parts, dim=1) / len(parts) ** 0.5

    def get_original_n_classes(self):
        return self.n


def batch_key(x):
    return hashlib.sha1(x.detach().cpu().numpy().tobytes()).hexdigest()


class CachedEmbeddings:
    """Embeddings computed up front, so the networks can be freed before the metrics.

    On the 8 GB Jetson, holding five networks while the evaluator builds its
    precision-recall tables runs out of memory. Batches are looked up by content.
    """

    def __init__(self, ensemble, loaders, device):
        self.n = ensemble.get_original_n_classes()
        self.cache = {}
        for loader in loaders:
            for batch in loader:
                x = batch["image"].to(device)
                self.cache[batch_key(x)] = ensemble.get_embedding(x).cpu()

    def eval(self):
        return self

    def get_embedding(self, x, **kwargs):
        return self.cache[batch_key(x)].to(x.device)

    def get_original_n_classes(self):
        return self.n


def run_network(run_dir):
    """Backbone the run was trained with (config.json), resnet50 for older runs."""
    cfg = Path(run_dir) / "config.json"
    return json.loads(cfg.read_text()).get("appearance_network", "resnet50") if cfg.exists() else "resnet50"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--checkpoint", default="best_model.pth")
    ap.add_argument("--tta", choices=["none", "rot4", "rot4flip"], default="none")
    ap.add_argument("--data_root", default=str(PROJECT / "datasets/ePillID/ePillID_data"))
    ap.add_argument("--fold", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", help="JSON file for the results")
    args = ap.parse_args()

    root = Path(args.data_root)
    img_root = root / "classification_data"
    with open(root / FOLDS / "label_encoder.pickle", "rb") as f:
        label_encoder = pickle.load(f)
    all_df = pd.read_csv(root / FOLDS / f"{PREFIX}_all.csv")
    test_df = pd.read_csv(root / FOLDS / f"{PREFIX}_{args.fold}.csv")
    for df in (all_df, test_df):
        df["image_path"] = df["image_path"].apply(lambda p: str(img_root / p))
    ref_df = all_df[all_df["is_ref"]]
    print(f"gallery {len(ref_df)} reference images | fold {args.fold}: {len(test_df)} consumer images")

    device = torch.device("cuda:0")
    n_classes = len(label_encoder.classes_)
    models = []
    for rd in args.run_dirs:
        m = MultiheadModel(
            EmbeddingModel(network=run_network(rd), pooling="GAvP", dropout_p=0.0, cont_dims=2048, pretrained=False),
            n_classes, train_with_side_labels=True)
        m.load_state_dict(torch.load(Path(rd) / args.checkpoint, map_location="cpu", weights_only=True), strict=True)
        models.append(m.to(device).eval())

    eval_loader, _ = create_eval_dataloaders(test_df, label_encoder, torch_transform, "label", args.batch_size)
    ref_loader, _ = create_eval_dataloaders(ref_df, label_encoder, torch_transform, "label", args.batch_size)
    t0 = time.time()
    n_models = len(models)
    embedder = CachedEmbeddings(EnsembleTTA(models, n_classes, args.tta), [eval_loader, ref_loader], device)
    print(f"embeddings cached: {len(embedder.cache)} batches, {time.time() - t0:.0f} s", flush=True)
    del models
    gc.collect()
    torch.cuda.empty_cache()
    evaluator = MetricEmbeddingEvaluator(embedder, simul_sidepairs=True,
                                         sidepairs_agg_method="post_mean", metric_evaluator_type="cosine")
    metrics, _ = evaluator.eval_model(device, {"ref": ref_loader, "eval": eval_loader},
                                      do_pr_metrics=True, add_single_side_eval=True)
    plt.close("all")
    scalar = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}

    keys = ["top1-acc", "top5-acc", "map", "f_top1-acc", "b_top1-acc"]
    print(f"\nENSEMBLE x{n_models} | TTA {args.tta} | {time.time() - t0:.0f} s")
    for k in keys:
        print(f"  {k:12s} {scalar[k]:.4f}")
    if args.out:
        Path(args.out).write_text(json.dumps({
            "run_dirs": args.run_dirs, "checkpoint": args.checkpoint, "tta": args.tta,
            "test_fold": args.fold, "n_test_images": len(test_df), "n_reference_images": len(ref_df),
            "metrics": scalar}, indent=2))
        print(f"written: {args.out}")


if __name__ == "__main__":
    main()
