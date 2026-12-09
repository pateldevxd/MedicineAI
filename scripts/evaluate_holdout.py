#!/usr/bin/env python3
"""Evaluate a trained checkpoint on the held-out ePillID test fold with the benchmark's own evaluator.

Uses exactly the same protocol as validation during training (MetricEmbeddingEvaluator,
cosine similarity, simulated two-sided front+back query pairs, post_mean aggregation),
so the numbers are directly comparable with the validation curve. Results are written
to <run_dir>/holdout_fold<k>_metrics[_trt_<precision>].json; nothing outside the run directory is touched.

With --engine, the embeddings come from a TensorRT engine (see scripts/build_trt_engine.sh)
instead of the PyTorch checkpoint, to verify that the optimized model keeps its accuracy.

Usage:
    python scripts/evaluate_holdout.py classification_results/<run_dir> [--checkpoint best_model.pth] [--fold 4]
    python scripts/evaluate_holdout.py classification_results/<run_dir> --engine export/embedding_resnet50_fp16.engine
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SRC = PROJECT / "code/ePillID-benchmark/src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(PROJECT / "scripts"))
os.environ.setdefault("MEDICINEAI_LOG_DIR", str(Path("/tmp") / "medicineai_eval_logs"))

import pickle  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# LabelEncoder pickle was created with scikit-learn 0.19
import sklearn.preprocessing._label as _label  # noqa: E402
sys.modules["sklearn.preprocessing.label"] = _label

from models.embedding_model import EmbeddingModel  # noqa: E402
from models.multihead_model import MultiheadModel  # noqa: E402
from metric_test_eval import MetricEmbeddingEvaluator  # noqa: E402
from sanitytest_eval import create_eval_dataloaders  # noqa: E402
from multihead_trainer import torch_transform  # noqa: E402

FOLDS = "folds/pilltypeid_nih_sidelbls0.01_metric_5folds/base"
PREFIX = "pilltypeid_nih_sidelbls0.01_metric_5folds"


def run_network(run_dir):
    """Backbone the run was trained with (config.json), resnet50 for older runs."""
    cfg = Path(run_dir) / "config.json"
    return json.loads(cfg.read_text()).get("appearance_network", "resnet50") if cfg.exists() else "resnet50"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--checkpoint", default="best_model.pth", help="file inside run_dir (state_dict)")
    ap.add_argument("--data_root", default=str(PROJECT / "datasets/ePillID/ePillID_data"))
    ap.add_argument("--val_fold", type=int, default=3, help="excluded from the reference gallery like in training")
    ap.add_argument("--fold", type=int, default=4, help="held-out test fold")
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--engine", help="TensorRT engine file inside run_dir; replaces the PyTorch model")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    root = Path(args.data_root)
    img_root = root / "classification_data"

    with open(root / FOLDS / "label_encoder.pickle", "rb") as f:
        label_encoder = pickle.load(f)

    all_df = pd.read_csv(root / FOLDS / f"{PREFIX}_all.csv")
    val_df = pd.read_csv(root / FOLDS / f"{PREFIX}_{args.val_fold}.csv")
    test_df = pd.read_csv(root / FOLDS / f"{PREFIX}_{args.fold}.csv")
    for df in (all_df, val_df, test_df):
        df["image_path"] = df["image_path"].apply(lambda p: str(img_root / p))

    # same gallery construction as train_nocv.py: reference images not in val/test folds
    excluded = set(val_df["image_path"]) | set(test_df["image_path"])
    ref_df = all_df[~all_df["image_path"].isin(excluded) & all_df["is_ref"]]
    print(f"reference gallery: {len(ref_df)} images | test fold {args.fold}: {len(test_df)} consumer images, "
          f"{test_df['label'].nunique()} pill types")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.engine:
        from trt_embedder import TRTEmbedder, TRTMultiheadAdapter
        model = TRTMultiheadAdapter(TRTEmbedder(run_dir / args.engine), len(label_encoder.classes_))
    else:
        model = MultiheadModel(
            EmbeddingModel(network=run_network(run_dir), pooling="GAvP", dropout_p=0.0, cont_dims=2048, pretrained=False),
            len(label_encoder.classes_), train_with_side_labels=True)
        state = torch.load(run_dir / args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()

    eval_loader, _ = create_eval_dataloaders(test_df, label_encoder, torch_transform, "label", args.batch_size)
    ref_loader, _ = create_eval_dataloaders(ref_df, label_encoder, torch_transform, "label", args.batch_size)

    evaluator = MetricEmbeddingEvaluator(model, simul_sidepairs=True, sidepairs_agg_method="post_mean",
                                         metric_evaluator_type="cosine")
    t0 = time.time()
    metrics, _ = evaluator.eval_model(device, {"ref": ref_loader, "eval": eval_loader},
                                      do_pr_metrics=True, add_single_side_eval=True)
    plt.close("all")

    scalar = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
    out = {
        "run_dir": str(run_dir),
        "checkpoint": args.engine or args.checkpoint,
        "backend": "tensorrt" if args.engine else "pytorch",
        "test_fold": args.fold,
        "val_fold_excluded_from_gallery": args.val_fold,
        "n_test_images": int(len(test_df)),
        "n_reference_images": int(len(ref_df)),
        "protocol": "MetricEmbeddingEvaluator, cosine, simulated two-sided pairs, post_mean; "
                    "f_/b_ prefixes = front-only / back-only single-image queries",
        "seconds": round(time.time() - t0, 1),
        "metrics": scalar,
    }
    suffix = f"_trt_{Path(args.engine).stem.rsplit('_', 1)[-1]}" if args.engine else ""
    out_path = run_dir / f"holdout_fold{args.fold}_metrics{suffix}.json"
    out_path.write_text(json.dumps(out, indent=2))

    keys = ["top1-acc", "top5-acc", "map", "micro-ap", "f_top1-acc", "b_top1-acc"]
    print("\nHELD-OUT TEST RESULTS")
    for k in keys:
        if k in scalar:
            print(f"  {k:12s} {scalar[k]:.4f}")
    print(f"\nwritten: {out_path}")


if __name__ == "__main__":
    main()
