#!/usr/bin/env python3
"""Export the trained embedding network (ResNet backbone + GAvP + embedding MLP) to ONNX.

Only the embedding branch is exported: retrieval compares 2048-d embeddings against
the reference gallery, so the classification/ArcFace heads (training-only) are dropped.
The batch dimension is dynamic so one engine serves single queries and gallery batches.

Usage:
    python scripts/export_onnx.py classification_results/<run_dir> [--checkpoint best_model.pth]
Writes <run_dir>/export/embedding_<backbone>.onnx (+ a small JSON with export metadata);
the backbone (resnet50, resnet101, ...) is read from the run's config.json.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code/ePillID-benchmark/src"))

import torch  # noqa: E402

from models.embedding_model import EmbeddingModel  # noqa: E402
from models.multihead_model import MultiheadModel  # noqa: E402

FOLDS = "folds/pilltypeid_nih_sidelbls0.01_metric_5folds/base"
IMG_SIZE = 224


def run_network(run_dir):
    """Backbone the run was trained with (config.json), resnet50 for older runs."""
    cfg = Path(run_dir) / "config.json"
    return json.loads(cfg.read_text()).get("appearance_network", "resnet50") if cfg.exists() else "resnet50"


def default_engine(run_dir, precision="fp16"):
    """Engine path inside run_dir, as written by scripts/build_trt_engine.sh."""
    return f"export/embedding_{run_network(run_dir)}_{precision}.engine"


def load_embedding_model(run_dir, checkpoint, data_root):
    # LabelEncoder pickle was created with scikit-learn 0.19
    import sklearn.preprocessing._label as _label
    sys.modules["sklearn.preprocessing.label"] = _label
    with open(Path(data_root) / FOLDS / "label_encoder.pickle", "rb") as f:
        n_classes = len(pickle.load(f).classes_)
    model = MultiheadModel(
        EmbeddingModel(network=run_network(run_dir), pooling="GAvP", dropout_p=0.0, cont_dims=2048, pretrained=False),
        n_classes, train_with_side_labels=True)
    state = torch.load(Path(run_dir) / checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--checkpoint", default="best_model.pth")
    ap.add_argument("--data_root", default=str(PROJECT / "datasets/ePillID/ePillID_data"))
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    out_dir = Path(args.run_dir) / "export"
    out_dir.mkdir(exist_ok=True)
    onnx_path = out_dir / f"embedding_{run_network(args.run_dir)}.onnx"

    emb_model = load_embedding_model(args.run_dir, args.checkpoint, args.data_root).embedding_model
    dummy = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        torch.onnx.export(
            emb_model, dummy, str(onnx_path),
            input_names=["image"], output_names=["embedding"],
            dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}},
            opset_version=args.opset, do_constant_folding=True, dynamo=False)

    meta = {
        "source_checkpoint": str(Path(args.run_dir) / args.checkpoint),
        "network": run_network(args.run_dir),
        "onnx": onnx_path.name,
        "opset": args.opset,
        "input": {"name": "image", "shape": ["batch", 3, IMG_SIZE, IMG_SIZE], "dtype": "float32",
                  "preprocessing": "RGB, /255, ImageNet mean/std normalization"},
        "output": {"name": "embedding", "shape": ["batch", 2048], "similarity": "cosine"},
    }
    (out_dir / "export_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
