#!/usr/bin/env python3
"""Benchmark embedding inference on-device: PyTorch fp32 vs PyTorch AMP (fp16) vs TensorRT fp16.

Measures model latency (batch 1, i.e. one query photo) and throughput (batch 32, i.e.
gallery indexing) on preprocessed 224x224 inputs already on the GPU, so the numbers
isolate the network itself. Also reports how closely the TensorRT embeddings match
PyTorch fp32 on real test-fold images (cosine similarity).

Usage:
    python scripts/benchmark_inference.py classification_results/<run_dir> \
        [--engine export/embedding_<backbone>_fp16.engine]
Writes <run_dir>/export/inference_benchmark.json.
"""
import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code/ePillID-benchmark/src"))
sys.path.insert(0, str(PROJECT / "scripts"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

from export_onnx import default_engine, load_embedding_model, FOLDS  # noqa: E402
from multihead_trainer import torch_transform  # noqa: E402
from trt_embedder import TRTEmbedder  # noqa: E402

PREFIX = "pilltypeid_nih_sidelbls0.01_metric_5folds"


def time_fn(fn, x, warmup, iters):
    for _ in range(warmup):
        fn(x)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--checkpoint", default="best_model.pth")
    ap.add_argument("--engine", help="engine inside run_dir (default: export/embedding_<backbone>_fp16.engine)")
    ap.add_argument("--data_root", default=str(PROJECT / "datasets/ePillID/ePillID_data"))
    ap.add_argument("--n_images", type=int, default=128, help="test-fold images for the embedding check")
    args = ap.parse_args()
    run_dir, root = Path(args.run_dir), Path(args.data_root)
    device = torch.device("cuda:0")

    model = load_embedding_model(run_dir, args.checkpoint, root).embedding_model.to(device).eval()
    args.engine = args.engine or default_engine(run_dir)
    trt_embedder = TRTEmbedder(run_dir / args.engine)

    @torch.no_grad()
    def pt_fp32(x):
        return model(x)

    @torch.no_grad()
    def pt_amp(x):
        with torch.autocast("cuda", dtype=torch.float16):
            return model(x)

    backends = {"PyTorch fp32": pt_fp32, "PyTorch AMP fp16": pt_amp, "TensorRT fp16": trt_embedder}

    # 1) embedding agreement on real images from the held-out fold
    test_df = pd.read_csv(root / FOLDS / f"{PREFIX}_4.csv").head(args.n_images)
    imgs = torch.stack([torch_transform(Image.open(root / "classification_data" / p).convert("RGB"))
                        for p in test_df["image_path"]]).to(device)
    ref = torch.cat([pt_fp32(c) for c in imgs.split(32)])
    agreement = {}
    for name in ("PyTorch AMP fp16", "TensorRT fp16"):
        emb = torch.cat([backends[name](c).float() for c in imgs.split(32)])
        cos = F.cosine_similarity(emb, ref, dim=1)
        agreement[name] = {"mean_cosine": round(cos.mean().item(), 6), "min_cosine": round(cos.min().item(), 6)}

    # 2) speed
    speed = {}
    for name, fn in backends.items():
        speed[name] = {}
        for bs, warmup, iters in ((1, 20, 200), (32, 5, 30)):
            x = torch.randn(bs, 3, 224, 224, device=device)
            ms = time_fn(fn, x, warmup, iters)
            speed[name][f"batch{bs}"] = {"ms": round(ms, 2), "img_per_s": round(bs * 1000 / ms, 1)}

    result = {
        "device": torch.cuda.get_device_name(0), "host": platform.node(),
        "torch": torch.__version__, "engine": args.engine,
        "note": "median model time on GPU-resident 224x224 inputs; excludes image decoding/preprocessing",
        "embedding_agreement_vs_pytorch_fp32": agreement, "speed": speed,
    }
    (run_dir / "export" / "inference_benchmark.json").write_text(json.dumps(result, indent=2))

    base1 = speed["PyTorch fp32"]["batch1"]["ms"]
    print("| Backend | Latency, 1 image | Throughput, batch 32 | Speed-up (batch 1) |")
    print("|---|---|---|---|")
    for name, s in speed.items():
        print(f"| {name} | {s['batch1']['ms']:.1f} ms | {s['batch32']['img_per_s']:.0f} img/s | "
              f"{base1 / s['batch1']['ms']:.1f}x |")
    print("\nembedding agreement vs PyTorch fp32:", json.dumps(agreement))


if __name__ == "__main__":
    main()
