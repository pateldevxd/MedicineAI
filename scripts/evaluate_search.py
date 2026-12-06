#!/usr/bin/env python3
"""Check the deployed search pipeline (pill_search.PillSearcher + FAISS gallery) against
the benchmark evaluator on the held-out fold.

Builds exactly the benchmark's simulated front+back query pairs (create_simul_query_pairids)
from the test fold, scores them through PillSearcher's own code path, and reports top-1 /
top-5. These should match scripts/evaluate_holdout.py (89.3% / 99.8% for the epoch-110
model), which shows that the search tool reproduces the measured accuracy.

Usage:
    python scripts/evaluate_search.py classification_results/<run_dir> [--fold 4] [--pytorch]
Writes <run_dir>/gallery/search_eval_fold<k>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code/ePillID-benchmark/src"))
sys.path.insert(0, str(PROJECT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from metric_test_eval import create_simul_query_pairids  # noqa: E402
from pill_search import PillSearcher, load_image, l2_normalize  # noqa: E402

FOLDS = "folds/pilltypeid_nih_sidelbls0.01_metric_5folds/base"
PREFIX = "pilltypeid_nih_sidelbls0.01_metric_5folds"


def topk_acc(scores, truth, k):
    top = np.argsort(-scores, axis=1)[:, :k]
    return float((top == truth[:, None]).any(axis=1).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--fold", type=int, default=4)
    ap.add_argument("--data_root", default=str(PROJECT / "datasets/ePillID/ePillID_data"))
    ap.add_argument("--pytorch", action="store_true")
    args = ap.parse_args()
    root = Path(args.data_root)

    searcher = PillSearcher(args.run_dir, use_pytorch=args.pytorch)
    test = pd.read_csv(root / FOLDS / f"{PREFIX}_{args.fold}.csv")
    type_idx = {t: i for i, t in enumerate(searcher.types)}
    truth = np.array([type_idx[t] for t in test["pilltype_id"]])

    t0 = time.time()
    imgs = torch.stack([load_image(root / "classification_data" / p) for p in test["image_path"]])
    emb = np.concatenate([l2_normalize(searcher.embed(c)) for c in imgs.split(32)])
    scores, _ = searcher.type_scores(emb)
    secs = time.time() - t0

    pairs, _ = create_simul_query_pairids(torch.as_tensor(truth), torch.as_tensor(test["is_front"].to_numpy()))
    pairs = pairs.numpy()
    pair_truth = truth[pairs[:, 0]]
    pair_scores = (scores[pairs[:, 0]] + scores[pairs[:, 1]]) / 2      # post_mean

    res = {
        "fold": args.fold, "n_images": len(test), "n_pairs": int(len(pairs)),
        "backend": "pytorch" if args.pytorch else "tensorrt",
        "two_sided_top1": topk_acc(pair_scores, pair_truth, 1),
        "two_sided_top5": topk_acc(pair_scores, pair_truth, 5),
        "pair_first_photo_top1": topk_acc(scores[pairs[:, 0]], pair_truth, 1),
        "pair_second_photo_top1": topk_acc(scores[pairs[:, 1]], pair_truth, 1),
        "single_photo_top1_all_images": topk_acc(scores, truth, 1),
        "single_photo_top5_all_images": topk_acc(scores, truth, 5),
        "seconds_total": round(secs, 1),
    }
    out = Path(args.run_dir) / "gallery" / f"search_eval_fold{args.fold}.json"
    out.write_text(json.dumps(res, indent=2))
    for k, v in res.items():
        print(f"  {k:30s} {v:.4f}" if isinstance(v, float) else f"  {k:30s} {v}")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
