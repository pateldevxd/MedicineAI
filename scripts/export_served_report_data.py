#!/usr/bin/env python3
"""Report data for the served models and the comparison with the ePillID paper.

Writes docs/report_data/served_models.json (held-out accuracy of each servable model through
the deployed search code, and its median end-to-end search time on this device) and
docs/report_data/paper_comparison.json (the paper's multi-head metric learning results next
to this project's held-out results).

Usage:
    python scripts/export_served_report_data.py [--skip-timing]
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
RESULTS = PROJECT / "classification_results"
OUT = PROJECT / "docs/report_data"
SCRIPT_TEXT = Path(__file__).read_text()

SERVED = [  # (label, directory)
    ("ResNet101", "jetson_resnet101_bs32_amp_202612070137"),
    ("2 ResNet101 + 4 rotations", "ensemble_resnet101x2_rot4"),
]
QUERY = ["fcn_mix_weight/dc_224/1882.jpg", "fcn_mix_weight/dc_224/4149.jpg"]   # a held-out front/back pair

# Usuyama et al., "ePillID Dataset: A Low-Shot Fine-Grained Benchmark for Pill Identification",
# CVPR Workshops 2020, Table 3, multi-head metric learning, both-sides input: mean and sd of the
# holdout metrics of 4-fold cross-validation, in percent.
PAPER = [
    ("Paper: ResNet50", 89.06, 1.05, 94.02, 78.27),
    ("Paper: ResNet101", 90.65, 0.60, 94.99, 79.83),
    ("Paper: ResNet152 + compact bilinear pooling (best)", 92.01, 0.67, 95.76, 81.20),
]
OURS = [  # (label, result file, metrics key)
    ("This work: ResNet101, validation fold 3", "jetson_resnet101_bs32_amp_202612070137/holdout_fold4_metrics.json"),
    ("This work: ResNet101, validation fold 0", "cv_val0_resnet101_bs32_amp/holdout_fold4_metrics.json"),
    ("This work: 2 ResNet101 + 4 rotations", "ensemble2r101_rot4.json"),
    ("This work: 4 ResNet50 + 2 ResNet101 + 4 rotations", "ensemble6_rot4.json"),
]


def write(name, rows, inputs):
    meta = [{"label": "Script", "value": SCRIPT_TEXT, "type": "code", "lang": "python"},
            {"label": "Input", "value": ", ".join(inputs)}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, indent=2))
    print(f"{name}: {len(rows)} rows")


def median_ms(searcher, photos, runs=30, warmup=5):
    for _ in range(warmup):
        searcher.identify(photos)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        searcher.identify(photos)
        times.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(times), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default=str(PROJECT / "datasets/ePillID/ePillID_data"))
    ap.add_argument("--skip-timing", action="store_true")
    args = ap.parse_args()
    photos = [Path(args.data_root) / "classification_data" / p for p in QUERY]

    rows, inputs = [], []
    for label, d in SERVED:
        ev = json.loads((RESULTS / d / "gallery/search_eval_fold4.json").read_text())
        row = {"model": label, "top1": round(ev["two_sided_top1"], 4), "top5": round(ev["two_sided_top5"], 4)}
        if not args.skip_timing:
            from pill_search import PillSearcher
            s = PillSearcher(RESULTS / d)
            row["one_photo_ms"] = median_ms(s, photos[:1])
            row["two_photos_ms"] = median_ms(s, photos)
            del s
        rows.append(row)
        inputs.append(f"classification_results/{d}/gallery/search_eval_fold4.json")
    write("served_models", rows, inputs + [f"timing: median of 30 PillSearcher.identify calls on {QUERY}"])

    rows = [{"model": m, "source": "paper", "top1": round(t / 100, 4), "top1_sd": round(sd / 100, 4),
             "map": round(mp / 100, 4), "micro_ap": round(g / 100, 4)}
            for m, t, sd, mp, g in PAPER]
    cv = json.loads((OUT / "cross_validation.json").read_text())["rows"][-1]
    rows.append({"model": "This work: ResNet50, 4 cross-validation models", "source": "this work",
                 "top1": cv["top1"], "top1_sd": cv["top1_std"], "map": cv["map"], "micro_ap": cv["micro_ap"]})
    for label, f in OURS:
        m = json.loads((RESULTS / f).read_text())["metrics"]
        rows.append({"model": label, "source": "this work", "top1": round(m["top1-acc"], 4), "top1_sd": None,
                     "map": round(m["map"], 4), "micro_ap": round(m["micro-ap"], 4)})
    write("paper_comparison", rows, ["Usuyama et al., CVPR Workshops 2020, Table 3 (multi-head metric learning, both sides)",
                                     "docs/report_data/cross_validation.json"] + [f"classification_results/{f}" for _, f in OURS])


if __name__ == "__main__":
    main()
