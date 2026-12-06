#!/usr/bin/env python3
"""Summarize the cross-validation runs: held-out (fold 4) test metrics per validation fold,
plus mean and standard deviation across folds (the ePillID benchmark's reporting).

Usage:
    python scripts/summarize_cv.py [--results_dir classification_results]
           [--run val3=classification_results/jetson_bs32_amp_202612052116 ...]
By default it uses the main run for validation fold 3 and cv_val<k>_bs32_amp for folds 0-2,
and skips folds that are not finished. Writes <results_dir>/cv_summary.json.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))

from summarize_run import load_epochs  # noqa: E402

MAIN_RUN = "jetson_bs32_amp_202612052116"
KEYS = [("top1-acc", "Top-1"), ("top5-acc", "Top-5"), ("map", "mAP"), ("micro-ap", "micro-AP"),
        ("f_top1-acc", "Front-only top-1"), ("b_top1-acc", "Back-only top-1")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", default=str(PROJECT / "classification_results"))
    ap.add_argument("--run", action="append", default=[], help="valK=<run_dir>; replaces the defaults")
    ap.add_argument("--test_fold", type=int, default=4)
    args = ap.parse_args()
    res = Path(args.results_dir)

    runs = {}
    for spec in args.run:
        name, path = spec.split("=", 1)
        runs[int(name.replace("val", ""))] = Path(path)
    if not runs:
        runs = {k: res / f"cv_val{k}_bs32_amp" for k in (0, 1, 2)}
        runs[3] = PROJECT / "classification_results" / MAIN_RUN

    rows = []
    for val, run in sorted(runs.items()):
        f = run / f"holdout_fold{args.test_fold}_metrics.json"
        if not f.exists():
            print(f"validation fold {val}: not finished ({run.name})")
            continue
        m = json.loads(f.read_text())["metrics"]
        row = {"val_fold": val, "run": run.name}
        if (run / "training_logs.csv").exists():
            epochs, _ = load_epochs(run / "training_logs.csv")
            if epochs:
                best = max(epochs, key=lambda e: epochs[e]["micro_ap"])
                row.update(best_epoch=best, last_epoch=max(epochs), val_top1_at_best=epochs[best]["top1"])
        row.update({k: m[k] for k, _ in KEYS if k in m})
        rows.append(row)

    if not rows:
        raise SystemExit("no finished folds yet")

    summary = {}
    for k, _ in KEYS:
        vals = [r[k] for r in rows if k in r]
        if vals:
            summary[k] = {"mean": statistics.mean(vals), "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                          "n": len(vals)}

    print(f"\nHeld-out test (fold {args.test_fold}), one model per validation fold\n")
    print("| Validation fold | Best epoch | " + " | ".join(lbl for _, lbl in KEYS[:4]) + " |")
    print("|---" * 6 + "|")
    for r in rows:
        print(f"| {r['val_fold']} | {r.get('best_epoch', '-')} | {r['top1-acc']:.1%} | {r['top5-acc']:.1%} | "
              f"{r['map']:.3f} | {r['micro-ap']:.3f} |")
    s = summary
    print(f"| **mean ± std** (n={s['top1-acc']['n']}) | | {s['top1-acc']['mean']:.1%} ± {s['top1-acc']['std']:.1%} | "
          f"{s['top5-acc']['mean']:.1%} ± {s['top5-acc']['std']:.1%} | {s['map']['mean']:.3f} ± {s['map']['std']:.3f} | "
          f"{s['micro-ap']['mean']:.3f} ± {s['micro-ap']['std']:.3f} |")

    out = res / "cv_summary.json"
    out.write_text(json.dumps({"test_fold": args.test_fold, "folds": rows, "summary": summary}, indent=2))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
