#!/usr/bin/env python3
"""Collect the numbers behind the project report into small JSON files.

Every value is read from a result file written by the project's scripts (no numbers are
typed in by hand), except the end-to-end search timings, which this script measures.
Each output is {"rows": [...], "meta": [...]}; meta records this script and the input
file, so a reader can trace each figure.

Usage:
    python scripts/export_report_data.py classification_results/<run_dir> [--out docs/report_data] [--skip-timing]
"""
import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))

import pandas as pd  # noqa: E402

from summarize_run import load_epochs  # noqa: E402

FOLDS = "folds/pilltypeid_nih_sidelbls0.01_metric_5folds/base"
PREFIX = "pilltypeid_nih_sidelbls0.01_metric_5folds"
SCRIPT_TEXT = Path(__file__).read_text()


def write(out_dir, name, rows, inputs):
    meta = [{"label": "Script", "value": SCRIPT_TEXT, "type": "code", "lang": "python"},
            {"label": "Input", "value": ", ".join(inputs)}]
    (out_dir / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, indent=1))
    print(f"{name}: {len(rows)} rows")


def rel(p):
    return str(Path(p).resolve().relative_to(PROJECT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=str(PROJECT / "docs/report_data"))
    ap.add_argument("--data_root", default=str(PROJECT / "datasets/ePillID/ePillID_data"))
    ap.add_argument("--skip-timing", action="store_true")
    args = ap.parse_args()
    run, root, out = Path(args.run_dir), Path(args.data_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # dataset
    all_csv = root / FOLDS / f"{PREFIX}_all.csv"
    test_csv = root / FOLDS / f"{PREFIX}_4.csv"
    df, test = pd.read_csv(all_csv), pd.read_csv(test_csv)
    search = json.loads((run / "gallery/search_eval_fold4.json").read_text())
    write(out, "dataset_summary", [{
        "images": int(len(df)), "pill_types": int(df["pilltype_id"].nunique()),
        "reference_images": int(df["is_ref"].sum()), "consumer_images": int((~df["is_ref"]).sum()),
        "test_images": int(len(test)), "test_pill_types": int(test["pilltype_id"].nunique()),
        "test_pairs": int(search["n_pairs"]),
    }], [rel(all_csv), rel(test_csv), rel(run / "gallery/search_eval_fold4.json")])

    # baseline vs earlier attempt vs this work
    base = pd.read_csv(PROJECT / "features/heldout_evaluation.csv")
    early = {r["evaluation"]: r for r in
             json.loads((PROJECT / "features/trained_model_evaluation/evaluation_metrics.json").read_text())}
    hold = json.loads((run / "holdout_fold4_metrics.json").read_text())
    write(out, "model_comparison", [
        {"model": "Frozen ImageNet ResNet50 + FAISS (baseline)",
         "protocol": "one query per pill type, simpler protocol", "queries": int(len(base)),
         "top1": round(float(base["top1_match"].mean()), 4), "top5": round(float(base["top5_match"].mean()), 4)},
        {"model": "Fine-tuned, earlier attempt (batch 4-8)", "protocol": "two-sided pairs, test fold 4",
         "queries": int(early["two_side_all_pairs"]["queries"]),
         "top1": round(early["two_side_all_pairs"]["top1"], 4), "top5": round(early["two_side_all_pairs"]["top5"], 4)},
        {"model": "Fine-tuned, this work (batch 32, AMP)", "protocol": "two-sided pairs, test fold 4",
         "queries": int(search["n_pairs"]),
         "top1": round(hold["metrics"]["top1-acc"], 4), "top5": round(hold["metrics"]["top5-acc"], 4)},
    ], ["features/heldout_evaluation.csv", "features/trained_model_evaluation/evaluation_metrics.json",
        rel(run / "holdout_fold4_metrics.json")])

    # validation curve
    epochs, _ = load_epochs(run / "training_logs.csv")
    best = max(epochs, key=lambda e: epochs[e]["micro_ap"])
    write(out, "validation_curve", [
        {"epoch": e, "top1": round(m["top1"], 4), "top5": round(m["top5"], 4), "map": round(m["map"], 4),
         "micro_ap": round(m["micro_ap"], 4), "is_best": e == best} for e, m in sorted(epochs.items())
    ], [rel(run / "training_logs.csv")])

    # held-out test: PyTorch and TensorRT
    trt = json.loads((run / "holdout_fold4_metrics_trt_fp16.json").read_text())
    rows = []
    for backend, res in (("PyTorch fp32", hold), ("TensorRT fp16", trt)):
        m = res["metrics"]
        for query, p in (("Front + back", ""), ("Front photo only", "f_"), ("Back photo only", "b_")):
            rows.append({"backend": backend, "query": query, "key": f"{backend} | {query}",
                         "top1": round(m[p + "top1-acc"], 4), "top5": round(m[p + "top5-acc"], 4),
                         "map": round(m[p + "map"], 4), "micro_ap": round(m[p + "micro-ap"], 4)})
    write(out, "holdout_results", rows,
          [rel(run / "holdout_fold4_metrics.json"), rel(run / "holdout_fold4_metrics_trt_fp16.json")])

    # batch-size calibration (measured during the 2026-12-05 diagnosis, recorded in the log)
    log = (PROJECT / "docs/ENGINEERING_LOG.md").read_text()
    cal = re.findall(r"^\| (\d+) \| ([\d.]+) GB \| ([\d.]+) GB \| (\d+) img/s \|$", log, re.M)
    write(out, "batch_calibration", [
        {"batch": int(b), "gpu_peak_gb": float(g), "free_ram_gb": float(f), "img_per_s": int(t)} for b, g, f, t in cal
    ], ["docs/ENGINEERING_LOG.md (table 'Batch | GPU peak | Free system RAM | Throughput')"])

    # inference speed
    bench = json.loads((run / "export/inference_benchmark.json").read_text())
    write(out, "inference_speed", [
        {"backend": name, "latency_ms_batch1": s["batch1"]["ms"], "img_per_s_batch32": s["batch32"]["img_per_s"]}
        for name, s in bench["speed"].items()
    ], [rel(run / "export/inference_benchmark.json")])

    # search tool vs benchmark evaluator
    write(out, "search_check", [
        {"pipeline": "Benchmark evaluator (PyTorch)", "top1": round(hold["metrics"]["top1-acc"], 4),
         "top5": round(hold["metrics"]["top5-acc"], 4), "seconds": hold["seconds"]},
        {"pipeline": "Pill search tool (TensorRT + FAISS)", "top1": round(search["two_sided_top1"], 4),
         "top5": round(search["two_sided_top5"], 4), "seconds": search["seconds_total"]},
    ], [rel(run / "holdout_fold4_metrics.json"), rel(run / "gallery/search_eval_fold4.json")])

    # cross-validation: one model per validation fold, each tested on fold 4
    results = run.parent
    cv_path = results / "cv_summary.json"
    if cv_path.exists():
        cv = json.loads(cv_path.read_text())
        rows = [{"val_fold": f["val_fold"], "label": f"Validation fold {f['val_fold']}", "best_epoch": f["best_epoch"],
                 "top1": round(f["top1-acc"], 4), "top5": round(f["top5-acc"], 4),
                 "map": round(f["map"], 4), "micro_ap": round(f["micro-ap"], 4)} for f in cv["folds"]]
        s = cv["summary"]
        rows.append({"val_fold": None, "label": f"Mean (n={s['top1-acc']['n']})", "best_epoch": None,
                     **{k: round(s[m]["mean"], 4) for k, m in
                        (("top1", "top1-acc"), ("top5", "top5-acc"), ("map", "map"), ("micro_ap", "micro-ap"))},
                     "top1_std": round(s["top1-acc"]["std"], 4), "top5_std": round(s["top5-acc"]["std"], 4)})
        write(out, "cross_validation", rows, [rel(cv_path)])

    # ensembles and test-time augmentation (scripts/evaluate_ensemble.py), single model first
    tta_names = {"none": "no TTA", "rot4": "4 rotations", "rot4flip": "4 rotations + mirror"}
    rows, inputs = [], []
    def backbone(run_dir):
        cfg = Path(run_dir) / "config.json"
        name = json.loads(cfg.read_text()).get("appearance_network", "resnet50") if cfg.exists() else "resnet50"
        return name.replace("resnet", "ResNet")

    def backbones(run_dirs):
        names = [backbone(PROJECT / d if not Path(d).is_absolute() else d) for d in run_dirs]
        return " + ".join(f"{names.count(b)}× {b}" if names.count(b) > 1 else b for b in dict.fromkeys(names))

    # single models (held-out test of each extra backbone) and ensembles
    singles = [run / "holdout_fold4_metrics.json"] + sorted(
        p for p in results.glob("*/holdout_fold4_metrics.json")
        if p.parent != run and backbone(p.parent) != "ResNet50")
    for path in singles + sorted(results.glob("ensemble*.json")):
        res = json.loads(path.read_text())
        m = res["metrics"]
        dirs = res.get("run_dirs", [str(path.parent)])
        n, tta, bb = len(dirs), res.get("tta", "none"), backbones(dirs)
        vf = res.get("val_fold_excluded_from_gallery")
        fold = f", validation fold {vf}" if n == 1 and vf is not None else ""
        rows.append({"models": n, "tta": tta, "backbones": bb,
                     "label": f"{n} model{'s' if n > 1 else ''} ({bb}{fold}), {tta_names[tta]}",
                     "top1": round(m["top1-acc"], 4), "top5": round(m["top5-acc"], 4), "map": round(m["map"], 4),
                     "front_top1": round(m["f_top1-acc"], 4), "back_top1": round(m["b_top1-acc"], 4)})
        inputs.append(rel(path))
    rows.sort(key=lambda r: (r["models"], r["backbones"], list(tta_names).index(r["tta"])))
    write(out, "ensemble_tta", rows, inputs)

    # end-to-end search latency (measured here)
    if not args.skip_timing:
        from pill_search import PillSearcher
        s = PillSearcher(run)
        pair = test.groupby("pilltype_id").filter(lambda x: x["is_front"].nunique() == 2)
        lab = pair["pilltype_id"].iloc[0]
        x = pair[pair["pilltype_id"] == lab]
        photos = [root / "classification_data" / x[x["is_front"]]["image_path"].iloc[0],
                  root / "classification_data" / x[~x["is_front"]]["image_path"].iloc[0]]
        rows = []
        for n, label in ((1, "One photo"), (2, "Front + back photos")):
            for _ in range(5):
                s.identify(photos[:n])
            times = []
            for _ in range(30):
                t0 = time.perf_counter()
                s.identify(photos[:n])
                times.append((time.perf_counter() - t0) * 1000)
            rows.append({"query": label, "median_ms": round(statistics.median(times), 1),
                         "steps": "read JPEG, preprocess, TensorRT embed, FAISS search of 9,804 references, rank 4,902 types"})
        write(out, "search_latency", rows, [f"measured by this script with PillSearcher on {run.name}, 30 runs each"])


if __name__ == "__main__":
    main()
