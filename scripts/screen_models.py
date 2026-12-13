#!/usr/bin/env python3
"""Screen many models and ensembles on close-ups and end-to-end scenes, from cached embeddings.

Two test sets, both held-out fold 4, both scored as the benchmark's simulated front/back pairs
(two-sided top-1, post_mean of per-type scores, a type's score = its best reference image):
  closeup  the dataset's own consumer photos (as scripts/evaluate_search.py)
  scene    the e2e scenes (datasets/pill_detection/e2e), cropped exactly as the web app does
           (pill_detector.PillDetector.crop: top box padded with black, or the whole photo)

Stage 1 (embed): for every RUN[:CHECKPOINT], embed the 9804 reference images, the close-ups and
the scene crops with the PyTorch checkpoint (fp16), with no TTA and with rot4 TTA (mean of the
normalized embeddings of 4 rotations), and cache them in --cache. Existing caches are reused.
Each scene set is also scored after blur, JPEG quality 30 and dimming (applied before detection);
robust_top1 is the mean top-1 over close-ups and the four scene sets.
Stage 2 (score): every single model, then a greedy forward ensemble search per TTA mode.
An ensemble's similarity is the mean of its models' cosines (as evaluate_ensemble.py and the
served ensembles).

Usage:
    python scripts/screen_models.py r50_v3_max r101_v3_max:trained_model.pth ... [--out results.json]
RUN is a directory name under classification_results (or a path); CHECKPOINT defaults to best_model.pth.
"""
import argparse
import itertools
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
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from metric_test_eval import create_simul_query_pairids  # noqa: E402
from pill_search import load_image  # noqa: E402

RESULTS = PROJECT / "classification_results"
DATA = PROJECT / "datasets/ePillID/ePillID_data"
FOLDS = DATA / "folds/pilltypeid_nih_sidelbls0.01_metric_5folds/base"
PREFIX = "pilltypeid_nih_sidelbls0.01_metric_5folds"
E2E = PROJECT / "datasets/pill_detection/e2e"


class Images(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return load_image(self.paths[i])


def distort(img, variant):
    """Phone-photo failure modes, as scripts/stress_test_app.py applies them."""
    import io
    from PIL import ImageEnhance, ImageFilter
    if variant == "blur":
        return img.filter(ImageFilter.GaussianBlur(2))
    if variant == "dim":
        return ImageEnhance.Brightness(img).enhance(0.45)
    if variant == "jpeg30":
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=30)
        return Image.open(buf).convert("RGB")
    return img


VARIANTS = ("blur", "jpeg30", "dim")


def scene_crops(cache, variant=None):
    """Crop every e2e scene (optionally distorted first) like the web app; crops are cached as PNG."""
    out = cache / ("scene_crops" if variant is None else f"scene_crops_{variant}")
    labels = json.loads((E2E / "labels.json").read_text())
    scenes = labels["scenes"]
    paths = [out / Path(s["file"]).with_suffix(".png").name for s in scenes]
    info_file = out / "crop_info.json"
    if not info_file.exists():
        from pill_detector import PillDetector
        out.mkdir(parents=True, exist_ok=True)
        det = PillDetector()
        infos = []
        for s, p in zip(scenes, paths):
            crop, info = det.crop(distort(Image.open(E2E / "images" / s["file"]).convert("RGB"), variant))
            crop.save(p)
            infos.append(info["used"])
        del det
        torch.cuda.empty_cache()
        info_file.write_text(json.dumps(dict(zip([s["file"] for s in scenes], infos)), indent=1))
    used = json.loads(info_file.read_text())
    print(f"scene crops ({variant or 'clean'}):", pd.Series(list(used.values())).value_counts().to_dict(), flush=True)
    return labels, paths


@torch.no_grad()
def embed_model(run_dir, checkpoint, paths, batch_size=32):
    """-> (none, rot4) float16 arrays of L2-normalized embeddings."""
    from export_onnx import load_embedding_model
    model = load_embedding_model(run_dir, checkpoint, DATA).embedding_model.cuda().eval()
    loader = DataLoader(Images(paths), batch_size=batch_size, num_workers=3)
    none, rot4 = [], []
    for x in loader:
        x = x.cuda()
        n = len(x)
        v = torch.cat([torch.rot90(x, k, dims=(2, 3)) for k in range(4)])
        with torch.autocast("cuda", dtype=torch.float16):
            e = F.normalize(model(v).float(), dim=1).view(4, n, -1)
        none.append(e[0].half().cpu())
        rot4.append(F.normalize(e.mean(0), dim=1).half().cpu())
    del model
    torch.cuda.empty_cache()
    return torch.cat(none).numpy(), torch.cat(rot4).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="RUN[:CHECKPOINT]")
    ap.add_argument("--cache", default=str(RESULTS / "screening"))
    ap.add_argument("--out", default=str(RESULTS / "screening/screening.json"))
    ap.add_argument("--max_ensemble", type=int, default=6)
    args = ap.parse_args()
    cache = Path(args.cache)
    (cache / "emb").mkdir(parents=True, exist_ok=True)

    allimgs = pd.read_csv(FOLDS / f"{PREFIX}_all.csv")
    ref = allimgs[allimgs["is_ref"]].reset_index(drop=True)
    test = pd.read_csv(FOLDS / f"{PREFIX}_4.csv")
    labels, crop_paths = scene_crops(cache)
    scenes = labels["scenes"]
    variant_paths = {v: [str(p) for p in scene_crops(cache, v)[1]] for v in VARIANTS}

    paths = ([str(DATA / "classification_data" / p) for p in ref["image_path"]]
             + [str(DATA / "classification_data" / p) for p in test["image_path"]]
             + [str(p) for p in crop_paths])
    n_ref, n_close = len(ref), len(test)

    # stage 1: embeddings
    specs = []
    for m in args.models:
        run, _, ckpt = m.partition(":")
        ckpt = ckpt or "best_model.pth"
        run_dir = Path(run) if Path(run).is_absolute() else RESULTS / run
        key = f"{run_dir.name}:{ckpt.replace('_model.pth', '').replace('.pth', '')}"
        f = cache / "emb" / f"{key.replace(':', '__')}.npz"
        if not f.exists():
            t0 = time.time()
            none, rot4 = embed_model(run_dir, ckpt, paths)
            np.savez(f, none=none, rot4=rot4)
            print(f"embedded {key} in {time.time() - t0:.0f} s", flush=True)
        for v, vp in variant_paths.items():
            fv = cache / "emb" / f"{key.replace(':', '__')}__{v}.npz"
            if not fv.exists():
                none, rot4 = embed_model(run_dir, ckpt, vp)
                np.savez(fv, none=none, rot4=rot4)
        specs.append((key, f))

    # targets and pairs
    types, ref_type = np.unique(ref["pilltype_id"].to_numpy(), return_inverse=True)
    tidx = {t: i for i, t in enumerate(types)}
    close_truth = np.array([tidx[t] for t in test["pilltype_id"]])
    cp, _ = create_simul_query_pairids(torch.as_tensor(close_truth), torch.as_tensor(test["is_front"].to_numpy()))
    close_pairs = cp.numpy()
    scene_truth = np.array([tidx[s["pilltype_id"]] for s in scenes])
    row = {s["file"]: i for i, s in enumerate(scenes)}
    scene_pairs = np.array([[row[a], row[b]] for a, b in labels["pairs"]])

    dev = "cuda"
    ref_type_t = torch.as_tensor(ref_type, device=dev)
    sets = {
        "closeup": (slice(n_ref, n_ref + n_close), torch.as_tensor(close_pairs, device=dev),
                    torch.as_tensor(close_truth[close_pairs[:, 0]], device=dev)),
    }
    n_scene = len(scenes)
    for i, v in enumerate(("scene",) + tuple(f"scene_{v}" for v in VARIANTS)):
        start = n_ref + n_close + i * n_scene
        sets[v] = (slice(start, start + n_scene), torch.as_tensor(scene_pairs, device=dev),
                   torch.as_tensor(scene_truth[scene_pairs[:, 0]], device=dev))
    emb = {}
    for key, f in specs:
        z = np.load(f)
        zs = [np.load(cache / "emb" / f"{key.replace(':', '__')}__{v}.npz") for v in VARIANTS]
        for tta in ("none", "rot4"):
            emb[key, tta] = torch.as_tensor(np.concatenate([z[tta]] + [zv[tta] for zv in zs]), device=dev)

    @torch.no_grad()
    def evaluate(keys, tta):
        res = {}
        for name, (sl, pairs, truth) in sets.items():
            sim = None
            for k in keys:
                e = emb[k, tta]
                s = e[sl].float() @ e[:n_ref].float().T
                sim = s if sim is None else sim + s
            sim /= len(keys)
            ts = torch.full((sim.shape[0], len(types)), -2.0, device=dev)
            ts.scatter_reduce_(1, ref_type_t.expand_as(sim), sim, reduce="amax")
            ps = (ts[pairs[:, 0]] + ts[pairs[:, 1]]) / 2
            top = ps.topk(5, dim=1).indices
            res[f"{name}_top1"] = float((top[:, 0] == truth).float().mean())
            res[f"{name}_top5"] = float((top == truth[:, None]).any(1).float().mean())
        res["mean_top1"] = (res["closeup_top1"] + res["scene_top1"]) / 2
        res["robust_top1"] = float(np.mean([res[f"{n}_top1"] for n in sets]))
        return {k: round(v, 4) for k, v in res.items()}

    keys = [k for k, _ in specs]
    out = {"n_ref": n_ref, "n_closeup_pairs": len(close_pairs), "n_scene_pairs": len(scene_pairs),
           "single": {}, "greedy": {}}
    print(f"\n{'model':30s} {'tta':5s} close@1 scene@1 scene@5  blur@1 jpeg@1  dim@1 robust", flush=True)
    for k in keys:
        for tta in ("none", "rot4"):
            r = evaluate([k], tta)
            out["single"][f"{k}|{tta}"] = r
            print(f"{k:30s} {tta:5s} {r['closeup_top1']:.4f}  {r['scene_top1']:.4f}  {r['scene_top5']:.4f}  "
                  f"{r['scene_blur_top1']:.4f} {r['scene_jpeg30_top1']:.4f} {r['scene_dim_top1']:.4f} {r['robust_top1']:.4f}",
                  flush=True)

    # greedy forward selection, separately for scene, close-up and mean top-1
    for tta in ("none", "rot4"):
        for goal in ("robust_top1", "mean_top1"):
            chosen, path = [], []
            while len(chosen) < min(args.max_ensemble, len(keys)):
                best = max(((evaluate(chosen + [k], tta), k) for k in keys if k not in chosen),
                           key=lambda rk: (rk[0][goal], rk[0]["mean_top1"]))
                chosen.append(best[1])
                path.append({"models": list(chosen), **best[0]})
                print(f"greedy {tta} {goal}: +{best[1]:38s} -> {best[0]}", flush=True)
            out["greedy"][f"{tta}|{goal}"] = path

    # all pairs and triples with rot4 (small enough to search exhaustively)
    combos = []
    for n in (2, 3):
        for c in itertools.combinations(keys, n):
            combos.append({"models": list(c), **evaluate(list(c), "rot4")})
    out["rot4_pairs_triples_top"] = {
        goal: sorted(combos, key=lambda r: -r[goal])[:10] for goal in ("robust_top1", "mean_top1")}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
