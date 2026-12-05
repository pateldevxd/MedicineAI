#!/usr/bin/env python3
"""Summarize a training run: per-epoch validation metrics table + training-curve figure.

Reads <run_dir>/training_logs.csv (written by LocalRun during training) and
reconstructs which epoch each metric belongs to, including runs that were
interrupted and resumed from last_checkpoint.pth.

Usage:
    python scripts/summarize_run.py classification_results/<run_dir> [--png docs/images/training_curve.png]
"""
import argparse
import ast
import csv
from pathlib import Path

VAL_KEYS = {
    "val_top1-acc_metric": "top1",
    "val_top5-acc_metric": "top5",
    "val_map_metric": "map",
    "val_micro-ap_metric": "micro_ap",
}


def parse_value(raw):
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw


def load_epochs(log_csv):
    """Return {epoch: {metric: value}} for validation epochs, plus run config tags."""
    epochs, tags = {}, {}
    epoch = -1
    val_every = 1
    completed = set()            # epochs whose checkpoint would have been written
    current = {}                 # metrics of the epoch in progress

    def close_epoch():
        if epoch < 0:
            return
        needs_eval = epoch % val_every == 0
        if "val_loss" in current and (not needs_eval or "micro_ap" in current):
            completed.add(epoch)
            if needs_eval:
                epochs[epoch] = {k: current[k] for k in ("top1", "top5", "map", "micro_ap") if k in current}

    with open(log_csv, newline="") as f:
        for _, kind, name, raw in csv.reader(f):
            value = parse_value(raw)
            if kind == "tag":
                if name == "val_every":
                    val_every = int(value)
                if name == "resume" and value not in (None, "None"):
                    # new process resumed from the last fully completed epoch
                    close_epoch()
                    current = {}
                    epoch = (max(completed) if completed else -1)
                tags[name] = value
                continue
            if kind != "metric":
                continue
            if name == "train_loss":
                close_epoch()
                current = {"train_loss": value}
                epoch += 1
            elif name == "val_loss":
                current["val_loss"] = value
            elif name in VAL_KEYS:
                current[VAL_KEYS[name]] = value
        close_epoch()
    return epochs, tags


def markdown_table(epochs):
    lines = ["| Epoch | Top-1 | Top-5 | mAP | micro-AP |", "|---|---|---|---|---|"]
    best = max(epochs, key=lambda e: epochs[e].get("micro_ap", -1)) if epochs else None
    for e in sorted(epochs):
        m = epochs[e]
        row = f"| {e} | {m['top1']:.1%} | {m['top5']:.1%} | {m['map']:.3f} | {m['micro_ap']:.3f} |"
        if e == best:
            row = row.replace(f"| {e} |", f"| **{e}** (best) |", 1)
        lines.append(row)
    return "\n".join(lines)


def plot(epochs, png_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2
    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

    xs = sorted(epochs)
    series = {k: [epochs[e][k] for e in xs] for k in ("top1", "top5", "map", "micro_ap")}
    best = max(xs, key=lambda e: epochs[e]["micro_ap"])

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150, sharex=True)

    panels = [
        (axes[0], "Retrieval accuracy (%)", [("top5", "Top-5", ORANGE, "--", "s"), ("top1", "Top-1", BLUE, "-", "o")], 100),
        (axes[1], "Ranking quality", [("map", "mAP", ORANGE, "--", "s"), ("micro_ap", "micro-AP", BLUE, "-", "o")], 1),
    ]
    for ax, ylabel, lines, scale in panels:
        for key, label, color, style, marker in lines:
            ys = [v * scale for v in series[key]]
            ax.plot(xs, ys, color=color, linestyle=style, linewidth=2, marker=marker, markersize=5,
                    markeredgecolor="white", markeredgewidth=1, label=label, zorder=3)
            # direct label at the line end, in text ink (not the series color)
            ax.annotate(f"{label}  {ys[-1]:.1f}" if scale == 100 else f"{label}  {ys[-1]:.2f}",
                        (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT)
        ax.axvline(best, color=TEXT2, linewidth=1, linestyle=":", zorder=1)
        ax.set_ylim(0, 100 if scale == 100 else 1.0)
        ax.set_xlabel("Epoch")
        ax.set_title(ylabel, loc="left", fontsize=11, color=TEXT)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.legend(loc="lower center", frameon=False, fontsize=9)
        ax.set_xlim(min(xs) - 0.5, max(xs) + max(3, 0.18 * (max(xs) - min(xs))))
    axes[1].annotate(f"best (epoch {best})", (best, 0.04), xytext=(4, 0), textcoords="offset points",
                     fontsize=8, color=TEXT2)

    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.text(0.01, 0.01, "Two-sided (front+back) retrieval over 4,902 pill types; ePillID validation fold 3.",
             fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    Path(png_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--png", help="write a training-curve figure to this path")
    ap.add_argument("--title", default="ResNet50 metric learning on Jetson Orin NX (batch 32, AMP)")
    args = ap.parse_args()

    epochs, tags = load_epochs(Path(args.run_dir) / "training_logs.csv")
    if not epochs:
        raise SystemExit("no completed validation epochs found")
    print(f"run: {args.run_dir}")
    print(f"batch_size={tags.get('batch_size')} amp={tags.get('amp')} val_every={tags.get('val_every')}\n")
    print(markdown_table(epochs))
    if args.png:
        plot(epochs, args.png, args.title)
        print(f"\nfigure: {args.png}")


if __name__ == "__main__":
    main()
