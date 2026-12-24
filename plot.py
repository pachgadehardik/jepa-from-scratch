"""Draw a run's training curves, or compare up to four runs.

    python plot.py runs/shapes_cpu
    python plot.py runs/shapes_cpu runs/collapse --names healthy collapsed
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ("#257de0", "#f47230", "#1a9e76", "#8a5cd6")
PANELS = (("knn", "k-NN accuracy", "Should climb and stay up", 100, "%"),
          ("std_norm", "Spread", "Near 0 means collapse", 1, ""),
          ("erank", "Effective rank", "Read it together with the spread", 1, ""),
          ("loss", "Loss", "Says little on its own", 1, ""))


def read(path):
    path = Path(path)
    return [json.loads(line) for line in (path / "log.jsonl" if path.is_dir() else path).read_text().splitlines()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="a run's folder, or a log.jsonl file")
    ap.add_argument("--names", nargs="+", help="what to call the runs (default: their folder names)")
    ap.add_argument("--out", default="curves.png")
    args = ap.parse_args(argv)
    names = args.names or [Path(run).stem if Path(run).suffix else Path(run).name for run in args.runs]
    if len(args.runs) > len(COLORS) or len(names) != len(args.runs):
        ap.error("give one to four runs, and one name for each if you use --names")

    ink, soft = "#191919", "#5f5f5f"
    plt.rcParams.update({"font.size": 12, "text.color": ink, "xtick.color": soft, "ytick.color": soft, "axes.labelcolor": soft})
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.7))
    for ax, (key, title, hint, scale, unit) in zip(axes, PANELS):
        for run, name, color in zip(args.runs, names, COLORS):
            points = [(record["epoch"], record[key] * scale) for record in read(run) if record[key] is not None]
            ax.plot(*zip(*points), color=color, lw=2.2, marker="o", ms=5, mec="white", label=name, clip_on=False)
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
        ax.set_xlabel("Epoch")
        ax.yaxis.set_major_formatter(lambda value, _, unit=unit: f"{value:g}{unit}")
        ax.text(0, 1.12, title, transform=ax.transAxes, weight="bold", size=14)
        ax.text(0, 1.035, hint, transform=ax.transAxes, color=soft, size=11)
        ax.grid(axis="y", color="#e4e4e4")
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.subplots_adjust(left=.045, right=.985, top=.73 if len(names) > 1 else .8, bottom=.15, wspace=.24)
    if len(names) > 1:
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.033, 1.01), ncols=4, frameon=False)
    fig.savefig(args.out, dpi=150, facecolor="white")
    print(f"The curves are in {args.out}")


if __name__ == "__main__":
    main()
