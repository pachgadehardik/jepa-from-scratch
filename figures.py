"""Draw the CIFAR-10 figures in results/figures from a finished run. Needs matplotlib and scikit-learn as well.

    python figures.py --run runs/cifar10_vit_tiny

The first run also computes a feature map and nearest neighbours (about 2 minutes) and keeps them in the run's folder.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from jepa.data import STATS, build_dataset
from jepa.metrics import extract_features
from train import build_models

CLASSES = "airplane car bird cat deer dog frog horse ship truck".split()
VEHICLES = (0, 1, 8, 9)
INK, SOFT, GRID, BLUE, ORANGE, GREY = "#191919", "#5f5f5f", "#e4e4e4", "#257de0", "#f47230", "#b4b4b4"
NOTE = "ViT-Tiny encoder, {params:.1f}M parameters, trained on CIFAR-10 for 200 epochs without using any labels"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 14, "text.color": INK,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})


def look_inside(run, cache):
    """Nearest training images for the first test image of each class, and a 2D map of 2,500 test images."""
    from sklearn.manifold import TSNE
    ck = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=False)
    d = ck["config"]["data"]
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    sets = {split: build_dataset("cifar10", d["root"], split, 32) for split in ("train", "test")}
    y = torch.tensor([sets["test"][i][1] for i in range(len(sets["test"]))])
    first = [int((y == c).nonzero()[0]) for c in range(10)]
    some = torch.cat([(y == c).nonzero()[:250, 0] for c in range(10)])
    mean, std = (torch.tensor(v).view(3, 1, 1) for v in STATS["cifar10"])
    picture = lambda split, i: ((sets[split][int(i)][0] * std + mean).clamp(0, 1).permute(1, 2, 0) * 255).round().byte().numpy()
    out = {"queries": np.stack([picture("test", i) for i in first]), "map_labels": y[some].numpy()}
    for name in ("untrained", "trained"):
        encoder, _ = build_models(ck["config"])
        if name == "trained":
            encoder.load_state_dict(ck["target_encoder"])
        out["params"] = sum(p.numel() for p in encoder.parameters())
        encoder = encoder.to(device)
        ftr, ytr = extract_features(encoder, DataLoader(sets["train"], batch_size=512), device)
        fte, _ = extract_features(encoder, DataLoader(sets["test"], batch_size=512), device)
        ftr, fte = F.normalize(ftr, dim=1), F.normalize(fte, dim=1)
        near = (fte[first] @ ftr.T).topk(5, dim=1).indices
        out[name + "_near"] = np.stack([[picture("train", i) for i in row] for row in near])
        out[name + "_near_labels"] = ytr[near].numpy()
        out[name + "_map"] = TSNE(2, metric="cosine", init="random", random_state=0).fit_transform(fte[some].numpy())
    np.savez(cache, **out)


def heading(fig, title, note, top=0.95):
    fig.text(0.04, top, title, size=23, weight="bold", va="top")
    fig.text(0.04, 0.03, note, size=12, color=SOFT)


def bare(ax):
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def training(log, scores, note):
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.75), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    panels = (("The score climbs", "k-NN accuracy, test images", "knn", 100, (0, 80), range(0, 81, 20), "{:.0f}%", "{:.1f}%"),
              ("No collapse", "Effective rank, out of 192", "erank", 1, (0, 128), range(0, 121, 40), "{:.0f}", "{:.0f}"),
              ("The loss climbs too", "Training loss", "loss", 1, (0, .2), (0, .05, .1, .15, .2), "{:.2f}", "{:.2f}"))
    for ax, (title, sub, key, scale, limits, ticks, tick, end) in zip(axes, panels):
        x, y = zip(*[(r["epoch"], r[key] * scale) for r in log if r[key] is not None])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.plot(x, y, color=BLUE, lw=2.5, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        ax.plot(x[-1], y[-1], "o", ms=10, color=BLUE, mec="white", mew=2, zorder=4, clip_on=False)
        ax.annotate(end.format(y[-1]), (x[-1], y[-1]), (0, 14 if key == "loss" else 11), textcoords="offset points",
                    ha="center", weight="bold")
        ax.set(xlim=(0, 200), ylim=limits, xticks=(0, 100, 200), yticks=list(ticks), xlabel="Epoch")
        ax.set_yticklabels([tick.format(t) for t in ticks])
        ax.text(0, 1.105, title, transform=ax.transAxes, weight="bold", size=15)
        ax.text(0, 1.04, sub, transform=ax.transAxes, color=SOFT, size=13)
        bare(ax)
    pixels = scores["raw_pixels"]["knn"] * 100
    axes[0].axhline(pixels, color=SOFT, lw=1.5, ls=(0, (6, 4)), zorder=2)
    axes[0].text(198, pixels - 1.5, f"Raw pixels, no network: {pixels:.1f}%", ha="right", va="top", color=SOFT, size=13)
    fig.subplots_adjust(left=.075, right=.965, top=.74, bottom=.19, wspace=.32)
    heading(fig, "The loss went up while the model got better", note)
    return fig


def scores_figure(checks, note):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.75))
    rows = (("Raw pixels", "raw_pixels"), ("Untrained network", "random_init"), ("Trained with JEPA", "target_encoder"))
    for ax, key, title, sub in ((axes[0], "knn", "k-NN", "Vote of the 20 most similar training images"),
                                (axes[1], "best_linear_probe", "Linear probe", "One linear layer trained on the frozen features")):
        for i, (label, name) in enumerate(rows):
            value = checks[name][key] * 100
            ax.barh(i, value, .5, color=BLUE if name == "target_encoder" else GREY)
            ax.text(value + 1.5, i, f"{value:.1f}%", va="center", weight="bold", size=17)
        ax.set(xlim=(0, 100), ylim=(-.5, 2.5), xticks=[], yticks=range(3))
        ax.set_yticklabels([label for label, _ in rows] if ax is axes[0] else [], color=INK)
        ax.text(0, 1.09, title, transform=ax.transAxes, weight="bold", size=16)
        ax.text(0, 1.025, sub, transform=ax.transAxes, color=SOFT, size=13)
        bare(ax)
        ax.axvline(0, color=SOFT, lw=1)
    fig.subplots_adjust(left=.185, right=.97, top=.73, bottom=.14, wspace=.08)
    heading(fig, "Learned without labels, it beats both baselines", note + ".\nAccuracy on the 10,000 test images; guessing gets 10%. "
            "Linear probe: the best fit found for each.")
    return fig


def neighbours(inside, note):
    fig = plt.figure(figsize=(12, 12.6))
    grid = fig.add_gridspec(10, 13, left=.12, right=.96, top=.835, bottom=.085, wspace=.07, hspace=.07,
                            width_ratios=[1, .35] + [1] * 5 + [.35] + [1] * 5)
    def show(row, col, image, match=False):
        ax = fig.add_subplot(grid[row, col])
        ax.imshow(image, interpolation="nearest")
        ax.set(xticks=[], yticks=[])
        for side in ax.spines.values():
            side.set(visible=match, color=BLUE, linewidth=3)
        return ax
    for row in range(10):
        ax = show(row, 0, inside["queries"][row])
        ax.set_ylabel(CLASSES[row], rotation=0, ha="right", va="center", color=INK, labelpad=8)
        for start, name in ((2, "untrained"), (8, "trained")):
            for k in range(5):
                show(row, start + k, inside[name + "_near"][row, k], inside[name + "_near_labels"][row, k] == row)
    for x, name in ((.225, "untrained"), (.612, "trained")):
        right = int((inside[name + "_near_labels"] == np.arange(10)[:, None]).sum())
        fig.text(x, .872, ("Untrained network" if name == "untrained" else "Trained with JEPA"), weight="bold", size=16)
        fig.text(x, .848, f"{right} of 50 are the same class", color=SOFT)
    fig.text(.12, .848, "Test image", color=SOFT)
    fig.text(.04, .925, "The 5 most similar training images, according to each network. A blue frame means the same class.", color=SOFT)
    heading(fig, "What the network thinks looks alike", note + ".\nTest images: the first of each class, not hand-picked.", top=.972)
    return fig


def feature_map(inside, checks, note):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.75))
    labels = inside["map_labels"]
    order = np.random.RandomState(0).permutation(len(labels))
    colors = np.where(np.isin(labels, VEHICLES), ORANGE, BLUE)
    for ax, name, title in ((axes[0], "untrained", "Untrained network"), (axes[1], "trained", "Trained with JEPA")):
        xy = inside[name + "_map"]
        ax.scatter(*xy[order].T, s=13, c=colors[order], alpha=.75, lw=0)
        ax.set(xticks=[], yticks=[])
        ax.set_title(title, loc="left", weight="bold", size=16, pad=26)
        right = checks["target_encoder" if name == "trained" else "random_init"]["knn_animal_or_vehicle"]
        ax.text(0, 1.025, f"k-NN tells animal from vehicle {right:.0%} of the time", transform=ax.transAxes, color=SOFT)
        bare(ax)
        if name == "trained":
            for c, label in enumerate(CLASSES):  # at the point with the most images of its class nearby
                mine = xy[labels == c]
                near = (np.linalg.norm(mine[:, None] - mine[None], axis=2) < np.ptp(xy, axis=0).max() / 14).sum(1)
                x, y = mine[near.argmax()]
                ax.text(x, y, label, ha="center", va="center", size=13, weight="bold",
                        bbox=dict(fc="white", ec="none", alpha=.85, pad=2))
    for x, color, label in ((.04, BLUE, "Animals"), (.14, ORANGE, "Vehicles")):
        fig.text(x, .845, "●", color=color, size=15, va="center", family="DejaVu Sans")
        fig.text(x + .02, .845, label, va="center")
    fig.subplots_adjust(left=.04, right=.97, top=.735, bottom=.12, wspace=.05)
    heading(fig, "It separated animals from vehicles, and nobody told it to", note + ".\n2,500 test images, placed by similarity (t-SNE). Colours and names were added afterwards.")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--checks", type=Path, default=Path("results/cifar10_checks.json"))
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    args = ap.parse_args()
    cache = args.run / "figures.npz"
    if not cache.exists():
        look_inside(args.run, cache)
    inside = np.load(cache)
    log = [json.loads(line) for line in (args.run / "log.jsonl").read_text().splitlines()]
    checks = json.loads(args.checks.read_text())
    note = NOTE.format(params=int(inside["params"]) / 1e6)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fig in (("cifar10_training", training(log, checks, note)), ("cifar10_scores", scores_figure(checks, note)),
                      ("cifar10_neighbours", neighbours(inside, note)), ("cifar10_map", feature_map(inside, checks, note))):
        fig.savefig(args.out / f"{name}.png", dpi=150, facecolor="white")
        print(args.out / f"{name}.png")


if __name__ == "__main__":
    main()
