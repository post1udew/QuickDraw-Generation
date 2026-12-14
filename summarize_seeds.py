"""Check paired outputs and export aggregate tables and figures for the seed study."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS = (42, 43, 44)
NAMES = {"unet": "Tiny U-Net", "attention-unet": "Attention U-Net"}
COLORS = {"fm": "#3066ae", "meanflow": "#087f68"}
MIDS = (0.1, 0.3, 0.5, 0.7, 0.9)
METRICS = ("accuracy", "mmd2", "diversity", "p50_ms", "images_s", "train_s", "peak_mib")


def load(study):
    by_key, manifests = {}, {}
    for seed in SEEDS:
        folder = study / f"seed-{seed}" / "paired"
        manifests[seed] = json.loads((folder / "manifest.json").read_text())
        with (folder / "scores.csv").open() as fp:
            for row in csv.DictReader(fp):
                key = (seed, row["backbone"], row["method"], int(row["nfe"]),
                       float(row["midpoint"]) if row["midpoint"] else None)
                if int(row["seed"]) != seed or key in by_key:
                    raise ValueError(f"Bad seed or duplicate row {key}")
                if not all(np.isfinite(float(row[k])) for k in METRICS):
                    raise ValueError(f"Nonfinite metric {key}")
                by_key[key] = row
    for field in ("data", "classifier", "noise", "noise_seed", "classes", "samples", "device"):
        if any(m[field] != manifests[42][field] for m in manifests.values()):
            raise ValueError(f"Mismatched {field}")
    hashes = {v for m in manifests.values() for v in m["checkpoints"].values()}
    if len(hashes) != 12 or manifests[42]["samples"] != 4000:
        raise ValueError("Expected 12 distinct checkpoints and 4,000 samples per setting")
    expected = set()
    for seed in SEEDS:
        for b in NAMES:
            for method in COLORS:
                for n in (1, 2, 4, 8):
                    midpoints = MIDS if (method, n) == ("meanflow", 2) else (None,)
                    expected.update((seed, b, method, n, mid) for mid in midpoints)
    if set(by_key) != expected:
        raise ValueError(f"Unexpected result matrix: {set(by_key) ^ expected}")
    return by_key, manifests


def write_csv(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(scores):
    rows = []
    for (seed, b, method, n, mid) in scores:
        if seed != SEEDS[0]:
            continue
        group = dict(backbone=b, method=method, nfe=n, midpoint=mid)
        for metric in METRICS:
            values = [float(scores[s, b, method, n, mid][metric]) for s in SEEDS]
            group[metric + "_mean"] = mean(values)
            group[metric + "_sd"] = stdev(values)
        rows.append(group)
    return rows


def comparison(scores, path):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.3))
    for i, (b, name) in enumerate(NAMES.items()):
        for col, (key, title, factor) in enumerate([
            ("accuracy", "Target recognition (%)", 100),
            ("mmd2", "Sketch-MMD²", 1),
            ("p50_ms", "Single-image latency (ms)", 1),
        ]):
            ax = axes[i, col]
            xs = np.arange(len(SEEDS))
            for j, (method, n, mid, label) in enumerate([
                ("fm", 4, None, "FM · 4 steps"), ("meanflow", 2, 0.5, "MeanFlow · 2 steps")
            ]):
                ys = [float(scores[s, b, method, n, mid][key]) * factor for s in SEEDS]
                ax.bar(xs + (j - .5) * .36, ys, width=.34, color=COLORS[method], label=label)
                for x, y in zip(xs, ys):
                    ax.annotate(f"{y:.1f}", (x + (j - .5) * .36, y), xytext=(0, 4),
                                textcoords="offset points", ha="center", fontsize=9)
            ax.set_xticks(xs, SEEDS)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
            if i == 0:
                ax.set_title(title, loc="left", fontsize=12, pad=10)
            if i == 1:
                ax.set_xlabel("Training seed")
            if col == 0:
                ax.set_ylabel(name, fontweight="bold")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.14)
            ax.set_axisbelow(True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=2, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .935), h_pad=2)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def curves(scores, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.85), sharey=True)
    for ax, (b, name) in zip(axes, NAMES.items()):
        for seed, color, marker in zip(SEEDS, ["#2e63a1", "#d66b31", "#087f68"], ["o", "s", "^"]):
            y = [float(scores[seed, b, "meanflow", 2, mid]["mmd2"]) for mid in MIDS]
            ax.plot(MIDS, y, color=color, marker=marker, label=f"Seed {seed}", lw=1.6, markersize=5)
        ax.set_title(name, loc="left")
        ax.set_xlabel("Intermediate time")
        ax.set_xticks(MIDS)
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Sketch-MMD² (lower is better)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .91))
    fig.savefig(path, dpi=155)
    plt.close(fig)


def examples(study, path):
    folder = study / "seed-42" / "paired"
    # The first four noises per class. No scoring or selection.
    classes = [(5, "Bicycle"), (6, "Cat"), (7, "Dog")]
    fig, axes = plt.subplots(4, 12, figsize=(12.5, 4.6))
    for i, (key, label) in enumerate([
        ("fm-4-None", "FM · 4"), ("meanflow-1-None", "MeanFlow · 1"),
        ("meanflow-2-0.5", "MeanFlow · 2"), ("meanflow-4-None", "MeanFlow · 4"),
    ]):
        with np.load(folder / f"attention-unet-{key}.npz") as data:
            imgs, labels = data["images"], data["labels"]
        for j, (c, title) in enumerate(classes):
            for k, img in enumerate(imgs[labels == c][:4]):
                ax = axes[i, j*4+k]
                ax.imshow(img, cmap="gray_r", vmin=0, vmax=255, interpolation="nearest")
                ax.axis("off")
                if not i and k == 0:
                    ax.set_title(title, loc="left", fontweight="bold")
        axes[i, 0].text(-.12, .5, label, transform=axes[i, 0].transAxes, ha="right", va="center")
    fig.subplots_adjust(left=.12, right=.99, top=.90, bottom=.02, wspace=.12, hspace=.13)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scores, manifests = load(args.study)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "seed_scores.csv", list(scores.values()))
    write_csv(args.out / "seed_summary.csv", aggregate(scores))
    (args.out / "seed_manifest.json").write_text(json.dumps(manifests, indent=2) + "\n")
    comparison(scores, args.out / "seed_comparison.png")
    curves(scores, args.out / "seed_midpoints.png")
    examples(args.study, args.out / "seed_examples.png")


if __name__ == "__main__":
    main()
