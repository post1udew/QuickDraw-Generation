import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm

from common import CLASSES, METHOD_NAMES

COLORS = {"ddpm": "#c4672d", "fm": "#2777a7", "meanflow": "#177962"}


def finish(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def quality_curves(rows, path):
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.0), layout="constrained")
    for method, name in METHOD_NAMES.items():
        values = sorted((row for row in rows if row["method"] == method), key=lambda row: row["nfe"])
        if not values:
            continue
        nfe = [row["nfe"] for row in values]
        accuracy = [100 * row["accuracy"] for row in values]
        mmd = [row["sketch_mmd"] for row in values]
        milliseconds = [row["single_median_ms"] for row in values]
        for ax, x, y in zip(axes, (nfe, nfe, milliseconds), (accuracy, mmd, accuracy)):
            ax.plot(x, y, marker="o", markersize=4, color=COLORS[method], label=name)
    axes[0].set(xlabel="Network evaluations", ylabel="Class accuracy (%)")
    axes[1].set(xlabel="Network evaluations", ylabel="Sketch-MMD² (symlog)")
    axes[1].set_yscale("symlog", linthresh=1)
    axes[2].set(xlabel="Median latency, batch 1 (ms)", ylabel="Class accuracy (%)")
    ticks = sorted({row["nfe"] for row in rows})
    for ax in axes[:2]:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [str(tick) for tick in ticks])
    axes[2].set_xscale("log")
    for ax in axes:
        ax.grid(alpha=0.23)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    finish(figure, path)


def class_heatmaps(rows, path):
    conditions = list(dict.fromkeys((row["method"], row["nfe"]) for row in rows))
    present = {row["class"] for row in rows}
    classes = [name for name in CLASSES if name in present]
    figure, axes = plt.subplots(1, 2, figsize=(14, max(4, len(conditions) * 0.34)), layout="constrained")
    for ax, measure, title, cmap in zip(
        axes, ("accuracy", "sketch_mmd"), ("Class accuracy (%)", "Class Sketch-MMD² (symlog)"), ("YlGnBu", "magma_r"),
    ):
        lookup = {(row["method"], row["nfe"], row["class"]): row[measure] for row in rows}
        matrix = np.array([[lookup[method, count, label] for label in classes] for method, count in conditions])
        if measure == "accuracy":
            image = ax.imshow(matrix * 100, cmap=cmap, aspect="auto", vmin=0, vmax=100)
        else:
            norm = SymLogNorm(linthresh=1, vmin=float(matrix.min()), vmax=float(matrix.max()))
            image = ax.imshow(matrix, cmap=cmap, aspect="auto", norm=norm)
        ax.set_title(title, loc="left")
        ax.set_xticks(range(len(classes)), classes, rotation=38, ha="right")
        ax.set_yticks(range(len(conditions)), [f"{METHOD_NAMES[method]} · {count}" for method, count in conditions])
        figure.colorbar(image, ax=ax, shrink=0.8)
    finish(figure, path)


def sketch_panel(rows, columns, path):
    figure, axes = plt.subplots(
        len(rows), len(columns), figsize=(max(6, 1.15 * len(columns)), 0.85 * len(rows) + 0.45),
        squeeze=False, layout="constrained",
    )
    for index, (axis_row, (label, bitmaps)) in enumerate(zip(axes, rows)):
        for column, (axis, bitmap) in enumerate(zip(axis_row, bitmaps)):
            axis.imshow(bitmap, cmap="gray_r", interpolation="nearest", vmin=0, vmax=255)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color("#e4e4e4")
            if index == 0:
                axis.set_title(columns[column], fontsize=8)
            if column == 0:
                axis.set_ylabel(label, rotation=0, labelpad=32, va="center", fontsize=9)
    finish(figure, path)
