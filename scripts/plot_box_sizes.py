"""Object size at the network input vs. detection stride, per split and per class.

    python scripts/plot_box_sizes.py

Box size is sqrt(w * h) after the image's long side is resized to the input size (640 or 960 px), which is what
the detector actually sees. Writes results/box_sizes.json (shares below one stride-8 cell, medians, per class) and
results/box_size_vs_stride.png (cumulative share of training boxes by size at 640 vs. 960 px).
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from visdrone_yolo.paths import DATA_DIR, RESULTS_DIR

CLASSES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
SIZES = (640, 960)
STRIDES = (8, 16, 32)


def native_sizes(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per box: sqrt(w*h) in original pixels, the image's long side, and the class id."""
    sizes, long_sides, classes = [], [], []
    for label in sorted((DATA_DIR / "labels" / split).glob("*.txt")):
        rows = np.loadtxt(label, ndmin=2)
        if rows.size == 0:
            continue
        with Image.open(DATA_DIR / "images" / split / f"{label.stem}.jpg") as image:
            width, height = image.size
        sizes.append(np.sqrt(rows[:, 3] * width * rows[:, 4] * height))
        long_sides.append(np.full(len(rows), max(width, height)))
        classes.append(rows[:, 0].astype(int))
    return np.concatenate(sizes), np.concatenate(long_sides), np.concatenate(classes)


def summarise(at_input: dict[int, np.ndarray], classes: np.ndarray) -> dict:
    out = {}
    for imgsz, size in at_input.items():
        out[str(imgsz)] = {
            "median_px": round(float(np.median(size)), 1),
            "pct_below_stride8": round(100 * float(np.mean(size < 8)), 1),
            "pct_below_16px": round(100 * float(np.mean(size < 16)), 1),
            "per_class": {
                name: {
                    "median_px": round(float(np.median(size[classes == k])), 1),
                    "pct_below_stride8": round(100 * float(np.mean(size[classes == k] < 8)), 1),
                }
                for k, name in enumerate(CLASSES)
            },
        }
    return out


def plot(train_at_input: dict[int, np.ndarray], out_path) -> None:
    ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    colors = {640: "#257de0", 960: "#f47230"}
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    x = np.logspace(0, np.log10(256), 400)
    for imgsz, size in train_at_input.items():
        cdf = 100 * np.searchsorted(np.sort(size), x) / len(size)
        ax.plot(x, cdf, color=colors[imgsz], linewidth=2)
        share = 100 * np.mean(size < 8)
        ax.plot([8], [share], "o", color=colors[imgsz], markersize=7, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"{imgsz} px input: {share:.0f}% of boxes\nsmaller than one stride-8 cell", (8, share),
                    xytext=(-10, 4 if imgsz == 640 else -30), textcoords="offset points", ha="right",
                    color=ink, fontsize=9)
    for stride in STRIDES:
        ax.axvline(stride, color=axis, linewidth=1, linestyle="--", zorder=0)
        ax.text(stride, 101, f"stride {stride}", ha="center", va="bottom", color=ink2, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(1, 256)
    ax.set_ylim(0, 100)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256], ["1", "2", "4", "8", "16", "32", "64", "128", "256"])
    ax.set_xlabel("Box size at the network input, sqrt(w·h) in px (log scale)", color=ink2)
    ax.set_ylabel("Training boxes at or below this size (%)", color=ink2)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.tick_params(colors=ink2, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(axis)
    ax.set_title("How many VisDrone objects are smaller than the detector's finest grid cell", color=ink,
                 fontsize=11, loc="left", pad=18)
    handles = [plt.Line2D([], [], color=c, linewidth=2) for c in colors.values()]
    ax.legend(handles, [f"{s} px input" for s in colors], frameon=False, loc="lower right", fontsize=9,
              labelcolor=ink2)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)


def main() -> None:
    report, train_at_input = {}, {}
    for split in ("train", "val", "test"):
        size, long_side, classes = native_sizes(split)
        at_input = {s: size * s / long_side for s in SIZES}
        report[split] = {"boxes": int(len(size)), **summarise(at_input, classes)}
        if split == "train":
            train_at_input = at_input
        print(f"[ok] {split}: {len(size):,} boxes; below stride 8 at 640 / 960 px: "
              f"{report[split]['640']['pct_below_stride8']}% / {report[split]['960']['pct_below_stride8']}%")
    (RESULTS_DIR / "box_sizes.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot(train_at_input, RESULTS_DIR / "box_size_vs_stride.png")
    print(f"[ok] wrote {RESULTS_DIR / 'box_sizes.json'} and box_size_vs_stride.png")


if __name__ == "__main__":
    main()
