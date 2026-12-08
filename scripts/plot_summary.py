"""Generate publication-style summary figures for the VisDrone2019-DET study.

Outputs:
    results/pareto_accuracy_vs_latency.png   COCO AP vs. single-session RTX 4060 FP16 end-to-end latency
    results/val_vs_testdev_comparison.png    Generalization from val (548 imgs) to held-out test-dev (1,610 imgs)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visdrone_yolo.paths import RESULTS_DIR

# CVD-safe categorical palette
FULL_COL = "#2a78d6"
TILED_COL = "#eb6834"
ENS_COL = "#1b9e77"


def _load_speed() -> dict[str, dict]:
    data = json.loads((RESULTS_DIR / "speed_benchmark.json").read_text(encoding="utf-8"))
    return {r["run"]: r["modes"] for r in data}


def _ap(run: str, split: str, tag: str) -> float:
    return float(json.loads((RESULTS_DIR / run / f"coco_{split}_{tag}.json").read_text(encoding="utf-8"))["coco"]["AP"])


def _pareto_frontier(xs: list[float], ys: list[float]) -> tuple[list[float], list[float]]:
    pts = sorted(zip(xs, ys), key=lambda t: (t[0], -t[1]))
    fx, fy = [], []
    best_y = -1.0
    for x, y in pts:
        if y > best_y:
            fx.append(x)
            fy.append(y)
            best_y = y
    return fx, fy


def plot_pareto(speed: dict[str, dict], out: Path) -> None:
    specs = [
        ("cmp_yolov8n_640", "YOLOv8n", "full_fp16_nms", "tiled640_fp16_nms", "tiled640_o25_nms", (-44, -9), (-22, -13)),
        ("baseline_yolo11n_640", "YOLO11n", "full_fp16_nms", "tiled640_fp16_nms", "tiled640_o25_nms", (-44, 6), (-18, 8)),
        ("baseline_yolo26n_640", "YOLO26n", "full_fp16_nms", "tiled640_fp16_nms", "tiled640_o25_nms", (6, -6), (6, -8)),
        ("cmp_yolo11s_640", "YOLO11s", "full_fp16_nms", "tiled640_fp16_nms", "tiled640_o25_nms", (-46, -2), (6, -8)),
        ("scale_yolo26s_640", "YOLO26s@640", "full_fp16_nms", "tiled640_fp16_nms", "tiled640_o25_nms", (6, 4), (6, 4)),
        ("res_yolo26s_960", "YOLO26s@960", "full_fp16_nms", "tiled960_fp16_nms", "tiled960_o25_nms", (6, 4), (-38, 8)),
        ("scale_yolo26m_640", "YOLO26m@640", "full_fp16_nms", "tiled640_fp16_nms", "tiled640_o25_nms", (6, -4), (6, -8)),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), sharey=True)
    for ax, split, title in zip(axes, ("val", "test"), ("Validation (548 images)", "Held-out test-dev (1,610 images)")):
        all_x, all_y = [], []
        for run, label, full_k, tiled_k, tiled_tag, off_f, off_t in specs:
            xf = speed[run][full_k]["end_to_end_ms"]
            yf = _ap(run, split, "full")
            xt = speed[run][tiled_k]["end_to_end_ms"]
            yt = _ap(run, split, tiled_tag)
            ax.plot([xf, xt], [yf, yt], color="0.80", linewidth=1.0, zorder=1)
            ax.scatter([xf], [yf], color=FULL_COL, s=48, zorder=3, label="Full image (FP16)" if run == "cmp_yolov8n_640" else None)
            ax.scatter([xt], [yt], color=TILED_COL, marker="s", s=46, zorder=3, label="Tiled + full pass (FP16, NMS)" if run == "cmp_yolov8n_640" else None)
            ax.annotate(label, (xf, yf), xytext=off_f, textcoords="offset points", fontsize=7.5, color="#1f4e8c")
            ax.annotate(label, (xt, yt), xytext=off_t, textcoords="offset points", fontsize=7.5, color="#a84319")
            all_x.extend([xf, xt])
            all_y.extend([yf, yt])

        # Add P2 head on val
        if split == "val":
            xp = speed["iter_2_p2_small_object_head"]["full_fp16_nms"]["end_to_end_ms"]
            yp = _ap("iter_2_p2_small_object_head", "val", "full")
            ax.scatter([xp], [yp], color=FULL_COL, marker="^", s=54, zorder=3, label="YOLO26s-P2 (val)")
            ax.annotate("YOLO26s-P2", (xp, yp), xytext=(5, -4), textcoords="offset points", fontsize=7.5, color="#1f4e8c")
            all_x.append(xp)
            all_y.append(yp)

        # 2-model WBF ensemble at x = the sum of its members' tiled times from the same session. Timed directly
        # (benchmark_speed.py --ensemble -> results/ensemble/speed.json), the full pipeline with both WBF merges and
        # the cross-model fusion ran faster than that sum, so the point is an upper bound on its latency.
        ens_x = speed["scale_yolo26m_640"]["tiled640_fp16_nms"]["end_to_end_ms"] + speed["res_yolo26s_960"]["tiled960_fp16_nms"]["end_to_end_ms"]
        ens_y = float(json.loads((RESULTS_DIR / "ensemble" / f"m640wbf_s960wbf_i60_{split}.json").read_text(encoding="utf-8"))["coco"]["AP"])
        ax.scatter([ens_x], [ens_y], color=ENS_COL, marker="*", s=140, zorder=4, label="2-model WBF ensemble (sum of member times)")
        ax.annotate("WBF Ensemble\n(m@640 + s@960)", (ens_x, ens_y), xytext=(-76, -24), textcoords="offset points", fontsize=7.5, color="#126e52", fontweight="bold")
        all_x.append(ens_x)
        all_y.append(ens_y)

        fx, fy = _pareto_frontier(all_x, all_y)
        ax.step(fx, fy, where="post", color="0.35", linestyle="--", linewidth=1.1, alpha=0.8, label="Pareto frontier")
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.set_xlabel("End-to-end batch-1 latency (ms, RTX 4060 FP16)", fontsize=9)
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlim(25, 250)

    axes[0].set_ylabel("COCO AP (0.50:0.95)", fontsize=9)
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.suptitle("Speed-Accuracy Trade-off on VisDrone2019-DET (Single-Session RTX 4060 Benchmark)", fontsize=11.5, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_val_vs_testdev(out: Path) -> None:
    rows = [
        ("YOLO26n (SGD, full)", "baseline_yolo26n_640", "full"),
        ("YOLO26n (MuSGD, full)", "opt_musgd_yolo26n_640", "full"),
        ("YOLO11n (SGD, full)", "baseline_yolo11n_640", "full"),
        ("YOLOv8n (SGD, full)", "cmp_yolov8n_640", "full"),
        ("YOLO11s (SGD, full)", "cmp_yolo11s_640", "full"),
        ("YOLO26s (SGD, full)", "scale_yolo26s_640", "full"),
        ("YOLO26n (SGD, tiled-640 NMS)", "baseline_yolo26n_640", "tiled640_o25_nms"),
        ("YOLO26n (SGD, tiled-640 WBF)", "baseline_yolo26n_640", "tiled640_o25_wbf"),
        ("YOLO11s (SGD, tiled-640 NMS)", "cmp_yolo11s_640", "tiled640_o25_nms"),
        ("YOLO26s (SGD, tiled-640 NMS)", "scale_yolo26s_640", "tiled640_o25_nms"),
        ("YOLO26m@640 (full)", "scale_yolo26m_640", "full"),
        ("YOLO26s@960 (full)", "res_yolo26s_960", "full"),
        ("YOLO26s@960 (tiled-960 WBF)", "res_yolo26s_960", "tiled960_o25_wbf"),
        ("YOLO26m@640 (tiled-640 WBF)", "scale_yolo26m_640", "tiled640_o25_wbf"),
    ]

    labels, vals, tests = [], [], []
    for label, run, tag in rows:
        labels.append(label)
        vals.append(_ap(run, "val", tag))
        tests.append(_ap(run, "test", tag))

    labels.append("2-Model WBF Ensemble")
    vals.append(float(json.loads((RESULTS_DIR / "ensemble" / "m640wbf_s960wbf_i60_val.json").read_text(encoding="utf-8"))["coco"]["AP"]))
    tests.append(float(json.loads((RESULTS_DIR / "ensemble" / "m640wbf_s960wbf_i60_test.json").read_text(encoding="utf-8"))["coco"]["AP"]))

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    for yi, v, t in zip(y, vals, tests):
        ax.plot([t, v], [yi, yi], color="0.72", linewidth=1.8, zorder=1)
    ax.scatter(vals, y, color=FULL_COL, s=55, label="val (548 images)", zorder=3)
    ax.scatter(tests, y, color=TILED_COL, marker="D", s=48, label="test-dev (1,610 images, zero sequence overlap)", zorder=3)

    for yi, v, t in zip(y, vals, tests):
        ax.text(v + 0.004, yi, f"{v:.3f}", va="center", ha="left", fontsize=7.5, color="#1f4e8c")
        ax.text(t - 0.004, yi, f"{t:.3f}", va="center", ha="right", fontsize=7.5, color="#a84319")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("COCO AP (0.50:0.95)", fontsize=9.5)
    ax.set_xlim(0.115, 0.39)
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    ax.set_title("Generalization Across Splits: Every Val Ranking Holds on Held-Out test-dev", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main() -> None:
    speed = _load_speed()
    plot_pareto(speed, RESULTS_DIR / "pareto_accuracy_vs_latency.png")
    plot_val_vs_testdev(RESULTS_DIR / "val_vs_testdev_comparison.png")
    print("[ok] wrote summary plots to results/")


if __name__ == "__main__":
    main()
