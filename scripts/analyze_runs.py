"""Part I/II analysis: train-vs-val loss curves, metric curves, and a fitting diagnosis per run.

Reads runs/<name>/results.csv (+ args.yaml) and writes tracked outputs to results/<name>/:
    loss_curves.png     train vs val for every loss component (+ summed total)
    metric_curves.png   mAP50, mAP50-95, precision, recall per epoch
    summary.json        best/final metrics, loss gaps, and the convergence/fit diagnosis

With several runs, also writes a markdown comparison table (Part III/V):
    python scripts/analyze_runs.py baseline_yolo26n_640 baseline_yolo11n_640 --table results/part1_baselines.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from visdrone_yolo.paths import RESULTS_DIR, RUNS_DIR

TRAIN_COLOR, VAL_COLOR = "#2a78d6", "#eb6834"  # categorical slots 1 & 2 (CVD-validated pair)
METRICS = {
    "metrics/mAP50(B)": "mAP@0.50",
    "metrics/mAP50-95(B)": "mAP@0.50:0.95",
    "metrics/precision(B)": "Precision",
    "metrics/recall(B)": "Recall",
}
# Thresholds for the automatic diagnosis (relative changes, deliberately conservative).
OVERFIT_RISE = 0.02  # val loss ended >2% above its minimum
PLATEAU_GAIN = 0.005  # mAP50-95 gained <0.5 points over the final 20% of epochs


def load_run(run_dir: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(run_dir / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    args = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8"))
    return df, args


def loss_components(df: pd.DataFrame) -> list[str]:
    """Components logged for both splits, e.g. box_loss, cls_loss, dfl_loss (all-zero ones dropped)."""
    comps = [c.split("/", 1)[1] for c in df.columns if c.startswith("train/")]
    return [c for c in comps if f"val/{c}" in df.columns and df[f"train/{c}"].abs().sum() > 0]


def diagnose(df: pd.DataFrame, comps: list[str], close_mosaic_epoch: int | None) -> dict:
    epochs = df["epoch"].to_numpy()
    train_total = df[[f"train/{c}" for c in comps]].sum(axis=1)
    val_total = df[[f"val/{c}" for c in comps]].sum(axis=1)
    i_min = int(val_total.idxmin())
    val_rise = float(val_total.iloc[-1] / val_total.iloc[i_min] - 1)
    tail = min(len(df), max(2, len(df) // 5))
    map_tail_gain = float(df["metrics/mAP50-95(B)"].iloc[-1] - df["metrics/mAP50-95(B)"].iloc[-tail])
    train_tail_drop = float(1 - train_total.iloc[-1] / train_total.iloc[-tail])
    val_tail_drop = float(1 - val_total.iloc[-1] / val_total.iloc[-tail])
    cls_gap = (
        float(df["val/cls_loss"].iloc[-1] - df["train/cls_loss"].iloc[-1])
        if "val/cls_loss" in df.columns and "train/cls_loss" in df.columns
        else 0.0
    )

    findings = []
    if len(df) < 5:
        findings.append(f"too few epochs ({len(df)}) to diagnose fitting")
    elif val_rise > OVERFIT_RISE and i_min < len(df) - 1:
        findings.append(
            f"overfitting: val loss bottomed at epoch {int(epochs[i_min])} and ended {val_rise:.1%} higher "
            "while train loss kept falling"
        )
    if len(df) < 5:
        pass
    elif map_tail_gain > PLATEAU_GAIN:
        findings.append(
            f"not converged: mAP50-95 still rose {map_tail_gain * 100:.2f} pts over the last {tail} epochs "
            "(more epochs likely help)"
        )
    elif train_tail_drop < 0.02 and val_rise <= OVERFIT_RISE:
        findings.append(
            "plateau without overfitting: both losses flat at the end. If absolute mAP is low this points to "
            "underfitting (capacity / input resolution), not too little training"
        )
    elif val_rise <= OVERFIT_RISE and val_tail_drop < 0.01 and train_tail_drop > 0.03 and cls_gap > 0.12:
        findings.append(
            f"mild generalization plateau: val loss flattened ({val_tail_drop:.1%} drop over last {tail} epochs) "
            f"while train loss fell {train_tail_drop:.1%} (cls gap {cls_gap:+.2f})"
        )
    if not findings:
        findings.append("converging normally: val loss at or near its minimum, no clear over/underfitting")

    return {
        "epochs_run": int(epochs[-1]),
        "val_total_loss_min_epoch": int(epochs[i_min]),
        "val_total_loss_rise_from_min": round(val_rise, 4),
        "final_train_total_loss": round(float(train_total.iloc[-1]), 4),
        "final_val_total_loss": round(float(val_total.iloc[-1]), 4),
        "final_gap_val_minus_train": round(float(val_total.iloc[-1] - train_total.iloc[-1]), 4),
        "final_cls_gap_val_minus_train": round(cls_gap, 4),
        "mAP50_95_gain_last_20pct": round(map_tail_gain, 4),
        "train_loss_drop_last_20pct": round(train_tail_drop, 4),
        "val_loss_drop_last_20pct": round(val_tail_drop, 4),
        "close_mosaic_epoch": close_mosaic_epoch,
        "findings": findings,
        "caveat": "train losses are measured on augmented (mosaic) batches and val losses on clean images, "
        "so the absolute gap is biased; trends (val rising vs train falling) are what diagnose fitting.",
    }


def _style(ax, title: str) -> None:
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("epoch", fontsize=9)
    ax.tick_params(labelsize=8)


def _mark_close_mosaic(ax, epoch: int | None) -> None:
    if epoch:
        x = epoch + 0.5  # mosaic is still on at `epoch` and switches off entering `epoch + 1`
        ax.axvline(x, color="0.55", linewidth=0.8, linestyle=":")
        ax.text(x, ax.get_ylim()[1], " mosaic off", fontsize=7, color="0.4", va="top")


def plot_losses(df: pd.DataFrame, comps: list[str], name: str, cm_epoch: int | None, out: Path) -> None:
    panels = comps + ["total"]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.2))
    for ax, comp in zip(axes, panels):
        cols = comps if comp == "total" else [comp]
        tr = df[[f"train/{c}" for c in cols]].sum(axis=1)
        va = df[[f"val/{c}" for c in cols]].sum(axis=1)
        ax.plot(df["epoch"], tr, color=TRAIN_COLOR, linewidth=2, label="train")
        ax.plot(df["epoch"], va, color=VAL_COLOR, linewidth=2, linestyle="--", label="val")
        _style(ax, comp.replace("_", " "))
        _mark_close_mosaic(ax, cm_epoch)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"{name}: train vs val loss", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_metrics(df: pd.DataFrame, name: str, cm_epoch: int | None, out: Path) -> None:
    # Separate small multiples rather than one crowded axis: each metric reads on its own scale.
    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.6 * len(METRICS), 3.0))
    for ax, (col, label) in zip(axes, METRICS.items()):
        ax.plot(df["epoch"], df[col], color=TRAIN_COLOR, linewidth=2)
        best = df[col].idxmax()
        ax.plot(df["epoch"][best], df[col][best], "o", color=TRAIN_COLOR, markersize=5)
        ax.annotate(f"{df[col][best]:.3f}", (df["epoch"][best], df[col][best]), fontsize=7,
                    xytext=(0, 6), textcoords="offset points", ha="center")
        _style(ax, label)
        _mark_close_mosaic(ax, cm_epoch)
    fig.suptitle(f"{name}: validation metrics", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def training_hours(df: pd.DataFrame) -> tuple[float | None, bool]:
    """Total training time and whether resumes/sleep spikes made it uncontrolled.

    Ultralytics restarts the cumulative `time` column when a run is resumed, so add the last value of
    every segment before each reset.
    """
    if "time" not in df:
        return None, False
    t = df["time"].to_numpy(dtype=float)
    resets = [i for i in range(1, len(t)) if t[i] < t[i - 1]]
    deltas = [t[i] - t[i - 1] for i in range(1, len(t)) if t[i] >= t[i - 1]]
    med = float(np.median(deltas)) if deltas else 0.0
    spike = bool(med > 0 and any(d > 3.0 * med for d in deltas))
    total_h = round((t[-1] + sum(t[i - 1] for i in resets)) / 3600, 3)
    return total_h, bool(resets or spike)


def model_name(run: str, args: dict) -> str:
    """Resolve human-readable architecture label from experiments.yaml (preserving P2/partial tags)."""
    try:
        from visdrone_yolo.experiments import resolve_experiment

        exp = resolve_experiment(run)
        stem = Path(str(exp["model"])).stem
        if exp.get("p2_head"):
            return f"{stem}-p2"
        if exp.get("transfer_layers"):
            return f"{stem} (partial)"
        return Path(str(exp["model"])).name
    except KeyError:
        return Path(str(args["model"])).name


def analyze(run_dir: Path, out_root: Path) -> dict:
    df, args = load_run(run_dir)
    name = run_dir.name
    comps = loss_components(df)
    n_epochs, close_mosaic = int(args.get("epochs", len(df))), int(args.get("close_mosaic", 0))
    cm_epoch = n_epochs - close_mosaic if 0 < close_mosaic < n_epochs else None

    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_losses(df, comps, name, cm_epoch, out_dir / "loss_curves.png")
    plot_metrics(df, name, cm_epoch, out_dir / "metric_curves.png")

    best = df["metrics/mAP50-95(B)"].idxmax()
    pick = lambda row: {label: round(float(df.loc[row, col]), 4) for col, label in METRICS.items()}  # noqa: E731
    hours, uncontrolled = training_hours(df)
    summary = {
        "run": name,
        "model": model_name(name, args),
        "settings": {k: args.get(k) for k in ("imgsz", "epochs", "batch", "optimizer", "lr0", "cos_lr",
                                                "mosaic", "mixup", "close_mosaic", "weight_decay", "seed")},
        "train_hours": hours,
        "train_hours_uncontrolled": uncontrolled,
        "colab": (run_dir / "colab_sessions.txt").exists(),
        "best_epoch": int(df.loc[best, "epoch"]),
        "best": pick(best),
        "final": pick(df.index[-1]),
        "diagnosis": diagnose(df, comps, cm_epoch),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def markdown_table(summaries: list[dict]) -> str:
    head = "| Run | Model | imgsz | epochs | batch | mAP50 | mAP50-95 | P | R | best ep | hours | diagnosis |"
    rows = [head, "|" + "---|" * 12]
    for s in summaries:
        b, st = s["best"], s["settings"]
        hrs = f"{s['train_hours']}"
        tags = []
        if s.get("colab"):
            tags.append("T4")
        if s.get("train_hours_uncontrolled"):
            tags.append("*")
        if tags:
            hrs += " (" + ",".join(tags) + ")"
        rows.append(
            f"| {s['run']} | {s['model']} | {st['imgsz']} | {s['diagnosis']['epochs_run']} | {st['batch']} | "
            f"{b['mAP@0.50']:.3f} | {b['mAP@0.50:0.95']:.3f} | {b['Precision']:.3f} | {b['Recall']:.3f} | "
            f"{s['best_epoch']} | {hrs} | {s['diagnosis']['findings'][0].split(':')[0]} |"
        )
    rows.append("")
    rows.append("*`T4`: trained on Google Colab Tesla T4 (all others on local RTX 4060). `*`: wall-clock hours include watchdog pauses/resumes or system sleep spikes.*")
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="Run names under runs/ (or paths to run directories)")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR, help="Output root (default: results/)")
    parser.add_argument("--table", type=Path, help="Also write a markdown comparison table here")
    args = parser.parse_args()

    summaries = []
    for run in args.runs:
        run_dir = Path(run) if Path(run).is_dir() else RUNS_DIR / run
        summary = analyze(run_dir, args.out)
        summaries.append(summary)
        print(f"[ok] {summary['run']}: best mAP50-95={summary['best']['mAP@0.50:0.95']:.4f} "
              f"@ epoch {summary['best_epoch']}")
        for finding in summary["diagnosis"]["findings"]:
            print(f"     - {finding}")
    if args.table:
        args.table.parent.mkdir(parents=True, exist_ok=True)
        args.table.write_text(markdown_table(summaries), encoding="utf-8")
        print(f"[ok] wrote {args.table}")


if __name__ == "__main__":
    main()
