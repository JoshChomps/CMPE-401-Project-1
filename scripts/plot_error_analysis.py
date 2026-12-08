"""Error progression and detection confusion matrices from baseline to final ensemble.

    python scripts/plot_error_analysis.py

Evaluates the five headline val configurations at each model's F1-optimal confidence
threshold under the official VisDrone ignored-region protocol (IoU >= 0.50).

Outputs:
    results/error_analysis.json
    results/error_progression.png
    results/confusion_matrix_comparison.png
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from visdrone_yolo.evaluation import CLASS_NAMES, box_iou, drop_ignored, load_ground_truth, match_image, xywh_to_xyxy
from visdrone_yolo.paths import RESULTS_DIR, RUNS_DIR

INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

MILESTONES = [
    ("YOLO26n (full, 640 px)", RUNS_DIR / "baseline_yolo26n_640" / "preds" / "val_full.json"),
    ("YOLO26n (tiled-640, WBF)", RUNS_DIR / "baseline_yolo26n_640" / "preds" / "val_tiled640_o25_wbf.json"),
    ("YOLO26s@960 (full)", RUNS_DIR / "res_yolo26s_960" / "preds" / "val_full.json"),
    ("YOLO26m@640 (tiled, WBF)", RUNS_DIR / "scale_yolo26m_640" / "preds" / "val_tiled640_o25_wbf.json"),
    ("2-Model WBF Ensemble", RUNS_DIR / "_ensemble" / "m640wbf_s960wbf_i60" / "val.json"),
]

FP_CAUSES = [
    ("class confusion", "#f47230", "Class confusion"),
    ("localisation", "#e6ab02", "Localisation"),
    ("background", "#8c96a6", "Background"),
    ("duplicate", "#984ea3", "Duplicate"),
]


def _group(items: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = defaultdict(list)
    for item in items:
        out[item["image_id"]].append(item)
    return out


def _best_f1_threshold(gt_by_img: dict, preds_by_img: dict, image_ids: list[int]) -> float:
    scores, tps, n_gt = [], [], 0
    for i in image_ids:
        gts, preds = gt_by_img.get(i, []), preds_by_img.get(i, [])
        pred_tp, _ = match_image(gts, preds)
        scores.extend(p["score"] for p in preds)
        tps.extend(pred_tp.tolist())
        n_gt += len(gts)
    if not scores:
        return 0.0
    order = np.argsort(-np.array(scores))
    scores_arr = np.array(scores)[order]
    tps_arr = np.array(tps)[order]
    f1 = 2 * np.cumsum(tps_arr) / (np.arange(1, len(tps_arr) + 1) + n_gt)
    return float(scores_arr[int(np.argmax(f1))])


def _analyse(gt_by_img: dict, preds_by_img: dict, image_ids: list[int]) -> dict:
    """TIDE-style false-positive causes. A class-confusion FP overlaps (IoU >= 0.5) an object of another class; it
    is also counted by whether that object was itself detected with its true class (a second, wrong label, which
    multi-label NMS allows) or missed (a genuine mislabel, the only kind a one-to-one confusion matrix can show)."""
    fp_kinds: dict[str, int] = defaultdict(int)
    confusion_on_detected = 0
    tp = fp = n_gt = 0
    for i in image_ids:
        gts, preds = gt_by_img.get(i, []), preds_by_img.get(i, [])
        pred_tp, gt_found = match_image(gts, preds)
        if len(preds):
            fp_idx = np.where(~pred_tp)[0]
            if len(gts) and len(fp_idx):
                ious = box_iou(xywh_to_xyxy([preds[k]["bbox"] for k in fp_idx]), xywh_to_xyxy([g["bbox"] for g in gts]))
                same = (
                    np.array([preds[k]["category_id"] for k in fp_idx])[:, None]
                    == np.array([g["category_id"] for g in gts])[None]
                )
                for row in range(len(fp_idx)):
                    best_same = ious[row][same[row]].max(initial=0.0)
                    best_other = ious[row][~same[row]].max(initial=0.0)
                    if best_same >= 0.5:
                        fp_kinds["duplicate"] += 1
                    elif best_other >= 0.5:
                        fp_kinds["class confusion"] += 1
                        other = np.where(~same[row])[0]
                        confusion_on_detected += bool(gt_found[other[np.argmax(ious[row][other])]])
                    elif max(best_same, best_other) >= 0.1:
                        fp_kinds["localisation"] += 1
                    else:
                        fp_kinds["background"] += 1
            else:
                fp_kinds["background"] += len(fp_idx)
        tp += int(pred_tp.sum())
        fp += int((~pred_tp).sum())
        n_gt += len(gts)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(n_gt, 1)
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "F1": round(2 * precision * recall / max(precision + recall, 1e-9), 4),
        "TP": tp,
        "FP": fp,
        "FN": n_gt - tp,
        "false_positives": {k: fp_kinds.get(k, 0) for k, _, _ in FP_CAUSES},
        "class_confusion_on_detected_object": confusion_on_detected,
    }


def _confusion_matrix(gt_by_img: dict, preds_by_img: dict, image_ids: list[int], iou_thr: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Build 11x11 detection confusion matrix: rows=predicted (0..9, FN), cols=true (0..9, FP)."""
    n_cls = len(CLASS_NAMES)
    raw = np.zeros((n_cls + 1, n_cls + 1), dtype=int)
    for i in image_ids:
        gts, preds = gt_by_img.get(i, []), preds_by_img.get(i, [])
        pred_tp, gt_found = match_image(gts, preds, iou_thr=iou_thr)
        for p, is_tp in zip(preds, pred_tp):
            if is_tp:
                c = p["category_id"]
                raw[c, c] += 1

        unmatched_p = [idx for idx, is_tp in enumerate(pred_tp) if not is_tp]
        unmatched_g = [idx for idx, found in enumerate(gt_found) if not found]
        used_p, used_g = set(), set()

        if unmatched_p and unmatched_g:
            p_boxes = xywh_to_xyxy([preds[idx]["bbox"] for idx in unmatched_p])
            g_boxes = xywh_to_xyxy([gts[idx]["bbox"] for idx in unmatched_g])
            ious = box_iou(p_boxes, g_boxes)
            # Match remaining predictions in descending score order to highest-IoU remaining GT
            order = sorted(range(len(unmatched_p)), key=lambda r: -preds[unmatched_p[r]]["score"])
            avail = np.ones(len(unmatched_g), bool)
            for r in order:
                if not avail.any():
                    break
                best_c = int(np.argmax(np.where(avail, ious[r], -1.0)))
                if ious[r, best_c] >= iou_thr:
                    p_cls = preds[unmatched_p[r]]["category_id"]
                    g_cls = gts[unmatched_g[best_c]]["category_id"]
                    raw[p_cls, g_cls] += 1
                    used_p.add(r)
                    used_g.add(best_c)
                    avail[best_c] = False

        for c_idx, g_idx in enumerate(unmatched_g):
            if c_idx not in used_g:
                raw[n_cls, gts[g_idx]["category_id"]] += 1
        for r, p_idx in enumerate(unmatched_p):
            if r not in used_p:
                raw[preds[p_idx]["category_id"], n_cls] += 1

    norm = np.full((n_cls + 1, n_cls + 1), np.nan, dtype=float)
    col_sums = raw.sum(axis=0)
    for col in range(n_cls + 1):
        if col_sums[col] > 0:
            norm[:, col] = raw[:, col] / col_sums[col]
    norm[n_cls, n_cls] = np.nan
    return raw, norm


def plot_error_progression(records: list[dict], n_images: int, out_path: Path) -> None:
    labels = [r["label"] for r in records]
    y = np.arange(len(records))
    n_gt = records[0]["TP"] + records[0]["FN"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), sharey=True, dpi=160)

    # Left panel: TP vs FN (stacked to 100% of GT objects)
    tp_pct = np.array([100.0 * r["TP"] / n_gt for r in records])
    fn_pct = np.array([100.0 * r["FN"] / n_gt for r in records])
    ax1.barh(y, tp_pct, height=0.58, color="#257de0", label="True positives (TP / recall)")
    ax1.barh(y, fn_pct, left=tp_pct, height=0.58, color="#d9dde3", label="Missed objects (FN)")
    for yi, tp_v, fn_v, r in zip(y, tp_pct, fn_pct, records):
        ax1.text(tp_v / 2, yi, f"{tp_v:.1f}% ({r['TP']:,})", va="center", ha="center", color="white", fontsize=8, fontweight="bold")
        ax1.text(tp_v + fn_v / 2, yi, f"{fn_v:.1f}% ({r['FN']:,})", va="center", ha="center", color=INK, fontsize=8)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel(f"Share of {n_gt:,} non-ignored val ground-truth objects (%)", color=INK2, fontsize=9)
    ax1.set_title("Ground-truth recall (TP vs. FN)", loc="left", color=INK, fontsize=10.5)
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.2)

    # Right panel: False positives by cause
    left = np.zeros(len(records))
    for key, color, title in FP_CAUSES:
        vals = np.array([r["false_positives"][key] for r in records], dtype=float)
        ax2.barh(y, vals, left=left, height=0.58, color=color, label=title)
        left += vals
    for yi, total_fp, r in zip(y, left, records):
        ax2.text(total_fp + 180, yi, f"{int(total_fp):,} FP (P={100 * r['precision']:.1f}%)", va="center", ha="left", color=INK, fontsize=8)
    ax2.set_xlim(0, max(left) * 1.33)
    ax2.set_xlabel("False positive count (IoU >= 0.50 operating point)", color=INK2, fontsize=9)
    ax2.set_title("False positives by cause (FP)", loc="left", color=INK, fontsize=10.5)
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=8.0)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8, color=INK)
    ax1.invert_yaxis()

    for ax in (ax1, ax2):
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, labelsize=8.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)

    fig.suptitle("Error Breakdown Across Study Milestones (val, Official Protocol)", color=INK, fontsize=11.5, x=0.02, ha="left", y=0.97)
    fig.text(
        0.02,
        0.015,
        f"Evaluated at each model's F1-optimal confidence on {n_images} val images ({n_gt:,} GT boxes). "
        "True negatives (TN) are undefined in object detection.",
        color=INK2,
        fontsize=7.8,
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.93))
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)


def plot_confusion_matrices(baseline_rec: dict, ensemble_rec: dict, out_path: Path) -> None:
    x_labels = CLASS_NAMES + ["background (FP)"]
    y_labels = CLASS_NAMES + ["missed (FN)"]
    n_cls = len(CLASS_NAMES)

    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(color="#efefef")

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.4), sharey=True, dpi=160)
    im = None
    panels = [
        (axes[0], baseline_rec, f"Baseline: YOLO26n (full, 640 px)\nRecall={100*baseline_rec['recall']:.1f}%, P={100*baseline_rec['precision']:.1f}%, F1={baseline_rec['F1']:.3f}"),
        (axes[1], ensemble_rec, f"Final: 2-Model WBF Ensemble\nRecall={100*ensemble_rec['recall']:.1f}%, P={100*ensemble_rec['precision']:.1f}%, F1={ensemble_rec['F1']:.3f}"),
    ]
    for ax, rec, subtitle in panels:
        norm = np.array(rec["cm_norm"], dtype=float)
        im = ax.imshow(np.ma.masked_invalid(norm), cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal")
        for r in range(n_cls + 1):
            for c in range(n_cls + 1):
                if r == n_cls and c == n_cls:
                    ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, hatch="///", edgecolor="#b0b0b0", linewidth=0.6))
                    ax.text(c, r, "—", ha="center", va="center", color=INK2, fontsize=9, fontweight="bold")
                    continue
                val = norm[r, c]
                if not np.isnan(val) and val >= 0.01:
                    color = "white" if val >= 0.50 else INK
                    ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=color, fontsize=7.0)
        ax.axhline(n_cls - 0.5, color="#888888", linewidth=1.0, linestyle="--")
        ax.axvline(n_cls - 0.5, color="#888888", linewidth=1.0, linestyle="--")
        ax.set_xticks(np.arange(n_cls + 1))
        ax.set_xticklabels(x_labels, rotation=42, ha="right", fontsize=8.0, color=INK)
        ax.set_yticks(np.arange(n_cls + 1))
        ax.set_yticklabels(y_labels, fontsize=8.2, color=INK)
        ax.set_xlabel("True class", color=INK2, fontsize=9)
        ax.set_title(subtitle, loc="left", color=INK, fontsize=9.8, pad=8)
        for spine in ax.spines.values():
            spine.set_color(AXIS)

    axes[0].set_ylabel("Predicted class", color=INK2, fontsize=9)
    fig.subplots_adjust(left=0.10, right=0.91, top=0.84, bottom=0.22, wspace=0.08)
    cbar_ax = fig.add_axes([0.925, 0.22, 0.015, 0.62])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.ax.tick_params(labelsize=8, colors=INK2)
    cbar.set_label("Column-normalized rate", color=INK2, fontsize=8.5)

    fig.suptitle("Normalized Detection Confusion Matrices: Baseline vs. Final Ensemble (val, Official Protocol)", color=INK, fontsize=11.5, x=0.03, ha="left", y=0.96)
    fig.text(
        0.03,
        0.02,
        "IoU >= 0.50 at F1-optimal confidence. Diagonal = per-class recall (TP); bottom row = missed objects (FN); right column = unmatched FP share; (background, background) = — (TN undefined).",
        color=INK2,
        fontsize=7.8,
    )
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)


def main() -> None:
    gt = load_ground_truth("val")
    image_ids = [im["id"] for im in gt["images"]]
    gt_by_img = _group(drop_ignored(gt["annotations"], gt))

    records = []
    for label, pred_path in MILESTONES:
        raw_preds = json.loads(pred_path.read_text(encoding="utf-8"))
        candidates = drop_ignored([d for d in raw_preds if d["score"] >= 0.01], gt)
        conf = _best_f1_threshold(gt_by_img, _group(candidates), image_ids)
        kept = _group([d for d in candidates if d["score"] >= conf])
        summary = _analyse(gt_by_img, kept, image_ids)
        rec = {"label": label, "pred_path": pred_path.relative_to(RUNS_DIR.parent).as_posix(), "conf": round(conf, 4),
               **summary}
        if label in (MILESTONES[0][0], MILESTONES[-1][0]):
            cm_raw, cm_norm = _confusion_matrix(gt_by_img, kept, image_ids)
            rec["cm_raw"] = cm_raw.tolist()
            rec["cm_norm"] = [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in cm_norm]
        records.append(rec)
        print(f"[ok] {label}: conf={conf:.4f} P={rec['precision']:.4f} R={rec['recall']:.4f} F1={rec['F1']:.4f} TP={rec['TP']} FP={rec['FP']} FN={rec['FN']}")

    payload = {
        "split": "val",
        "images": len(image_ids),
        "gt_objects": sum(len(gt_by_img.get(i, [])) for i in image_ids),
        "protocol": "official (ignored regions dropped), IoU >= 0.50, F1-optimal confidence",
        "classes": CLASS_NAMES,
        "milestones": records,
    }
    (RESULTS_DIR / "error_analysis.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_error_progression(records, len(image_ids), RESULTS_DIR / "error_progression.png")
    plot_confusion_matrices(records[0], records[-1], RESULTS_DIR / "confusion_matrix_comparison.png")
    print("[ok] wrote results/error_analysis.json, results/error_progression.png, results/confusion_matrix_comparison.png")


if __name__ == "__main__":
    main()
