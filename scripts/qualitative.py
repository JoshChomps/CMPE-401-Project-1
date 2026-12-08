"""Qualitative comparison and error breakdown for one or more prediction sets.

Prediction sets come from scripts/predict_eval.py (runs/<run>/preds/<split>_<tag>.json) and are named RUN:TAG:

    python scripts/qualitative.py --name nms_vs_tiled --split val \\
        --preds baseline_yolo26n_640:full baseline_yolo26n_640:tiled640_o25_nms

Writes results/qualitative/<name>/:
  panels/<image>.jpg   one column per set (plus ground truth): the full frame on top, a zoom on the densest
                       window below. Boxes: TP blue, FP orange, missed GT aqua; ignored regions shaded grey.
  breakdown.md/.json   at the --conf operating point, for each set: precision/recall/F1, recall by object size, crowd density,
                       occlusion level and class, and false positives split into localisation errors,
                       class confusions, duplicates and background.

Images are chosen by --select: dense (most GT), sparse (fewest, >= 5 GT), random, and disagree (biggest recall
difference between the first two sets), e.g. --select dense:3,disagree:3,random:2. --conf best (default) uses each set's F1-optimal threshold.
Matching follows the official protocol: boxes mostly inside ignored regions are dropped first.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from visdrone_yolo.evaluation import (
    CLASS_NAMES, OCCLUSION_NAMES, box_iou, drop_ignored, image_paths, load_ground_truth, match_image, xywh_to_xyxy,
)
from visdrone_yolo.inference import read_image
from visdrone_yolo.paths import RESULTS_DIR, RUNS_DIR

# BGR versions of a CVD-checked categorical trio (blue / orange / aqua); identity is also given by the legend.
TP_COLOR, FP_COLOR, FN_COLOR, GT_COLOR = (214, 120, 42), (52, 104, 235), (122, 175, 27), (245, 245, 245)
SIZE_BUCKETS = [("tiny <16px", 0, 16), ("small 16-32px", 16, 32), ("medium 32-96px", 32, 96), ("large >=96px", 96, 1e9)]
DENSITY_BUCKETS = [("sparse <30/img", 0, 30), ("medium 30-100/img", 30, 100), ("dense >100/img", 100, 10**9)]
PANEL_W, CROP = 720, 400  # panel width (px); zoom window side in original pixels


def load_preds(spec: str, split: str) -> tuple[str, list[dict]]:
    run, tag = spec.split(":", 1)
    path = RUNS_DIR / run / "preds" / f"{split}_{tag}.json"
    if not path.exists():
        raise SystemExit(f"missing {path}; create it with scripts/predict_eval.py {run} --split {split} ...")
    return spec, json.loads(path.read_text(encoding="utf-8"))


def group(items: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = defaultdict(list)
    for item in items:
        out[item["image_id"]].append(item)
    return out


def size_bucket(box: list[float]) -> str:
    side = (box[2] * box[3]) ** 0.5
    return next(name for name, lo, hi in SIZE_BUCKETS if lo <= side < hi)


def density_bucket(n_objects: int) -> str:
    """Crowd density of an image (val averages ~71 objects/image), used to test the crowded-scene claims."""
    return next(name for name, lo, hi in DENSITY_BUCKETS if lo <= n_objects < hi)


def analyse(gt_by_img: dict, preds_by_img: dict, image_ids: list[int]) -> tuple[dict, dict]:
    """Per-image (pred_is_tp, gt_found, fp_kind) plus aggregate counts for one prediction set."""
    per_image, agg = {}, defaultdict(lambda: [0, 0])  # key -> [found, total]
    fp_kinds: dict[str, int] = defaultdict(int)
    tp = fp = 0
    for i in image_ids:
        gts, preds = gt_by_img.get(i, []), preds_by_img.get(i, [])
        pred_tp, gt_found = match_image(gts, preds)
        kinds = np.array([""] * len(preds), dtype=object)
        if len(preds):
            fp_idx = np.where(~pred_tp)[0]
            if len(gts) and len(fp_idx):
                ious = box_iou(xywh_to_xyxy([preds[k]["bbox"] for k in fp_idx]), xywh_to_xyxy([g["bbox"] for g in gts]))
                same = np.array([preds[k]["category_id"] for k in fp_idx])[:, None] == np.array(
                    [g["category_id"] for g in gts])[None]
                for row, k in enumerate(fp_idx):
                    best_same = ious[row][same[row]].max(initial=0.0)
                    best_other = ious[row][~same[row]].max(initial=0.0)
                    if best_same >= 0.5:
                        kinds[k] = "duplicate"  # overlaps a same-class GT that another box already claimed
                    elif best_other >= 0.5:
                        kinds[k] = "class confusion"
                    elif max(best_same, best_other) >= 0.1:
                        kinds[k] = "localisation"
                    else:
                        kinds[k] = "background"
            else:
                kinds[fp_idx] = "background"
            for kind in kinds[~pred_tp]:
                fp_kinds[kind] += 1
        tp, fp = tp + int(pred_tp.sum()), fp + int((~pred_tp).sum())
        density = f"density: {density_bucket(len(gts))}"
        for g, found in zip(gts, gt_found):
            for key in ("all", f"size: {size_bucket(g['bbox'])}", f"occlusion: {OCCLUSION_NAMES[g['occlusion']]}",
                        f"class: {CLASS_NAMES[g['category_id']]}", density):
                agg[key][0] += int(found)
                agg[key][1] += 1
        per_image[i] = (pred_tp, gt_found)
    n_gt = agg["all"][1]
    precision, recall = tp / max(tp + fp, 1), tp / max(n_gt, 1)
    summary = {
        "precision": round(precision, 4), "recall": round(recall, 4),
        "F1": round(2 * precision * recall / max(precision + recall, 1e-9), 4),
        "TP": tp, "FP": fp, "FN": n_gt - tp,
        "recall_by": {k: {"recall": round(f / t, 4), "n": t} for k, (f, t) in sorted(agg.items()) if k != "all"},
        "false_positives": dict(sorted(fp_kinds.items(), key=lambda kv: -kv[1])),
    }
    return summary, per_image


def best_f1_threshold(gt_by_img: dict, preds_by_img: dict, image_ids: list[int]) -> tuple[float, float]:
    """Confidence threshold maximising F1, and that F1.

    Exact from one matching pass: greedy matching goes in descending score order, so dropping lower-scored
    boxes never changes which GT the higher-scored ones claimed. TP(t) = matched predictions scoring >= t.
    """
    scores, tps, n_gt = [], [], 0
    for i in image_ids:
        gts, preds = gt_by_img.get(i, []), preds_by_img.get(i, [])
        pred_tp, _ = match_image(gts, preds)
        scores += [p["score"] for p in preds]
        tps += pred_tp.tolist()
        n_gt += len(gts)
    order = np.argsort(-np.array(scores))
    scores, tps = np.array(scores)[order], np.array(tps)[order]
    tp_cum, n_pred = np.cumsum(tps), np.arange(1, len(tps) + 1)
    f1 = 2 * tp_cum / (n_pred + n_gt)
    k = int(np.argmax(f1))
    return round(float(scores[k]), 4), round(float(f1[k]), 4)


def select_images(spec: str, gt_by_img: dict, image_ids: list[int], per_image: list[dict], seed: int) -> list[int]:
    counts = {i: len(gt_by_img.get(i, [])) for i in image_ids}
    chosen: list[int] = []

    def take(candidates, n):
        for i in candidates:
            if n <= 0:
                break
            if i not in chosen:
                chosen.append(i)
                n -= 1

    rng = random.Random(seed)
    for part in filter(None, spec.split(",")):
        kind, n = part.split(":")
        n = int(n)
        if kind == "dense":
            take(sorted(image_ids, key=lambda i: -counts[i]), n)
        elif kind == "sparse":
            take(sorted((i for i in image_ids if counts[i] >= 5), key=lambda i: counts[i]), n)
        elif kind == "random":
            take(rng.sample(image_ids, len(image_ids)), n)
        elif kind == "disagree" and len(per_image) >= 2:
            def recall(pi, i):
                found = pi[i][1]
                return found.mean() if len(found) else 0.0
            gap = {i: abs(recall(per_image[0], i) - recall(per_image[1], i)) for i in image_ids if counts[i] >= 10}
            take(sorted(gap, key=lambda i: -gap[i]), n)
    return chosen


def densest_window(gts: list[dict], width: int, height: int) -> tuple[int, int, int]:
    side = min(CROP, width, height)
    if not gts:
        return 0, 0, side
    centres = np.array([[g["bbox"][0] + g["bbox"][2] / 2, g["bbox"][1] + g["bbox"][3] / 2] for g in gts])
    best, best_xy = -1, (0, 0)
    for y in range(0, max(height - side, 0) + 1, 40):
        for x in range(0, max(width - side, 0) + 1, 40):
            inside = ((centres[:, 0] >= x) & (centres[:, 0] < x + side) & (centres[:, 1] >= y) & (centres[:, 1] < y + side)).sum()
            if inside > best:
                best, best_xy = inside, (x, y)
    return best_xy[0], best_xy[1], side


def draw_boxes(img: np.ndarray, boxes: list, colors: list, scale: float, dx: float = 0, dy: float = 0) -> None:
    for box, color in zip(boxes, colors):
        x0, y0 = int((box[0] - dx) * scale), int((box[1] - dy) * scale)
        x1, y1 = int((box[0] + box[2] - dx) * scale), int((box[1] + box[3] - dy) * scale)
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2 if scale > 1 else 1, cv2.LINE_AA)


def shade_ignored(img: np.ndarray, regions: list, scale: float, dx: float = 0, dy: float = 0) -> None:
    overlay = img.copy()
    for x, y, w, h in regions:
        cv2.rectangle(overlay, (int((x - dx) * scale), int((y - dy) * scale)),
                      (int((x + w - dx) * scale), int((y + h - dy) * scale)), (128, 128, 128), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)


def render_column(image, title, stats, boxes, colors, ignored, window) -> np.ndarray:
    h, w = image.shape[:2]
    scale = PANEL_W / w
    full = cv2.resize(image, (PANEL_W, int(h * scale)), interpolation=cv2.INTER_AREA)
    shade_ignored(full, ignored, scale)
    draw_boxes(full, boxes, colors, scale)
    x, y, side = window
    cv2.rectangle(full, (int(x * scale), int(y * scale)), (int((x + side) * scale), int((y + side) * scale)),
                  (255, 255, 255), 1, cv2.LINE_AA)
    zscale = PANEL_W / side
    zoom = cv2.resize(image[y:y + side, x:x + side], (PANEL_W, PANEL_W), interpolation=cv2.INTER_CUBIC)
    shade_ignored(zoom, ignored, zscale, x, y)
    draw_boxes(zoom, boxes, colors, zscale, x, y)
    header = np.full((56, PANEL_W, 3), 32, np.uint8)
    cv2.putText(header, title[:60], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(header, stats, (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([header, full, np.full((4, PANEL_W, 3), 32, np.uint8), zoom])


def legend_bar(width: int) -> np.ndarray:
    bar = np.full((34, width, 3), 20, np.uint8)
    x = 10
    for label, color in (("true positive", TP_COLOR), ("false positive", FP_COLOR), ("missed GT", FN_COLOR),
                         ("ground truth", GT_COLOR), ("ignored region", (128, 128, 128))):
        cv2.rectangle(bar, (x, 10), (x + 22, 24), color, -1)
        cv2.putText(bar, label, (x + 30, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        x += 40 + 9 * len(label)
    return bar


def markdown(summaries: dict, conf: float) -> str:
    names = list(summaries)
    lines = [f"Operating point: confidence {conf} (best = each set's F1-optimal threshold), IoU >= 0.5, ignored regions removed.", "",
             "| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key in ("conf", "precision", "recall", "F1", "TP", "FP", "FN"):
        lines.append(f"| {key} | " + " | ".join(str(summaries[n][key]) for n in names) + " |")
    keys = list(summaries[names[0]]["recall_by"])
    lines += ["", "**Recall by group** (GT count in brackets)", "",
              "| Group | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in keys:
        n = summaries[names[0]]["recall_by"][k]["n"]
        lines.append(f"| {k} ({n}) | " + " | ".join(f"{summaries[s]['recall_by'][k]['recall']:.3f}" for s in names) + " |")
    kinds = sorted({k for s in summaries.values() for k in s["false_positives"]})
    lines += ["", "**False positives by cause**", "", "| Cause | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in kinds:
        lines.append(f"| {k} | " + " | ".join(str(summaries[s]["false_positives"].get(k, 0)) for s in names) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preds", nargs="+", required=True, help="RUN:TAG prediction sets (first two drive 'disagree')")
    p.add_argument("--split", default="val", choices=("val", "test"))
    p.add_argument("--name", required=True, help="Output folder under results/qualitative/")
    p.add_argument("--conf", default="best",
                   help="Confidence threshold for drawing and counting, or 'best' for each set's F1-optimal one "
                        "(fairer: modes such as the NMS-free head score on different scales)")
    p.add_argument("--select", default="dense:3,disagree:3,sparse:1,random:2")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    gt = load_ground_truth(args.split)
    gt_by_img = group(drop_ignored(gt["annotations"], gt))
    sets = [load_preds(s, args.split) for s in args.preds]
    # Score only images every set covers (predict_eval --limit makes partial sets).
    image_ids = sorted(set.intersection(*[{im["id"] for im in gt["images"]}] + [
        set(range(max((d["image_id"] for d in preds), default=-1) + 1)) for _, preds in sets]))

    summaries, per_image, preds_by_set = {}, [], []
    for name, preds in sets:
        candidates = drop_ignored([d for d in preds if d["score"] >= 0.01], gt)
        if args.conf == "best":
            conf, _ = best_f1_threshold(gt_by_img, group(candidates), image_ids)
        else:
            conf = float(args.conf)
        by_img = group([d for d in candidates if d["score"] >= conf])
        summary, pi = analyse(gt_by_img, by_img, image_ids)
        summary = {"conf": conf, **summary}
        summaries[name], per_image, preds_by_set = summary, per_image + [pi], preds_by_set + [by_img]
        print(f"[ok] {name}: conf>={conf} P={summary['precision']:.3f} R={summary['recall']:.3f} F1={summary['F1']:.3f}")

    out = RESULTS_DIR / "qualitative" / args.name
    (out / "panels").mkdir(parents=True, exist_ok=True)
    (out / "breakdown.json").write_text(json.dumps({"split": args.split, "conf": args.conf, "sets": summaries},
                                                   indent=2), encoding="utf-8")
    (out / "breakdown.md").write_text(markdown(summaries, args.conf), encoding="utf-8")

    paths = image_paths(args.split)
    chosen = select_images(args.select, gt_by_img, image_ids, per_image, args.seed)
    for i in chosen:
        image = read_image(paths[i])
        h, w = image.shape[:2]
        gts, ignored = gt_by_img.get(i, []), gt["ignore"].get(i, [])
        window = densest_window(gts, w, h)
        columns = [render_column(image, f"ground truth - {paths[i].stem}", f"{len(gts)} objects",
                                 [g["bbox"] for g in gts], [GT_COLOR] * len(gts), ignored, window)]
        for (name, _), by_img, pi in zip(sets, preds_by_set, per_image):
            preds, (pred_tp, gt_found) = by_img.get(i, []), pi[i]
            missed = [g["bbox"] for g, f in zip(gts, gt_found) if not f]
            boxes = [d["bbox"] for d in preds] + missed
            colors = [TP_COLOR if t else FP_COLOR for t in pred_tp] + [FN_COLOR] * len(missed)
            r = gt_found.mean() if len(gt_found) else 0.0
            stats = f"TP {int(pred_tp.sum())}  FP {int((~pred_tp).sum())}  missed {len(missed)}  recall {r:.2f}"
            columns.append(render_column(image, name, stats, boxes, colors, ignored, window))
        tallest = max(c.shape[0] for c in columns)
        columns = [np.vstack([c, np.full((tallest - c.shape[0], PANEL_W, 3), 32, np.uint8)]) for c in columns]
        grid = np.hstack([np.hstack([c, np.full((tallest, 4, 3), 20, np.uint8)]) for c in columns])
        cv2.imwrite(str(out / "panels" / f"{paths[i].stem}.jpg"), np.vstack([legend_bar(grid.shape[1]), grid]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"[ok] {len(chosen)} panels + breakdown -> {out}")


if __name__ == "__main__":
    main()
