"""Paired image-level bootstrap confidence intervals for AP, and for AP differences between prediction sets.

    python scripts/bootstrap_ci.py --name nms_vs_nmsfree --split val \\
        --preds baseline_yolo26n_640:full baseline_yolo26n_640:full_nmsfree

The first set is the reference: every other set is compared with it. All sets are scored on the same resampled
images in each replicate (paired bootstrap), so differences are tested with image-to-image variation removed.

How: detections are matched to ground truth once, COCO-style (greedy by score at IoU 0.50:0.05:0.95, preferring
non-ignored GT; AP_small ignores GT and unmatched detections outside the <32^2 px range). A bootstrap replicate is a
vector of per-image counts drawn with replacement. It weights each detection's TP/FP and each image's GT, so AP is
recomputed from weighted cumulative sums without re-matching. The official ignored-region protocol is applied first.

Writes results/bootstrap/<name>.json and .md: AP, AP50 and AP_small with 95% percentile CIs per set, and the
differences from the reference with CIs and a two-sided p-value. The p-value counts replicates on the far side of
zero with the +1 correction of Phipson & Smyth (2010), 2 * (min(#d <= 0, #d >= 0) + 1) / (B + 1), so it is never
reported as zero: with B = 1000 replicates the smallest possible value is 0.002.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from visdrone_yolo.evaluation import box_iou, drop_ignored, load_ground_truth, xywh_to_xyxy
from visdrone_yolo.paths import RESULTS_DIR, RUNS_DIR

IOU_THRS = np.linspace(0.5, 0.95, 10)
REC_THRS = np.linspace(0, 1, 101)
SMALL = 32**2


def match_set(preds: list[dict], gts: list[dict], image_ids: list[int], max_det: int) -> dict:
    """Per (area, class): detection scores, image index, per-IoU TP flags, valid mask; GT counts per image."""
    index = {img: k for k, img in enumerate(image_ids)}
    by_key: dict[tuple, list] = {}
    for p in preds:
        if p["image_id"] in index:
            by_key.setdefault((p["image_id"], p["category_id"]), [[], []])[0].append(p)
    for g in gts:
        if g["image_id"] in index:
            by_key.setdefault((g["image_id"], g["category_id"]), [[], []])[1].append(g)

    out = {area: {c: {"score": [], "img": [], "tp": [], "valid": []} for c in range(10)} for area in ("all", "small")}
    n_gt = {area: np.zeros((10, len(image_ids))) for area in ("all", "small")}
    for (img, cls), (dets, gt) in by_key.items():
        dets = sorted(dets, key=lambda d: -d["score"])[:max_det]
        gt_area = np.array([g["bbox"][2] * g["bbox"][3] for g in gt])
        ious = box_iou(xywh_to_xyxy([d["bbox"] for d in dets]), xywh_to_xyxy([g["bbox"] for g in gt])) \
            if dets and gt else np.zeros((len(dets), len(gt)))
        det_area = np.array([d["bbox"][2] * d["bbox"][3] for d in dets])
        for area in ("all", "small"):
            gt_ignore = np.zeros(len(gt), bool) if area == "all" else gt_area >= SMALL
            n_gt[area][cls, index[img]] += int((~gt_ignore).sum())
            taken = np.zeros((len(IOU_THRS), len(gt)), bool)
            tp = np.zeros((len(dets), len(IOU_THRS)), bool)
            matched_ignored = np.zeros((len(dets), len(IOU_THRS)), bool)
            for d in range(len(dets)):
                if not len(gt):
                    break
                ok = (ious[d][None, :] >= IOU_THRS[:, None]) & ~taken  # (T, G) candidates
                for prefer in (~gt_ignore, gt_ignore):  # COCO: non-ignored GT first, ignored only as fallback
                    cand = ok & prefer[None, :] & ~(tp[d] | matched_ignored[d])[:, None]
                    has = cand.any(axis=1)
                    if has.any():
                        best = np.argmax(np.where(cand, ious[d][None, :], -1.0), axis=1)
                        t_idx = np.where(has)[0]
                        taken[t_idx, best[t_idx]] = True
                        if prefer is gt_ignore:
                            matched_ignored[d, t_idx] = True
                        else:
                            tp[d, t_idx] = True
            # Ignored detections: matched to an ignored GT, or unmatched and outside the area range.
            outside = det_area >= SMALL if area == "small" else np.zeros(len(dets), bool)
            valid = ~(matched_ignored | ((~tp & ~matched_ignored) & outside[:, None]))
            rec = out[area][cls]
            rec["score"] += [d["score"] for d in dets]
            rec["img"] += [index[img]] * len(dets)
            rec["tp"].append(tp)
            rec["valid"].append(valid)
    for area in out:
        for cls, rec in out[area].items():
            order = np.argsort(-np.array(rec["score"]), kind="mergesort")
            rec["img"] = np.array(rec["img"], int)[order]
            rec["tp"] = (np.concatenate(rec["tp"]) if rec["tp"] else np.zeros((0, len(IOU_THRS)), bool))[order]
            rec["valid"] = (np.concatenate(rec["valid"]) if rec["valid"] else np.zeros((0, len(IOU_THRS)), bool))[order]
            # Precomputed once so each bootstrap replicate is just a weighted cumulative sum.
            rec["tp_w"] = (rec["tp"] & rec["valid"]).astype(np.float32)
            rec["fp_w"] = (~rec["tp"] & rec["valid"]).astype(np.float32)
    return {"dets": out, "n_gt": n_gt}


def weighted_ap(matched: dict, area: str, weights: np.ndarray) -> np.ndarray:
    """AP per IoU threshold (T,), averaged over classes with GT, for per-image weights."""
    per_class = []
    for cls in range(10):
        rec = matched["dets"][area][cls]
        n_pos = float(matched["n_gt"][area][cls] @ weights)
        if n_pos == 0:
            continue
        w = weights[rec["img"]].astype(np.float32)[:, None]
        tp = np.cumsum(w * rec["tp_w"], axis=0)
        fp = np.cumsum(w * rec["fp_w"], axis=0)
        ap = np.zeros(len(IOU_THRS))
        if len(tp):
            recall = tp / n_pos
            precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1e-12), 0.0)
            envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
            for t in range(len(IOU_THRS)):
                idx = np.searchsorted(recall[:, t], REC_THRS, side="left")
                q = np.where(idx < len(recall), envelope[np.minimum(idx, len(recall) - 1), t], 0.0)
                ap[t] = q.mean()
        per_class.append(ap)
    return np.mean(per_class, axis=0) if per_class else np.full(len(IOU_THRS), np.nan)


def metrics(matched: dict, weights: np.ndarray) -> dict[str, float]:
    ap_all = weighted_ap(matched, "all", weights)
    return {"AP": float(ap_all.mean()), "AP50": float(ap_all[0]), "AP_small": float(weighted_ap(matched, "small", weights).mean())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preds", nargs="+", required=True, help="RUN:TAG sets; the first is the reference")
    p.add_argument("--split", default="val", choices=("val", "test"))
    p.add_argument("--name", required=True)
    p.add_argument("--replicates", type=int, default=1000)
    p.add_argument("--max-det", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, help="Only the first N images (for sets from predict_eval --limit)")
    p.add_argument("--cluster-seq", action="store_true",
                   help="Resample video sequences (cluster bootstrap) instead of individual images")
    args = p.parse_args()

    gt = load_ground_truth(args.split)
    gts = drop_ignored(gt["annotations"], gt)
    sets = []
    for spec in args.preds:
        run, tag = spec.split(":", 1)
        path = RUNS_DIR / run / "preds" / f"{args.split}_{tag}.json"
        if run == "_ensemble":
            path = RUNS_DIR / "_ensemble" / tag / f"{args.split}.json"
        preds = json.loads(path.read_text(encoding="utf-8"))
        sets.append((spec, drop_ignored(preds, gt)))
    n_images = args.limit or len(gt["images"])
    for spec, s in sets:
        covered = max((d["image_id"] for d in s), default=-1) + 1
        if covered < n_images:
            print(f"[warn] {spec} has no detections past image {covered}; pass --limit {covered} if it is a partial set")
    image_ids = list(range(n_images))
    print(f"[..] matching {len(sets)} sets on {n_images} images")
    matched = [match_set(s, gts, image_ids, args.max_det) for _, s in sets]

    # Build sequence clusters if requested (VisDrone filenames encode sequence id before first underscore).
    cluster_matrix = None
    n_clusters = n_images
    if args.cluster_seq:
        im_by_id = {im["id"]: im for im in gt["images"] if im["id"] < n_images}
        seqs = [Path(im_by_id[i]["file_name"]).stem.split("_")[0] for i in image_ids]
        uniq_seqs = sorted(set(seqs))
        seq_idx = {s: k for k, s in enumerate(uniq_seqs)}
        n_clusters = len(uniq_seqs)
        cluster_matrix = np.zeros((n_clusters, n_images), dtype=float)
        for i, s in enumerate(seqs):
            cluster_matrix[seq_idx[s], i] = 1.0

    point = [metrics(m, np.ones(n_images)) for m in matched]
    rng = np.random.default_rng(args.seed)
    reps = np.zeros((args.replicates, len(sets), 3))
    for b in range(args.replicates):
        if cluster_matrix is not None:
            cw = np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters).astype(float)
            weights = cw @ cluster_matrix
        else:
            weights = np.bincount(rng.integers(0, n_images, n_images), minlength=n_images).astype(float)
        for s, m in enumerate(matched):
            reps[b, s] = list(metrics(m, weights).values())
        if (b + 1) % 100 == 0:
            print(f"[..] {b + 1}/{args.replicates} replicates")

    keys = ["AP", "AP50", "AP_small"]
    ci = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]  # noqa: E731
    report = {"split": args.split, "images": n_images, "clusters": n_clusters, "cluster_seq": args.cluster_seq,
              "replicates": args.replicates, "protocol": "official ignored regions",
              "sets": {}, "differences_vs_reference": {}}
    for s, (spec, _) in enumerate(sets):
        report["sets"][spec] = {k: {"value": round(point[s][k], 4), "ci95": ci(reps[:, s, j])} for j, k in enumerate(keys)}
        if s:
            diffs = {j: reps[:, s, j] - reps[:, 0, j] for j in range(len(keys))}
            report["differences_vs_reference"][spec] = {
                k: {
                    "delta": round(point[s][k] - point[0][k], 4),
                    "ci95": ci(diffs[j]),
                    "p_delta_le_0": round(float(np.mean(diffs[j] <= 0)), 4),
                    "p_two_sided": round(p_two_sided(diffs[j]), 4),
                }
                for j, k in enumerate(keys)}

    out = RESULTS_DIR / "bootstrap"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    text = markdown(report)
    (out / f"{args.name}.md").write_text(text, encoding="utf-8")
    print(text)


def p_two_sided(diffs: np.ndarray) -> float:
    """Two-sided bootstrap p-value for a zero difference, with the Phipson & Smyth (2010) +1 correction."""
    tail = min(int(np.sum(diffs <= 0)), int(np.sum(diffs >= 0)))
    return min(1.0, 2.0 * (tail + 1) / (len(diffs) + 1))


def markdown(report: dict) -> str:
    keys = ["AP", "AP50", "AP_small"]
    unit = (f"{report['clusters']} video sequences (cluster bootstrap)" if report.get("cluster_seq")
            else f"{report['images']} {report['split']} images")
    lines = [f"Paired {'sequence-cluster' if report.get('cluster_seq') else 'image-level'} bootstrap: "
             f"{report['replicates']} replicates over {unit}, official ignored-region protocol, 95% percentile intervals.",
             "", "| Set | AP | AP50 | AP_small |", "|---|---|---|---|"]
    for spec, r in report["sets"].items():
        lines.append(f"| {spec} | " + " | ".join(f"{r[k]['value']:.4f} [{r[k]['ci95'][0]:.4f}, {r[k]['ci95'][1]:.4f}]"
                                                for k in keys) + " |")
    lines += ["", f"**Differences vs {next(iter(report['sets']))}** (two-sided bootstrap p-value in brackets)", "",
              "| Set | dAP | dAP50 | dAP_small |", "|---|---|---|---|"]
    for spec, r in report["differences_vs_reference"].items():
        lines.append(f"| {spec} | " + " | ".join(
            f"{r[k]['delta']:+.4f} [{r[k]['ci95'][0]:+.4f}, {r[k]['ci95'][1]:+.4f}] (p={r[k]['p_two_sided']:.3f})"
            for k in keys) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
