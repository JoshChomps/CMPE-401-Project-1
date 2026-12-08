"""Fuse multiple saved prediction sets with Weighted Boxes Fusion (WBF), score, export, and audit.

Examples:
    python scripts/ensemble_eval.py --name m640_s960_wbf --split val \\
        --preds scale_yolo26m_640:tiled640_o25_nms res_yolo26s_960:tiled960_o25_nms
    python scripts/ensemble_eval.py --name m640_s960_wbf --split test-challenge \\
        --preds scale_yolo26m_640:tiled640_o25_nms res_yolo26s_960:tiled960_o25_nms \\
        --export --audit-dir results/challenge_audit
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from visdrone_yolo.evaluation import CLASS_NAMES, box_iou, coco_evaluate, image_paths, xywh_to_xyxy
from visdrone_yolo.inference import Detections, read_image, wbf_ensemble
from visdrone_yolo.paths import RESULTS_DIR, RUNS_DIR


def _load_by_image(spec: str, split: str) -> tuple[str, dict[int, Detections]]:
    run, tag = spec.split(":", 1)
    path = RUNS_DIR / run / "preds" / f"{split}_{tag}.json"
    if not path.exists():
        raise SystemExit(f"missing {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    by_img: dict[int, list[dict]] = defaultdict(list)
    for d in raw:
        by_img[int(d["image_id"])].append(d)
    out: dict[int, Detections] = {}
    for img_id, items in by_img.items():
        boxes = xywh_to_xyxy([d["bbox"] for d in items])
        scores = np.array([d["score"] for d in items], dtype=float)
        classes = np.array([d["category_id"] for d in items], dtype=int)
        out[img_id] = Detections(boxes, scores, classes)
    return spec, out


def _pair_masks(a: Detections, b: Detections, conf: float, iou_thr: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one agreement at score >= conf: A's boxes in descending score each take the highest-IoU same-class B box
    not yet taken (IoU >= iou_thr). Returns full-length masks of the paired boxes in A and in B."""
    pa, pb = np.zeros(len(a.scores), bool), np.zeros(len(b.scores), bool)
    ia, ib = np.where(a.scores >= conf)[0], np.where(b.scores >= conf)[0]
    if not len(ia) or not len(ib):
        return pa, pb
    ious = np.where(a.classes[ia][:, None] == b.classes[ib][None, :], box_iou(a.boxes[ia], b.boxes[ib]), 0.0)
    taken = np.zeros(len(ib), bool)
    for r in np.argsort(-a.scores[ia]):
        j = int(np.argmax(np.where(taken, -1.0, ious[r])))
        if ious[r, j] >= iou_thr and not taken[j]:
            taken[j] = pa[ia[r]] = pb[ib[j]] = True
    return pa, pb


def _agreement_stats(
    a: Detections, b: Detections, conf: float, iou_thr: float = 0.5
) -> tuple[int, int, int, int]:
    """Return (a_matched, a_total, b_matched, b_total) at score >= conf, with one-to-one pairing."""
    pa, pb = _pair_masks(a, b, conf, iou_thr)
    return int(pa.sum()), int((a.scores >= conf).sum()), int(pb.sum()), int((b.scores >= conf).sum())


def _densest_window(boxes_xyxy: np.ndarray, width: int, height: int, side: int = 400) -> tuple[int, int, int]:
    s = min(side, width, height)
    if not len(boxes_xyxy):
        return 0, 0, s
    cx = (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) * 0.5
    cy = (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) * 0.5
    best, best_xy = -1, (0, 0)
    for y in range(0, max(height - s, 0) + 1, 40):
        for x in range(0, max(width - s, 0) + 1, 40):
            inside = int(((cx >= x) & (cx < x + s) & (cy >= y) & (cy < y + s)).sum())
            if inside > best:
                best, best_xy = inside, (x, y)
    return best_xy[0], best_xy[1], s


def _render_panel_col(
    image: np.ndarray, title: str, subtitle: str, det: Detections, conf: float,
    agreed_mask: np.ndarray | None, window: tuple[int, int, int], panel_w: int = 720,
) -> np.ndarray:
    h, w = image.shape[:2]
    scale = panel_w / w
    full = cv2.resize(image, (panel_w, int(h * scale)), interpolation=cv2.INTER_AREA)
    keep = det.scores >= conf
    boxes = det.boxes[keep]
    mask = agreed_mask[keep] if agreed_mask is not None else np.ones(len(boxes), dtype=bool)
    agree_col = (214, 120, 42)   # blue (BGR)
    solo_col = (52, 104, 235)    # orange (BGR)

    def draw(canvas: np.ndarray, sc: float, dx: float = 0.0, dy: float = 0.0) -> None:
        for (x0, y0, x1, y1), ok in zip(boxes, mask):
            col = agree_col if ok else solo_col
            cv2.rectangle(
                canvas,
                (int((x0 - dx) * sc), int((y0 - dy) * sc)),
                (int((x1 - dx) * sc), int((y1 - dy) * sc)),
                col,
                2 if sc > 1 else 1,
                cv2.LINE_AA,
            )

    draw(full, scale)
    wx, wy, ws = window
    cv2.rectangle(
        full, (int(wx * scale), int(wy * scale)), (int((wx + ws) * scale), int((wy + ws) * scale)),
        (255, 255, 255), 1, cv2.LINE_AA,
    )
    zscale = panel_w / ws
    zoom = cv2.resize(image[wy:wy + ws, wx:wx + ws], (panel_w, panel_w), interpolation=cv2.INTER_CUBIC)
    draw(zoom, zscale, wx, wy)
    header = np.full((56, panel_w, 3), 32, np.uint8)
    cv2.putText(header, title[:62], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(header, subtitle[:68], (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([header, full, np.full((4, panel_w, 3), 32, np.uint8), zoom])


def run_consensus_audit(
    audit_dir: Path, split: str, paths: list[Path],
    loaded: list[tuple[str, dict[int, Detections]]], fused_by_img: dict[int, Detections],
    conf: float,
) -> None:
    audit_dir.mkdir(parents=True, exist_ok=True)
    panels_dir = audit_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    (name_a, map_a), (name_b, map_b) = loaded
    n_imgs = len(paths)
    tot_a_match = tot_a = tot_b_match = tot_b = 0
    per_img_rows = []
    counts_a, counts_b, counts_f = [], [], []
    scores_f = []
    cls_counts_f: Counter[int] = Counter()

    for img_id in range(n_imgs):
        da = map_a.get(img_id, Detections.empty())
        db = map_b.get(img_id, Detections.empty())
        df = fused_by_img.get(img_id, Detections.empty())
        ma, na, mb, nb = _agreement_stats(da, db, conf)
        tot_a_match += ma
        tot_a += na
        tot_b_match += mb
        tot_b += nb
        nf = int((df.scores >= conf).sum())
        counts_a.append(na)
        counts_b.append(nb)
        counts_f.append(nf)
        if len(df.scores):
            scores_f.extend(df.scores.tolist())
            for c in df.classes[df.scores >= conf]:
                cls_counts_f[int(c)] += 1
        agree_rate = (ma + mb) / max(na + nb, 1)
        per_img_rows.append((img_id, na, nb, nf, agree_rate))

    audit_path = RESULTS_DIR / "dataset_audit.json"
    if not audit_path.exists():
        raise FileNotFoundError(f"{audit_path} is missing: run scripts/audit_dataset.py first")
    dataset_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    val_cls = dataset_audit["splits"]["val"]["class_distribution"]
    test_cls = dataset_audit["splits"]["test"]["class_distribution"]
    tot_cls_f = max(sum(cls_counts_f.values()), 1)

    q_arr = np.array(scores_f, dtype=float) if scores_f else np.zeros(1)
    summary = {
        "split": split,
        "images": n_imgs,
        "conf_threshold": conf,
        "models": [name_a, name_b],
        "consensus": {
            "model_a_boxes": tot_a,
            "model_a_matched_in_b": tot_a_match,
            "model_a_agreement_rate": round(tot_a_match / max(tot_a, 1), 4),
            "model_b_boxes": tot_b,
            "model_b_matched_in_a": tot_b_match,
            "model_b_agreement_rate": round(tot_b_match / max(tot_b, 1), 4),
            "combined_iou50_agreement": round((tot_a_match + tot_b_match) / max(tot_a + tot_b, 1), 4),
        },
        "detections_per_image": {
            "fused_mean": round(float(np.mean(counts_f)), 2),
            "fused_median": round(float(np.median(counts_f)), 1),
            "fused_p90": round(float(np.percentile(counts_f, 90)), 1),
            "fused_max": int(np.max(counts_f)),
            "fused_empty_images": int(sum(1 for x in counts_f if x == 0)),
        },
        "fused_score_quantiles": {
            p: round(float(np.percentile(q_arr, q)), 4) for p, q in (("p10", 10), ("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90))
        },
        "class_distribution_pct": {
            CLASS_NAMES[k]: {
                "pred_count": cls_counts_f[k],
                "pred_pct": round(100.0 * cls_counts_f[k] / tot_cls_f, 2),
                "val_gt_pct": val_cls[CLASS_NAMES[k]]["pct"],
                "test_dev_gt_pct": test_cls[CLASS_NAMES[k]]["pct"],
            }
            for k in range(len(CLASS_NAMES))
        },
    }
    (audit_dir / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render 3 dense high-agreement frames + 3 dense high-disagreement frames
    dense_rows = [r for r in per_img_rows if r[3] >= 20]
    hi_agree = [r[0] for r in sorted(dense_rows, key=lambda r: (-r[4], -r[3]))[:3]]
    hi_disagree = [r[0] for r in sorted(dense_rows, key=lambda r: (r[4], -r[3]))[:3]]
    chosen = [("agree", i) for i in hi_agree] + [("disagree", i) for i in hi_disagree if i not in hi_agree]

    for kind, img_id in chosen:
        image = read_image(paths[img_id])
        h, w = image.shape[:2]
        da = map_a.get(img_id, Detections.empty())
        db = map_b.get(img_id, Detections.empty())
        df = fused_by_img.get(img_id, Detections.empty())

        # Per-box agreement masks at conf
        def matched_mask(src: Detections, ref: Detections) -> np.ndarray:
            out_m = np.zeros(len(src.scores), dtype=bool)
            if not len(src.scores) or not len(ref.scores):
                return out_m
            r_keep = ref.scores >= conf
            if not r_keep.any():
                return out_m
            ious = box_iou(src.boxes, ref.boxes[r_keep])
            same = src.classes[:, None] == ref.classes[r_keep][None, :]
            out_m = (np.where(same, ious, 0.0) >= 0.5).any(axis=1)
            return out_m

        mask_a, mask_b = _pair_masks(da, db, conf)
        mask_f = matched_mask(df, da) & matched_mask(df, db)
        window = _densest_window(df.boxes[df.scores >= conf], w, h)

        cols = [
            _render_panel_col(image, f"{name_a} ({kind})", f"det>={conf}: {int((da.scores >= conf).sum())} | agree: {int((mask_a & (da.scores >= conf)).sum())}", da, conf, mask_a, window),
            _render_panel_col(image, f"{name_b}", f"det>={conf}: {int((db.scores >= conf).sum())} | agree: {int((mask_b & (db.scores >= conf)).sum())}", db, conf, mask_b, window),
            _render_panel_col(image, "WBF Ensemble (fused)", f"det>={conf}: {int((df.scores >= conf).sum())} | both-agree: {int((mask_f & (df.scores >= conf)).sum())}", df, conf, mask_f, window),
        ]
        tallest = max(c.shape[0] for c in cols)
        cols = [np.vstack([c, np.full((tallest - c.shape[0], 720, 3), 32, np.uint8)]) for c in cols]
        grid = np.hstack([np.hstack([c, np.full((tallest, 4, 3), 20, np.uint8)]) for c in cols])
        bar = np.full((34, grid.shape[1], 3), 20, np.uint8)
        cv2.rectangle(bar, (10, 10), (32, 24), (214, 120, 42), -1)
        cv2.putText(bar, "cross-model consensus (IoU>=0.5)", (40, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.rectangle(bar, (360, 10), (382, 24), (52, 104, 235), -1)
        cv2.putText(bar, "single-model only", (390, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.imwrite(str(panels_dir / f"{kind}_{paths[img_id].stem}.jpg"), np.vstack([bar, grid]), [cv2.IMWRITE_JPEG_QUALITY, 88])

    c = summary["consensus"]
    dp = summary["detections_per_image"]
    lines = [
        f"# Unlabeled Self-Verification Audit (`{split}`, {n_imgs} images)",
        "",
        f"Cross-model consensus between `{name_a}` and `{name_b}` at `conf >= {conf}` "
        "(one-to-one same-class pairs at IoU >= 0.50):",
        "",
        f"- `{name_a}` boxes: {c['model_a_boxes']:,} ({c['model_a_agreement_rate']:.1%} matched by B)",
        f"- `{name_b}` boxes: {c['model_b_boxes']:,} ({c['model_b_agreement_rate']:.1%} matched by A)",
        f"- Combined IoU >= 0.50 consensus rate: **{c['combined_iou50_agreement']:.1%}**",
        f"- Fused detections/image at `conf >= {conf}`: mean **{dp['fused_mean']}**, median **{dp['fused_median']}**, "
        f"p90 **{dp['fused_p90']}**, max **{dp['fused_max']}**, images with none **{dp['fused_empty_images']}**",
        "",
        "## Class Distribution Check (Preds vs. Reference Ground Truth)",
        "",
        "| Class | Pred Count | Pred % | val GT % | test-dev GT % |",
        "|---|---:|---:|---:|---:|",
    ]
    for cls_name, row in summary["class_distribution_pct"].items():
        lines.append(
            f"| {cls_name} | {row['pred_count']:,} | {row['pred_pct']:.2f}% | {row['val_gt_pct']:.2f}% | {row['test_dev_gt_pct']:.2f}% |"
        )
    (audit_dir / "audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ok] consensus audit -> {audit_dir / 'audit.md'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="val", choices=("val", "test", "test-challenge"))
    p.add_argument("--preds", nargs="+", required=True, help="Two or more RUN:TAG prediction sets")
    p.add_argument("--weights", nargs="+", type=float, help="Optional per-model WBF weights (default equal)")
    p.add_argument("--iou-thr", type=float, default=0.55)
    p.add_argument("--max-det", type=int, default=1000)
    p.add_argument("--export", action="store_true", help="Write VisDrone submission .txt files + zip")
    p.add_argument("--audit-dir", type=Path, help="Optional output directory for unlabeled consensus audit")
    p.add_argument("--audit-conf", type=float, default=0.25)
    args = p.parse_args()

    if args.audit_dir and len(args.preds) != 2:
        p.error("--audit-dir compares exactly two prediction sets")
    loaded = [_load_by_image(spec, args.split) for spec in args.preds]
    paths = image_paths(args.split)
    fused_by_img: dict[int, Detections] = {}
    predictions: list[dict] = []

    for img_id in range(len(paths)):
        dets_list = [m.get(img_id, Detections.empty()) for _, m in loaded]
        fused = wbf_ensemble(dets_list, weights=args.weights, iou_thr=args.iou_thr).top(args.max_det)
        fused_by_img[img_id] = fused
        predictions.extend(fused.to_coco(img_id))

    ens_dir = RUNS_DIR / "_ensemble" / args.name
    ens_dir.mkdir(parents=True, exist_ok=True)
    (ens_dir / f"{args.split}.json").write_text(json.dumps(predictions), encoding="utf-8")

    if args.export:
        out = ens_dir / "submission" / args.split
        out.mkdir(parents=True, exist_ok=True)
        rows: dict[int, list[str]] = {i: [] for i in range(len(paths))}
        for d in predictions:
            x, y, w, h = d["bbox"]
            if round(w, 1) <= 0.0 or round(h, 1) <= 0.0:
                continue
            rows[d["image_id"]].append(f"{x:.1f},{y:.1f},{w:.1f},{h:.1f},{d['score']:.4f},{d['category_id'] + 1},-1,-1")
        for i, path in enumerate(paths):
            (out / f"{path.stem}.txt").write_text("\n".join(rows[i]) + ("\n" if rows[i] else ""), encoding="utf-8")
        print(f"[ok] submission zip: {shutil.make_archive(str(out), 'zip', out)}")

    if args.audit_dir:
        run_consensus_audit(args.audit_dir, args.split, paths, loaded, fused_by_img, args.audit_conf)

    if args.split == "test-challenge":
        return

    report = {
        "name": args.name, "split": args.split, "preds": args.preds,
        "weights": args.weights or [1.0] * len(args.preds), "iou_thr": args.iou_thr, "max_det": args.max_det,
        "coco": coco_evaluate(predictions, args.split, official=False, max_det=args.max_det),
        "official": coco_evaluate(predictions, args.split, official=True, max_det=args.max_det),
    }
    out_dir = RESULTS_DIR / "ensemble"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.name}_{args.split}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    c, o = report["coco"], report["official"]
    print(f"[ok] {args.name} ({args.split}): AP={c['AP']} AP50={c['AP50']} AP_small={c['AP_small']} | official AP={o['AP']}")


if __name__ == "__main__":
    main()
