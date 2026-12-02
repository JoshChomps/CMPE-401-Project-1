"""COCO-style evaluation of VisDrone detections, built from the raw annotations.

Why not just Ultralytics' val():
  * size-stratified AP (AP_small / AP_medium / AP_large, COCO area thresholds in original pixels),
    which is how we show that a change helped the <32x32 px objects it targets;
  * the official VisDrone protocol: detections (and GT) lying mostly inside an annotated "ignored region"
    (raw category 0) are dropped instead of being scored as false positives;
  * it scores *any* prediction set (tiled inference, box fusion, TTA, NMS-free head), not only model.val().

Ground truth mirrors scripts/download_resources.py: keep score==1 rows of categories 1..10 (class = cat-1),
drop ignored regions (cat 0), "others" (cat 11) and degenerate boxes. Occlusion/truncation are kept per box.
Predictions everywhere are dicts {image_id, category_id (0..9), bbox [x, y, w, h] in pixels, score}.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from visdrone_yolo.paths import DATA_DIR

CLASS_NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
OCCLUSION_NAMES = ["none", "partial", "heavy"]
AREA_NAMES = ["all", "small", "medium", "large"]  # COCO: <32^2, 32^2..96^2, >96^2 px
IGNORE_OVERLAP = 0.5  # official toolkit: drop a box if more than half of it lies inside ignored regions


def image_paths(split: str) -> list[Path]:
    return sorted((DATA_DIR / "images" / split).glob("*.jpg"))


@lru_cache(maxsize=4)
def load_ground_truth(split: str) -> dict:
    """{'images': [{id, file_name, width, height}], 'annotations': [...], 'ignore': {image_id: [[x,y,w,h]]}}.

    Cached as data/VisDrone/gt_<split>.json (image ids = index in sorted file order).
    """
    cache = DATA_DIR / f"gt_{split}.json"
    if cache.exists():
        gt = json.loads(cache.read_text(encoding="utf-8"))
        gt["ignore"] = {int(k): v for k, v in gt["ignore"].items()}
        return gt

    images, annotations, ignore = [], [], {}
    for image_id, path in enumerate(image_paths(split)):
        with Image.open(path) as im:
            width, height = im.size
        images.append({"id": image_id, "file_name": path.name, "width": width, "height": height})
        raw = DATA_DIR / "raw_annotations" / split / f"{path.stem}.txt"
        for line in raw.read_text(encoding="utf-8").splitlines():
            parts = [p for p in line.strip().split(",") if p != ""]
            if len(parts) < 8:
                continue
            x, y, w, h = map(float, parts[:4])
            score, category, truncation, occlusion = (int(float(p)) for p in parts[4:8])
            # Clip to the image so area/size buckets are measured on the visible box.
            x0, y0, x1, y1 = max(x, 0.0), max(y, 0.0), min(x + w, width), min(y + h, height)
            if x1 <= x0 or y1 <= y0:
                continue
            box = [x0, y0, x1 - x0, y1 - y0]
            if category == 0:
                ignore.setdefault(image_id, []).append(box)
            elif score == 1 and 1 <= category <= 10:
                annotations.append({
                    "id": len(annotations) + 1, "image_id": image_id, "category_id": category - 1,
                    "bbox": box, "area": box[2] * box[3], "iscrowd": 0,
                    "occlusion": occlusion, "truncation": truncation,
                })
    gt = {"images": images, "annotations": annotations, "ignore": ignore}
    cache.write_text(json.dumps(gt), encoding="utf-8")
    return gt


def _inside_ignored_fraction(boxes_xywh: np.ndarray, regions: list, width: int, height: int) -> np.ndarray:
    """Fraction of each box's area covered by the union of ignored regions (integral-image lookup)."""
    if not regions or len(boxes_xywh) == 0:
        return np.zeros(len(boxes_xywh))
    mask = np.zeros((height + 1, width + 1), dtype=np.int32)
    for x, y, w, h in regions:
        mask[int(y) + 1:int(np.ceil(y + h)) + 1, int(x) + 1:int(np.ceil(x + w)) + 1] = 1
    integral = mask.cumsum(0).cumsum(1)
    x0 = np.clip(boxes_xywh[:, 0], 0, width).astype(int)
    y0 = np.clip(boxes_xywh[:, 1], 0, height).astype(int)
    x1 = np.clip(np.ceil(boxes_xywh[:, 0] + boxes_xywh[:, 2]), 0, width).astype(int)
    y1 = np.clip(np.ceil(boxes_xywh[:, 1] + boxes_xywh[:, 3]), 0, height).astype(int)
    covered = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    area = np.maximum((x1 - x0) * (y1 - y0), 1)
    return covered / area


def drop_ignored(items: list[dict], gt: dict) -> list[dict]:
    """Remove boxes (GT or predictions) lying mostly inside their image's ignored regions."""
    by_image: dict[int, list[dict]] = {}
    for item in items:
        by_image.setdefault(item["image_id"], []).append(item)
    sizes = {im["id"]: (im["width"], im["height"]) for im in gt["images"]}
    kept = []
    for image_id, group in by_image.items():
        regions = gt["ignore"].get(image_id)
        if not regions:
            kept.extend(group)
            continue
        frac = _inside_ignored_fraction(np.array([g["bbox"] for g in group]), regions, *sizes[image_id])
        kept.extend(g for g, f in zip(group, frac) if f <= IGNORE_OVERLAP)
    return kept


def coco_evaluate(predictions: list[dict], split: str, official: bool = False, max_det: int = 1000) -> dict:
    """AP / AP50 / AP75, AP by object size, AR, and per-class AP for one prediction set."""
    from faster_coco_eval import COCO, COCOeval_faster

    gt = load_ground_truth(split)
    annotations, predictions = gt["annotations"], list(predictions)
    if official:
        annotations, predictions = drop_ignored(annotations, gt), drop_ignored(predictions, gt)

    # COCO tooling expects 1-based category ids; shift on the way in, report with names on the way out.
    coco_gt = COCO()
    coco_gt.dataset = {
        "images": gt["images"],
        "annotations": [{**a, "category_id": a["category_id"] + 1} for a in annotations],
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASS_NAMES)],
    }
    coco_gt.createIndex()
    dets = [{**p, "category_id": p["category_id"] + 1} for p in predictions]
    if not dets:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "n_predictions": 0}
    coco_dt = coco_gt.loadRes(dets)

    ev = COCOeval_faster(coco_gt, coco_dt, "bbox", print_function=lambda *a, **k: None)
    ev.params.maxDets = [1, 10, 100, max_det]
    ev.evaluate()
    ev.accumulate()

    precision = ev.eval["precision"]  # [IoU thr, recall pts, class, area, maxDets]
    recall = ev.eval["recall"]  # [IoU thr, class, area, maxDets]
    iou_thrs = ev.params.iouThrs

    def ap(p: np.ndarray) -> float:
        p = p[p > -1]
        return round(float(p.mean()), 4) if p.size else float("nan")

    i50, i75 = int(np.argmin(abs(iou_thrs - 0.5))), int(np.argmin(abs(iou_thrs - 0.75)))
    report = {
        "protocol": "visdrone_official_ignore_regions" if official else "coco_all_boxes",
        "max_det": max_det,
        "n_predictions": len(predictions),
        "n_gt": len(annotations),
        "AP": ap(precision[:, :, :, 0, -1]),
        "AP50": ap(precision[i50, :, :, 0, -1]),
        "AP75": ap(precision[i75, :, :, 0, -1]),
        **{f"AP_{AREA_NAMES[a]}": ap(precision[:, :, :, a, -1]) for a in (1, 2, 3)},
        **{f"AR_{m}": ap(recall[:, :, 0, i]) for i, m in enumerate(ev.params.maxDets)},
        "per_class": {
            name: {"AP": ap(precision[:, :, k, 0, -1]), "AP50": ap(precision[i50, :, k, 0, -1]),
                   "AP_small": ap(precision[:, :, k, 1, -1])}
            for k, name in enumerate(CLASS_NAMES)
        },
    }
    return report


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of xyxy boxes, shape (len(a), len(b))."""
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.concatenate([boxes[:, :2], boxes[:, :2] + boxes[:, 2:]], axis=1)


def match_image(gts: list[dict], preds: list[dict], iou_thr: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Greedy same-class matching by descending score. Returns (pred_is_tp, gt_is_found) boolean arrays."""
    pred_tp, gt_found = np.zeros(len(preds), bool), np.zeros(len(gts), bool)
    if not gts or not preds:
        return pred_tp, gt_found
    ious = box_iou(xywh_to_xyxy([p["bbox"] for p in preds]), xywh_to_xyxy([g["bbox"] for g in gts]))
    same_class = np.array([p["category_id"] for p in preds])[:, None] == np.array([g["category_id"] for g in gts])[None]
    ious = np.where(same_class, ious, 0.0)
    for i in np.argsort([-p["score"] for p in preds]):
        j = int(np.argmax(np.where(gt_found, 0.0, ious[i])))
        if ious[i, j] >= iou_thr and not gt_found[j]:
            pred_tp[i], gt_found[j] = True, True
    return pred_tp, gt_found
