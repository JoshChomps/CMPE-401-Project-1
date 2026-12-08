"""Inference modes for evaluation and the challenge submission: full image, tiled (slicing-aided), TTA.

Tiled inference (the SAHI idea, implemented here so tiles run as GPU batches and fusion is ours to choose):
  * cut the full-resolution image into slice x slice tiles with fractional overlap and predict each tile at
    imgsz = slice, i.e. at native pixel scale instead of downscaling a 1400-2000 px frame to 640;
  * optionally add one full-image pass so large objects that span tiles are still found whole;
  * drop tile boxes that touch an interior tile border: for objects smaller than `overlap * slice_size`
    (e.g., 160 px for 640 px tiles at 25% overlap), the overlap guarantees the object appears whole in a
    neighbouring tile, while larger objects rely on the full-frame pass;
  * merge everything per class with NMS or Weighted Boxes Fusion (WBF).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from visdrone_yolo.evaluation import box_iou


@dataclass
class Detections:
    boxes: np.ndarray  # (N, 4) xyxy, original-image pixels
    scores: np.ndarray  # (N,)
    classes: np.ndarray  # (N,) int

    @staticmethod
    def empty() -> "Detections":
        return Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))

    @staticmethod
    def cat(parts: list["Detections"]) -> "Detections":
        parts = [p for p in parts if len(p.scores)] or [Detections.empty()]
        return Detections(np.concatenate([p.boxes for p in parts]), np.concatenate([p.scores for p in parts]),
                          np.concatenate([p.classes for p in parts]))

    def top(self, k: int) -> "Detections":
        keep = np.argsort(-self.scores)[:k]
        return Detections(self.boxes[keep], self.scores[keep], self.classes[keep])

    def to_coco(self, image_id: int) -> list[dict]:
        return [
            {"image_id": image_id, "category_id": int(c),
             "bbox": [round(float(x0), 2), round(float(y0), 2), round(float(x1 - x0), 2), round(float(y1 - y0), 2)],
             "score": round(float(s), 5)}
            for (x0, y0, x1, y1), s, c in zip(self.boxes, self.scores, self.classes)
        ]


def read_image(path) -> np.ndarray:
    """cv2.imread that raises instead of returning None for a missing or unreadable file."""
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return image


def _from_result(result, dx: float = 0.0, dy: float = 0.0) -> Detections:
    b = result.boxes
    boxes = b.xyxy.cpu().numpy().astype(float)
    boxes[:, [0, 2]] += dx
    boxes[:, [1, 3]] += dy
    return Detections(boxes, b.conf.cpu().numpy().astype(float), b.cls.cpu().numpy().astype(int))


def set_multi_label_nms(enabled: bool) -> None:
    """Make Ultralytics' predictor run NMS the way its validator does (multi_label=True).

    The validator keeps a box once per class whose score passes `conf`; the predictor keeps one class per box. For
    AP evaluation this matters a lot: on the YOLO26n baseline, single-label predictions score COCO AP 0.158 with
    243k boxes, multi-label 0.176 with 489k boxes, matching Ultralytics' own mAP50-95 (0.1759). The NMS-free head
    (top-k over box x class scores) is multi-label by construction, so comparing it against single-label NMS
    confounds the head with the NMS protocol. Single-label stays right for deployment at a fixed threshold.
    """
    import functools
    import inspect

    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.utils import nms

    # The patch only reaches callers that look the function up on the module at call time.
    if enabled and "nms.non_max_suppression(" not in inspect.getsource(DetectionPredictor.postprocess):
        raise RuntimeError("Ultralytics' DetectionPredictor no longer calls nms.non_max_suppression; "
                           "multi-label NMS cannot be patched in. Check the installed ultralytics version.")
    original = getattr(nms, "_original_non_max_suppression", nms.non_max_suppression)
    nms._original_non_max_suppression = original
    nms.non_max_suppression = functools.partial(original, multi_label=True) if enabled else original


def predict_kwargs(
    imgsz: int, conf: float, max_det: int, nms_free: bool, augment: bool, half: bool, iou: float | None = None
) -> dict:
    """Build Ultralytics model.predict kwargs.

    Note: Ultralytics BasePredictor defaults to PREDICT_IOU = 0.5 when `iou` is omitted, whereas BaseValidator
    uses `iou = 0.7`. Pass `iou` explicitly when matching validator NMS behaviour or sweeping NMS thresholds.
    """
    # nms=None runs YOLO26 through its one-to-many head + NMS (Ultralytics default); nms=False selects the
    # NMS-free one-to-one head. Other families have no one-to-one head and ignore it.
    kw = dict(imgsz=imgsz, conf=conf, max_det=max_det, augment=augment, half=half, verbose=False,
              nms=False if nms_free else None)
    if iou is not None:
        kw["iou"] = iou
    return kw


def tile_origins(length: int, slice_size: int, overlap: float) -> list[int]:
    if length <= slice_size:
        return [0]
    step = max(1, int(slice_size * (1 - overlap)))
    starts = list(range(0, length - slice_size, step))
    return starts + [length - slice_size]


def predict_tiled(model, image: np.ndarray, slice_size: int, overlap: float, kwargs: dict,
                  full_pass: bool = True, full_imgsz: int | None = None, border: float = 2.0) -> Detections:
    """Predict one BGR image as overlapping tiles (one batched call) plus an optional full-image pass."""
    h, w = image.shape[:2]
    origins = [(x, y) for y in tile_origins(h, slice_size, overlap) for x in tile_origins(w, slice_size, overlap)]
    tiles = [image[y:y + slice_size, x:x + slice_size] for x, y in origins]
    parts = []
    for (x, y), result in zip(origins, model.predict(tiles, **{**kwargs, "imgsz": slice_size})):
        det = _from_result(result, x, y)
        tw, th = min(slice_size, w - x), min(slice_size, h - y)
        # Interior borders only: a box touching the true image edge is a real (truncated) object.
        clipped = np.zeros(len(det.scores), bool)
        if x > 0:
            clipped |= det.boxes[:, 0] <= x + border
        if y > 0:
            clipped |= det.boxes[:, 1] <= y + border
        if x + tw < w:
            clipped |= det.boxes[:, 2] >= x + tw - border
        if y + th < h:
            clipped |= det.boxes[:, 3] >= y + th - border
        parts.append(Detections(det.boxes[~clipped], det.scores[~clipped], det.classes[~clipped]))
    if full_pass:
        parts.append(_from_result(model.predict(image, **{**kwargs, "imgsz": full_imgsz or kwargs["imgsz"]})[0]))
    return Detections.cat(parts)


def nms_merge(det: Detections, iou_thr: float) -> Detections:
    import torch
    from torchvision.ops import batched_nms

    if not len(det.scores):
        return det
    keep = batched_nms(torch.as_tensor(det.boxes, dtype=torch.float32), torch.as_tensor(det.scores, dtype=torch.float32),
                       torch.as_tensor(det.classes), iou_thr).numpy()
    return Detections(det.boxes[keep], det.scores[keep], det.classes[keep])


def wbf_merge(
    det: Detections, iou_thr: float, score_mode: str = "max", n_models: int | None = None
) -> Detections:
    """Weighted Boxes Fusion per class over detections from one or multiple views.

    Coordinates are averaged weighted by confidence score.
    - For single-model tiled merging (`n_models is None`), `score_mode="max"` keeps the highest member score
      (and `"noisy_or"` computes `1 - prod(1 - s)`) so adding a weak full-frame detection does not dilute a
      confident native-resolution tile detection.
    - When `n_models` is specified, cluster scores follow Solovyev et al. (2019): `sum(scores) / n_models`
      with at most one contribution counted per slot via `n_models`.
    """
    out = []
    for c in np.unique(det.classes):
        idx = np.where(det.classes == c)[0]
        idx = idx[np.argsort(-det.scores[idx])]
        fused = np.zeros((len(idx), 4))
        means = np.zeros((len(idx), 4))  # fused / weight, updated only for the cluster that changes
        weight = np.zeros(len(idx))  # sum of member scores
        max_score = np.zeros(len(idx))
        miss_prob = np.ones(len(idx))
        n = 0
        for i in idx:
            box, score = det.boxes[i], det.scores[i]
            if n:
                ious = box_iou(box[None], means[:n])[0]
                j = int(np.argmax(ious))
                if ious[j] > iou_thr:
                    fused[j] += box * score
                    weight[j] += score
                    means[j] = fused[j] / weight[j]
                    max_score[j] = max(max_score[j], score)
                    miss_prob[j] *= (1.0 - min(max(score, 0.0), 1.0))
                    continue
            fused[n], weight[n], max_score[n] = box * score, score, score
            means[n] = fused[n] / weight[n]
            miss_prob[n] = 1.0 - min(max(score, 0.0), 1.0)
            n += 1
        if n_models is not None:
            scores = weight[:n] / float(n_models)
        elif score_mode == "noisy_or":
            scores = 1.0 - miss_prob[:n]
        elif score_mode == "max":
            scores = max_score[:n]
        else:
            raise ValueError(f"Unknown score_mode: {score_mode}")
        out.append(Detections(means[:n], scores, np.full(n, c, int)))
    return Detections.cat(out)


def wbf_ensemble(
    dets_list: list[Detections], weights: list[float] | None = None, iou_thr: float = 0.55
) -> Detections:
    """Weighted Boxes Fusion across multiple models (Solovyev et al., 2019).

    Each model's boxes are weighted by `weights[m]`; within a cluster, coordinates are averaged by
    `w_m * score`, and the fused confidence is `sum(w_m * max_score_from_m) / sum(weights)` (taking each
    model's highest-scoring box in that cluster so duplicate detections from one model do not inflate score).
    """
    n_models = len(dets_list)
    if n_models == 0:
        return Detections.empty()
    if weights is None:
        weights = [1.0] * n_models
    if len(weights) != n_models:
        raise ValueError("weights length must match dets_list length")
    total_w = float(sum(weights))

    # Flatten (box, score, weighted_score, class, model_idx) across models
    all_boxes, all_scores, all_classes, all_m = [], [], [], []
    for m, d in enumerate(dets_list):
        if len(d.scores):
            all_boxes.append(d.boxes)
            all_scores.append(d.scores)
            all_classes.append(d.classes)
            all_m.append(np.full(len(d.scores), m, dtype=int))
    if not all_boxes:
        return Detections.empty()

    boxes = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    classes = np.concatenate(all_classes)
    models = np.concatenate(all_m)
    w_arr = np.array(weights, dtype=float)

    out = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        # Sort by model-weighted confidence descending
        idx = idx[np.argsort(-(scores[idx] * w_arr[models[idx]]))]
        fused = np.zeros((len(idx), 4))
        means = np.zeros((len(idx), 4))  # fused / coord_w, updated only for the cluster that changes
        coord_w = np.zeros(len(idx))
        best_per_model = np.zeros((len(idx), n_models))
        n = 0
        for i in idx:
            box, s, m = boxes[i], float(scores[i]), int(models[i])
            ws = s * float(weights[m])
            if n:
                ious = box_iou(box[None], means[:n])[0]
                j = int(np.argmax(ious))
                if ious[j] > iou_thr:
                    fused[j] += box * ws
                    coord_w[j] += ws
                    means[j] = fused[j] / coord_w[j]
                    if s > best_per_model[j, m]:
                        best_per_model[j, m] = s
                    continue
            fused[n], coord_w[n] = box * ws, ws
            means[n] = fused[n] / coord_w[n]
            best_per_model[n, m] = s
            n += 1
        fused_scores = (best_per_model[:n] @ w_arr) / total_w
        out.append(Detections(means[:n], fused_scores, np.full(n, c, int)))
    return Detections.cat(out)
