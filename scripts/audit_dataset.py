"""Audit VisDrone2019-DET dataset integrity, class balance, scale, density, and occlusion."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from visdrone_yolo.paths import DATA_DIR, RESULTS_DIR, ensure_workspace_dirs

CLASS_NAMES: dict[int, str] = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
}

TRUNCATION_NAMES: dict[int, str] = {0: "no_truncation", 1: "partial_truncation"}
OCCLUSION_NAMES: dict[int, str] = {0: "no_occlusion", 1: "partial_occlusion", 2: "heavy_occlusion"}


def audit_labeled_split(split: str) -> dict[str, object]:
    """Verify 1-to-1 files, valid YOLO labels, and compute scale/density/raw stats."""
    images_dir = DATA_DIR / "images" / split
    labels_dir = DATA_DIR / "labels" / split
    raw_ann_dir = DATA_DIR / "raw_annotations" / split

    image_paths = sorted(images_dir.glob("*.jpg"))
    label_paths = sorted(labels_dir.glob("*.txt"))
    img_stems = {p.stem for p in image_paths}
    lbl_stems = {p.stem for p in label_paths}

    missing_labels = sorted(img_stems - lbl_stems)
    orphan_labels = sorted(lbl_stems - img_stems)

    class_counts: Counter[int] = Counter()
    scale_counts: Counter[str] = Counter()
    ultra_tiny_count = 0
    invalid_rows = 0
    out_of_bounds_rows = 0
    objects_per_image: list[int] = []
    resolutions: Counter[str] = Counter()

    for img_path in tqdm(image_paths, desc=f"Auditing {split} YOLO labels"):
        with Image.open(img_path) as im:
            img_w, img_h = im.size
        resolutions[f"{img_w}x{img_h}"] += 1

        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        text = lbl_path.read_text(encoding="utf-8").strip()
        lines = text.splitlines() if text else []
        objects_per_image.append(len(lines))

        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                invalid_rows += 1
                continue
            cls_id = int(parts[0])
            xc, yc, wn, hn = map(float, parts[1:])
            if cls_id not in CLASS_NAMES:
                invalid_rows += 1
                continue
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < wn <= 1.0 and 0.0 < hn <= 1.0):
                out_of_bounds_rows += 1
                continue

            class_counts[cls_id] += 1
            area_px = (wn * img_w) * (hn * img_h)
            if area_px < 16 * 16:
                ultra_tiny_count += 1
            if area_px < 32 * 32:
                scale_counts["small_lt_32sq"] += 1
            elif area_px < 96 * 96:
                scale_counts["medium_32sq_to_96sq"] += 1
            else:
                scale_counts["large_ge_96sq"] += 1

    total_boxes = sum(class_counts.values())
    density_arr = np.array(objects_per_image, dtype=np.float64) if objects_per_image else np.zeros(1)

    raw_stats: dict[str, object] = {}
    if raw_ann_dir.is_dir():
        trunc_counts: Counter[str] = Counter()
        occ_counts: Counter[str] = Counter()
        ignored_or_score0 = 0
        for raw_path in raw_ann_dir.glob("*.txt"):
            for raw_line in raw_path.read_text(encoding="utf-8").strip().splitlines():
                parts = [p.strip() for p in raw_line.split(",")]
                if len(parts) < 8:
                    continue
                score = int(float(parts[4]))
                cat = int(float(parts[5]))
                trunc = int(float(parts[6]))
                occ = int(float(parts[7]))
                if score == 0 or cat < 1 or cat > 10:
                    ignored_or_score0 += 1
                    continue
                trunc_counts[TRUNCATION_NAMES.get(trunc, f"unknown_{trunc}")] += 1
                occ_counts[OCCLUSION_NAMES.get(occ, f"unknown_{occ}")] += 1
        raw_stats = {
            "truncation": dict(trunc_counts),
            "occlusion": dict(occ_counts),
            "excluded_ignored_or_score0": ignored_or_score0,
        }

    return {
        "image_count": len(image_paths),
        "label_file_count": len(label_paths),
        "missing_labels": len(missing_labels),
        "orphan_labels": len(orphan_labels),
        "invalid_rows": invalid_rows,
        "out_of_bounds_rows": out_of_bounds_rows,
        "total_boxes": total_boxes,
        "class_distribution": {
            CLASS_NAMES[k]: {
                "count": class_counts[k],
                "pct": round(100.0 * class_counts[k] / total_boxes, 2) if total_boxes else 0.0,
            }
            for k in sorted(CLASS_NAMES)
        },
        "scale_distribution": {
            "ultra_tiny_lt_16sq": {
                "count": ultra_tiny_count,
                "pct": round(100.0 * ultra_tiny_count / total_boxes, 2) if total_boxes else 0.0,
            },
            **{
                key: {
                    "count": scale_counts[key],
                    "pct": round(100.0 * scale_counts[key] / total_boxes, 2) if total_boxes else 0.0,
                }
                for key in ("small_lt_32sq", "medium_32sq_to_96sq", "large_ge_96sq")
            },
        },
        "objects_per_image": {
            "mean": round(float(np.mean(density_arr)), 2),
            "median": round(float(np.median(density_arr)), 2),
            "p90": round(float(np.percentile(density_arr, 90)), 2),
            "max": int(np.max(density_arr)),
        },
        "top_resolutions": dict(resolutions.most_common(5)),
        "raw_annotation_stats": raw_stats,
    }


def audit_unlabeled_split(split: str) -> dict[str, object]:
    """Audit image count and resolutions for the unlabeled competition split."""
    images_dir = DATA_DIR / "images" / split
    image_paths = sorted(images_dir.glob("*.jpg"))
    resolutions: Counter[str] = Counter()
    for img_path in tqdm(image_paths, desc=f"Auditing {split} images"):
        with Image.open(img_path) as im:
            resolutions[f"{im.size[0]}x{im.size[1]}"] += 1
    return {
        "image_count": len(image_paths),
        "top_resolutions": dict(resolutions.most_common(5)),
    }


def main() -> None:
    ensure_workspace_dirs()
    report = {
        "splits": {
            "train": audit_labeled_split("train"),
            "val": audit_labeled_split("val"),
            "test": audit_labeled_split("test"),
            "test-challenge": audit_unlabeled_split("test-challenge"),
        }
    }
    out_path = RESULTS_DIR / "dataset_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[ok] Saved dataset audit to {out_path}")

    for split_name, info in report["splits"].items():
        if "total_boxes" in info:
            small_pct = info["scale_distribution"]["small_lt_32sq"]["pct"]
            tiny_pct = info["scale_distribution"]["ultra_tiny_lt_16sq"]["pct"]
            dens = info["objects_per_image"]
            print(
                f"  {split_name:14s}: {info['image_count']:4d} imgs | "
                f"{info['total_boxes']:6d} boxes | "
                f"small(<32^2)={small_pct:5.1f}% (<16^2={tiny_pct:4.1f}%) | "
                f"obj/img mean={dens['mean']} p90={dens['p90']} max={dens['max']} | "
                f"invalid={info['invalid_rows']} oob={info['out_of_bounds_rows']}"
            )
        else:
            print(f"  {split_name:14s}: {info['image_count']:4d} imgs (unlabeled competition split)")


if __name__ == "__main__":
    main()
