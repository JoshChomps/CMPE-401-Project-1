"""Download and prepare VisDrone2019-DET splits and pretrained YOLO weights."""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from visdrone_yolo.paths import DATA_DIR, WEIGHTS_DIR, ensure_workspace_dirs

VISDRONE_ASSETS_BASE = "https://github.com/ultralytics/assets/releases/download/v0.0.0"

SPLITS: dict[str, dict[str, object]] = {
    "train": {
        "zip_name": "VisDrone2019-DET-train.zip",
        "has_labels": True,
    },
    "val": {
        "zip_name": "VisDrone2019-DET-val.zip",
        "has_labels": True,
    },
    "test": {
        "zip_name": "VisDrone2019-DET-test-dev.zip",
        "has_labels": True,
    },
    "test-challenge": {
        "zip_name": "VisDrone2019-DET-test-challenge.zip",
        "has_labels": False,
    },
}

STARTER_WEIGHTS: dict[str, str] = {
    "yolo26n.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt",
    "yolo26s.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt",
    "yolo26m.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt",
    "yolo11n.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
    "yolo11s.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt",
    "yolov8n.pt": "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt",
}


class _DownloadProgress(tqdm):
    """tqdm adapter for urllib.request.urlretrieve."""

    def update_to(self, blocks: int = 1, block_size: int = 1, total_size: int | None = None) -> None:
        if total_size is not None and total_size > 0:
            self.total = total_size
        self.update(blocks * block_size - self.n)


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    """Download a file to a temporary path then atomically rename into place."""
    if dest.exists() and not force:
        print(f"[skip] {dest.name} already exists")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()

    with _DownloadProgress(unit="B", unit_scale=True, unit_divisor=1024, desc=dest.name) as bar:
        urllib.request.urlretrieve(url, filename=tmp_path, reporthook=bar.update_to)

    if dest.exists():
        dest.unlink()
    shutil.move(str(tmp_path), str(dest))
    return dest


def _find_subdir(root: Path, name: str) -> Path | None:
    """Locate a directory named `name` at root or one level beneath it."""
    direct = root / name
    if direct.is_dir():
        return direct
    for child in root.iterdir():
        if child.is_dir():
            nested = child / name
            if nested.is_dir():
                return nested
    return None


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def convert_visdrone_annotation(
    ann_path: Path,
    img_width: int,
    img_height: int,
) -> list[str]:
    """Convert one VisDrone raw annotation file into normalized YOLO label lines."""
    inv_w = 1.0 / img_width
    inv_h = 1.0 / img_height
    lines: list[str] = []

    raw_text = ann_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return lines

    for raw_line in raw_text.splitlines():
        parts = [p.strip() for p in raw_line.split(",")]
        if len(parts) < 6:
            continue
        x, y, w, h = map(float, parts[:4])
        score = int(float(parts[4]))
        category = int(float(parts[5]))

        # Skip ignored regions (category 0), "others" (category 11), score==0, or degenerate boxes.
        if score == 0 or category < 1 or category > 10 or w <= 0 or h <= 0:
            continue

        # Clip corners to image bounds before normalizing, matching evaluation.py.
        x0 = max(x, 0.0)
        y0 = max(y, 0.0)
        x1 = min(x + w, float(img_width))
        y1 = min(y + h, float(img_height))
        if x1 <= x0 or y1 <= y0:
            continue
        cls_id = category - 1
        x_center = _clamp01(((x0 + x1) * 0.5) * inv_w)
        y_center = _clamp01(((y0 + y1) * 0.5) * inv_h)
        w_norm = _clamp01((x1 - x0) * inv_w)
        h_norm = _clamp01((y1 - y0) * inv_h)
        if w_norm <= 0.0 or h_norm <= 0.0:
            continue

        lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

    return lines


def prepare_split(split: str, cfg: dict[str, object], force: bool = False) -> None:
    """Download, extract, convert, and verify one VisDrone2019-DET split."""
    zip_name = str(cfg["zip_name"])
    has_labels = bool(cfg["has_labels"])

    images_dir = DATA_DIR / "images" / split
    labels_dir = DATA_DIR / "labels" / split
    raw_ann_dir = DATA_DIR / "raw_annotations" / split

    if not force and images_dir.is_dir() and any(images_dir.glob("*.jpg")):
        if not has_labels or (labels_dir.is_dir() and raw_ann_dir.is_dir() and any(labels_dir.glob("*.txt"))):
            print(f"[skip] Split '{split}' already prepared in {DATA_DIR}")
            return

    if force:
        for target in (images_dir, labels_dir, raw_ann_dir):
            if target.exists():
                shutil.rmtree(target)

    zip_path = DATA_DIR / zip_name
    extract_dir = DATA_DIR / f"_extract_{split}"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)

    url = f"{VISDRONE_ASSETS_BASE}/{zip_name}"
    download_file(url, zip_path, force=force)

    print(f"[extract] {zip_name} -> {extract_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    src_images = _find_subdir(extract_dir, "images")
    if src_images is None:
        raise FileNotFoundError(f"Could not find 'images' folder inside {zip_name}")

    images_dir.mkdir(parents=True, exist_ok=True)
    img_files = sorted(src_images.glob("*.jpg"))
    for img_path in tqdm(img_files, desc=f"Moving {split} images"):
        dest_img = images_dir / img_path.name
        if dest_img.exists():
            dest_img.unlink()
        shutil.move(str(img_path), str(dest_img))

    if has_labels:
        src_anns = _find_subdir(extract_dir, "annotations")
        if src_anns is None:
            raise FileNotFoundError(f"Could not find 'annotations' folder inside {zip_name}")

        labels_dir.mkdir(parents=True, exist_ok=True)
        raw_ann_dir.mkdir(parents=True, exist_ok=True)

        ann_files = sorted(src_anns.glob("*.txt"))
        for ann_path in tqdm(ann_files, desc=f"Converting {split} labels"):
            img_path = images_dir / f"{ann_path.stem}.jpg"
            if not img_path.exists():
                raise FileNotFoundError(f"Missing image for annotation: {img_path}")

            with Image.open(img_path) as im:
                width, height = im.size

            yolo_lines = convert_visdrone_annotation(ann_path, width, height)
            (labels_dir / ann_path.name).write_text("".join(yolo_lines), encoding="utf-8")

            dest_raw = raw_ann_dir / ann_path.name
            if dest_raw.exists():
                dest_raw.unlink()
            shutil.move(str(ann_path), str(dest_raw))

    shutil.rmtree(extract_dir)
    zip_path.unlink(missing_ok=True)
    print(f"[ok] Split '{split}' ready ({len(img_files)} images)")


def download_and_verify_weights(force: bool = False) -> None:
    """Download starter YOLO checkpoints into weights/ and verify Ultralytics loading."""
    from ultralytics import YOLO

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in STARTER_WEIGHTS.items():
        dest = WEIGHTS_DIR / filename
        download_file(url, dest, force=force)
        model = YOLO(str(dest))
        n_params = sum(p.numel() for p in model.model.parameters())
        print(f"[ok] Verified {filename}: {n_params:,} parameters")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pull VisDrone2019-DET splits and YOLO weights.")
    parser.add_argument("--force", action="store_true", help="Re-download and overwrite existing files.")
    parser.add_argument("--skip-weights", action="store_true", help="Only download and prepare VisDrone splits.")
    parser.add_argument("--skip-data", action="store_true", help="Only download and verify YOLO weights.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_workspace_dirs()

    if not args.skip_data:
        for split, cfg in SPLITS.items():
            prepare_split(split, cfg, force=args.force)

    if not args.skip_weights:
        download_and_verify_weights(force=args.force)


if __name__ == "__main__":
    main()
