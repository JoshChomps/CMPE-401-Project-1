"""Evaluate a trained run on val or the held-out test-dev split (Parts I, III-V).

Writes results/<run>/eval_<split>.json with overall + per-class metrics, model size/complexity and
per-image latency, and copies the normalized confusion matrix next to it.

Keep test-dev untouched until a model is final: select models on val, report on test.
    python scripts/evaluate.py baseline_yolo26n_640 --split val
    python scripts/evaluate.py baseline_yolo26n_640 --split test
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

from visdrone_yolo.paths import CONFIGS_DIR, RESULTS_DIR, RUNS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="Run name under runs/")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--weights", default="best.pt", help="Checkpoint file in runs/<run>/weights/")
    parser.add_argument("--imgsz", type=int, help="Override inference size (default: the run's training imgsz)")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-det", type=int, default=1000, help="Max detections/image (test-dev has up to 461 GT)")
    parser.add_argument("--half", action="store_true", help="FP16 inference")
    args = parser.parse_args()

    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    run_dir = RUNS_DIR / args.run
    train_args = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8"))
    imgsz = args.imgsz or int(train_args["imgsz"])
    ckpt = run_dir / "weights" / args.weights
    model = YOLO(str(ckpt))

    tag = f"eval_{args.split}" + (f"_{imgsz}" if args.imgsz else "")
    metrics = model.val(
        data=str(CONFIGS_DIR / "visdrone.yaml"), split=args.split, imgsz=imgsz, batch=args.batch,
        max_det=args.max_det, half=args.half, device=0, plots=True,
        project=str(run_dir), name=tag, exist_ok=True,
    )

    box, names = metrics.box, metrics.names
    per_class = {
        names[int(c)]: {
            "P": round(float(box.p[i]), 4), "R": round(float(box.r[i]), 4),
            "AP50": round(float(box.ap50[i]), 4), "AP50-95": round(float(box.ap[i]), 4),
        }
        for i, c in enumerate(box.ap_class_index)
    }
    report = {
        "run": args.run, "split": args.split, "checkpoint": args.weights, "imgsz": imgsz,
        "max_det": args.max_det, "half": args.half,
        "overall": {
            "P": round(float(box.mp), 4), "R": round(float(box.mr), 4),
            "mAP50": round(float(box.map50), 4), "mAP50-95": round(float(box.map), 4),
        },
        "per_class": per_class,
        "model": {
            "params_M": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 3),
            "GFLOPs@imgsz": round(float(get_flops(model.model, imgsz)), 2),
            "checkpoint_MB": round(ckpt.stat().st_size / 2**20, 2),
        },
        "speed_ms_per_img": {k: round(float(v), 3) for k, v in metrics.speed.items()},
    }

    out_dir = RESULTS_DIR / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    cm = Path(metrics.save_dir) / "confusion_matrix_normalized.png"
    if cm.exists():
        shutil.copy(cm, out_dir / f"{tag}_confusion_matrix_normalized.png")

    o = report["overall"]
    print(f"[ok] {args.run} on {args.split}@{imgsz}: mAP50={o['mAP50']:.4f} mAP50-95={o['mAP50-95']:.4f} "
          f"P={o['P']:.4f} R={o['R']:.4f} -> {out_dir / (tag + '.json')}")


if __name__ == "__main__":
    main()
