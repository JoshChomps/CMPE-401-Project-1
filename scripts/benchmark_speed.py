"""Inference latency benchmark for Part V (run on an otherwise idle GPU; the queue does this between runs).

    python scripts/benchmark_speed.py baseline_yolo26n_640

Batch 1 over the first --images val images after --warmup images, at the run's training imgsz. Modes:
  full FP32, full FP16 (the deployment-style number), and tiled 640 FP16 (all tiles of a frame in one batch).
YOLO26 models are timed on both heads (NMS-free and NMS), since post-processing cost differs.

Per-stage times come from Ultralytics' own profiler, which synchronises CUDA, so they measure GPU work rather than
kernel launches. "end-to-end" is wall time per image including JPEG decode. Reported values are medians.
Writes results/<run>/speed.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import cv2

from visdrone_yolo.evaluation import image_paths
from visdrone_yolo.experiments import resolve_experiment
from visdrone_yolo.inference import predict_kwargs, predict_tiled
from visdrone_yolo.paths import RESULTS_DIR, RUNS_DIR


def time_mode(model, paths, kw, warmup: int, tiled: int | None) -> dict:
    stages: dict[str, list[float]] = {"preprocess": [], "inference": [], "postprocess": []}
    end_to_end = []
    for k, path in enumerate(paths):
        start = time.perf_counter()
        image = cv2.imread(str(path))
        if tiled:
            predict_tiled(model, image, tiled, 0.25, kw)
        else:
            result = model.predict(image, **kw)[0]
        elapsed = (time.perf_counter() - start) * 1000
        if k < warmup:
            continue
        end_to_end.append(elapsed)
        if not tiled:
            for stage in stages:
                stages[stage].append(result.speed[stage])
    out = {"end_to_end_ms": round(statistics.median(end_to_end), 2), "images_timed": len(end_to_end)}
    if not tiled:
        out.update({f"{s}_ms": round(statistics.median(v), 2) for s, v in stages.items()})
        out["model_ms"] = round(sum(out[f"{s}_ms"] for s in stages), 2)
        out["fps_model"] = round(1000 / out["model_ms"], 1)
    out["fps_end_to_end"] = round(1000 / out["end_to_end_ms"], 1)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--images", type=int, default=220)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--device", default="0")
    args = p.parse_args()

    import torch
    from ultralytics import YOLO

    settings = resolve_experiment(args.run)
    imgsz = int(settings["imgsz"])
    is_yolo26 = "yolo26" in str(settings["model"])
    paths = image_paths("val")[: args.images]
    report = {
        "run": args.run, "imgsz": imgsz, "batch": 1, "images": args.images, "warmup": args.warmup, "conf": 0.25,
        "device": torch.cuda.get_device_name(0) if args.device != "cpu" else platform.processor(),
        "torch": torch.__version__, "modes": {},
    }
    heads = [("nmsfree", True), ("nms", False)] if is_yolo26 else [("nms", False)]
    for head, nms_free in heads:
        for name, half, tiled in (("full_fp32", False, None), ("full_fp16", True, None), ("tiled640_fp16", True, 640)):
            if tiled and head == "nms" and is_yolo26:
                continue  # tiled timing only for the head the evaluation uses
            model = YOLO(str(RUNS_DIR / args.run / "weights" / "best.pt"))  # fresh model: fp16 fusing is sticky
            kw = {**predict_kwargs(imgsz, 0.25, 300, nms_free, False, half), "device": args.device}
            key = f"{name}_{head}"
            report["modes"][key] = time_mode(model, paths, kw, args.warmup, tiled)
            print(f"[ok] {args.run} {key}: {report['modes'][key]}")

    out = RESULTS_DIR / args.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "speed.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
