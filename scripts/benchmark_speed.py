"""Inference latency benchmark for Part V (run on an otherwise idle GPU; the queue does this between runs).

    python scripts/benchmark_speed.py baseline_yolo26n_640
    python scripts/benchmark_speed.py baseline_yolo26n_640 scale_yolo26m_640 --table results/speed_benchmark.md
    python scripts/benchmark_speed.py --ensemble scale_yolo26m_640 res_yolo26s_960

Batch 1 over the first --images val images after --warmup images, at the run's training imgsz. Modes:
  full FP32, full FP16 (the deployment-style number), and tiled FP16 (all tiles of a frame in one batch,
  including cross-tile NMS merging). YOLO26 models are timed on both heads (NMS-free and NMS), since
  post-processing cost differs. --ensemble times the submitted two-model pipeline instead (FP16, each model
  tiled at its own imgsz with WBF merging, then cross-model WBF), with the merge stages timed separately.

Per-stage times come from Ultralytics' own profiler, which synchronises CUDA. "end-to-end" is CUDA-synchronised
wall time per image including JPEG decode (and tile merging when tiled). Reported values are medians.
Writes results/<run>/speed.json and, with --table, a consolidated markdown + json summary.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import time
from pathlib import Path

from visdrone_yolo.evaluation import image_paths
from visdrone_yolo.experiments import resolve_experiment
from visdrone_yolo.inference import (
    nms_merge, predict_kwargs, predict_tiled, read_image, set_multi_label_nms, wbf_ensemble, wbf_merge,
)
from visdrone_yolo.paths import RESULTS_DIR, RUNS_DIR


def time_mode(model, paths, kw, warmup: int, tiled: int | None, max_det: int, merge_iou: float, use_cuda: bool,
              merge=nms_merge) -> dict:
    import torch

    stages: dict[str, list[float]] = {"preprocess": [], "inference": [], "postprocess": []}
    model_totals: list[float] = []
    end_to_end: list[float] = []
    for k, path in enumerate(paths):
        if use_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        image = read_image(path)
        if tiled:
            det = predict_tiled(model, image, tiled, 0.25, kw)
            merge(det, merge_iou).top(max_det)
        else:
            result = model.predict(image, **kw)[0]
        if use_cuda:
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        if k < warmup:
            continue
        end_to_end.append(elapsed)
        if not tiled:
            for stage in stages:
                stages[stage].append(result.speed[stage])
            model_totals.append(sum(result.speed[s] for s in stages))
    out = {"end_to_end_ms": round(statistics.median(end_to_end), 2), "images_timed": len(end_to_end)}
    if not tiled:
        out.update({f"{s}_ms": round(statistics.median(v), 2) for s, v in stages.items()})
        out["model_ms"] = round(statistics.median(model_totals), 2)
        out["fps_model"] = round(1000 / out["model_ms"], 1)
    out["fps_end_to_end"] = round(1000 / out["end_to_end_ms"], 1)
    return out


def time_ensemble(runs: list[str], paths, args, use_cuda: bool) -> dict:
    """The submitted pipeline end to end: each model tiled at its own imgsz with WBF merging, then cross-model WBF."""
    import torch
    from ultralytics import YOLO

    members = []
    for run_name in runs:
        imgsz = int(resolve_experiment(run_name)["imgsz"])
        kw = {**predict_kwargs(imgsz, args.conf, args.max_det, False, False, True), "device": args.device}
        members.append((YOLO(str(RUNS_DIR / run_name / "weights" / "best.pt")), imgsz, kw))
    stages = {"models_ms": [], "cross_model_wbf_ms": [], "end_to_end_ms": []}
    for k, path in enumerate(paths):
        if use_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        image = read_image(path)
        dets = [wbf_merge(predict_tiled(m, image, imgsz, 0.25, kw), args.merge_iou).top(args.max_det)
                for m, imgsz, kw in members]
        mid = time.perf_counter()
        wbf_ensemble(dets, iou_thr=args.ensemble_iou).top(args.max_det)
        end = time.perf_counter()
        if k < args.warmup:
            continue
        stages["models_ms"].append((mid - start) * 1000)
        stages["cross_model_wbf_ms"].append((end - mid) * 1000)
        stages["end_to_end_ms"].append((end - start) * 1000)
    out = {key: round(statistics.median(v), 2) for key, v in stages.items()}
    out["images_timed"] = len(stages["end_to_end_ms"])
    out["fps_end_to_end"] = round(1000 / out["end_to_end_ms"], 1)
    # Each member alone in the same session, so the ensemble's overhead is not confounded with GPU state.
    out["members"] = {}
    for run_name, (model, imgsz, kw) in zip(runs, members):
        out["members"][run_name] = {
            f"tiled{imgsz}_fp16_{name}": time_mode(model, paths, kw, args.warmup, imgsz, args.max_det, args.merge_iou,
                                                  use_cuda, merge)["end_to_end_ms"]
            for name, merge in (("nms", nms_merge), ("wbf", wbf_merge))
        }
    return out


def _markdown_table(reports: list[dict]) -> str:
    lines = [
        "Single-session RTX 4060 batch-1 medians (deployment single-label NMS, `conf=0.25`, `max_det=1000`, CUDA-synchronised).",
        "",
        "| Run | imgsz | FP32 model (ms) | FP32 e2e (ms) | FP16 model (ms) | FP16 e2e (ms) | Tiled-640 FP16 e2e (ms) | Extra |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rep in reports:
        m = rep["modes"]
        is_26 = any(k.endswith("_nmsfree") for k in m)
        if is_26:
            for head in ("nms", "nmsfree"):
                fp32 = m.get(f"full_fp32_{head}", {})
                fp16 = m.get(f"full_fp16_{head}", {})
                t640 = m.get(f"tiled640_fp16_{head}", {})
                t960 = m.get(f"tiled960_fp16_{head}", {})
                extra = f"tiled960={t960['end_to_end_ms']}ms" if t960 else ""
                lines.append(
                    f"| {rep['run']} ({head}) | {rep['imgsz']} | {fp32.get('model_ms', '-')} | {fp32.get('end_to_end_ms', '-')} | "
                    f"{fp16.get('model_ms', '-')} | {fp16.get('end_to_end_ms', '-')} | {t640.get('end_to_end_ms', '-')} | {extra} |"
                )
        else:
            fp32 = m.get("full_fp32_nms", {})
            fp16 = m.get("full_fp16_nms", {})
            t640 = m.get("tiled640_fp16_nms", {})
            lines.append(
                f"| {rep['run']} | {rep['imgsz']} | {fp32.get('model_ms', '-')} | {fp32.get('end_to_end_ms', '-')} | "
                f"{fp16.get('model_ms', '-')} | {fp16.get('end_to_end_ms', '-')} | {t640.get('end_to_end_ms', '-')} | |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*")
    p.add_argument("--ensemble", nargs="+", metavar="RUN",
                   help="Time the WBF ensemble of these runs instead (writes results/ensemble/speed.json)")
    p.add_argument("--ensemble-iou", type=float, default=0.6)
    p.add_argument("--images", type=int, default=220)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--max-det", type=int, default=1000)
    p.add_argument("--merge-iou", type=float, default=0.55)
    p.add_argument("--device", default="0")
    p.add_argument("--table", type=Path, help="Optional markdown table output path (also writes .json alongside)")
    args = p.parse_args()

    import torch
    from ultralytics import YOLO

    use_cuda = args.device != "cpu" and torch.cuda.is_available()
    set_multi_label_nms(False)  # deployment single-label NMS
    paths = image_paths("val")[: args.images]
    reports = []

    if args.ensemble:
        report = {
            "runs": args.ensemble, "merge": "per-model tiled WBF (score_mode=max), then cross-model WBF",
            "merge_iou": args.merge_iou, "ensemble_iou": args.ensemble_iou, "half": True, "batch": 1,
            "images": args.images, "warmup": args.warmup, "conf": args.conf, "max_det": args.max_det,
            "multi_label": False, "device": torch.cuda.get_device_name(0) if use_cuda else platform.processor(),
            "torch": torch.__version__, "timing": time_ensemble(args.ensemble, paths, args, use_cuda),
        }
        out = RESULTS_DIR / "ensemble" / "speed.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[ok] ensemble {report['timing']} -> {out}")
        return

    for run_name in args.runs:
        settings = resolve_experiment(run_name)
        imgsz = int(settings["imgsz"])
        is_yolo26 = "yolo26" in str(settings["model"])
        report = {
            "run": run_name, "imgsz": imgsz, "batch": 1, "images": args.images, "warmup": args.warmup,
            "conf": args.conf, "max_det": args.max_det, "merge_iou": args.merge_iou, "multi_label": False,
            "device": torch.cuda.get_device_name(0) if use_cuda else platform.processor(),
            "torch": torch.__version__, "modes": {},
        }
        heads = [("nms", False), ("nmsfree", True)] if is_yolo26 else [("nms", False)]
        mode_list = [("full_fp32", False, None), ("full_fp16", True, None), ("tiled640_fp16", True, 640)]
        if imgsz > 640:
            mode_list.append((f"tiled{imgsz}_fp16", True, imgsz))
        for head, nms_free in heads:
            for name, half, tiled in mode_list:
                if tiled and tiled > 640 and head == "nmsfree":
                    continue
                model = YOLO(str(RUNS_DIR / run_name / "weights" / "best.pt"))  # fresh model: fp16 fusing is sticky
                kw = {**predict_kwargs(imgsz, args.conf, args.max_det, nms_free, False, half), "device": args.device}
                key = f"{name}_{head}"
                report["modes"][key] = time_mode(
                    model, paths, kw, args.warmup, tiled, args.max_det, args.merge_iou, use_cuda
                )
                print(f"[ok] {run_name} {key}: {report['modes'][key]}")
                del model
                gc.collect()
                if use_cuda:
                    torch.cuda.empty_cache()

        out = RESULTS_DIR / run_name
        out.mkdir(parents=True, exist_ok=True)
        (out / "speed.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        reports.append(report)

    if args.table:
        args.table.parent.mkdir(parents=True, exist_ok=True)
        args.table.write_text(_markdown_table(reports), encoding="utf-8")
        args.table.with_suffix(".json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"[ok] consolidated benchmark -> {args.table}")


if __name__ == "__main__":
    main()
