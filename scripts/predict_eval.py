"""Predict a split with a trained run in a chosen inference mode, then score it COCO-style.

    python scripts/predict_eval.py baseline_yolo26n_640 --split val                       # full image
    python scripts/predict_eval.py baseline_yolo26n_640 --split val --nms-free            # YOLO26 one-to-one head
    python scripts/predict_eval.py baseline_yolo26n_640 --split val --tta                 # flip/scale TTA
    python scripts/predict_eval.py res_yolo26s_960 --split val --tiled 640 --merge wbf    # tiled + box fusion
    python scripts/predict_eval.py res_yolo26s_960 --split test-challenge --tiled 640 --export

NMS runs multi-label, exactly as Ultralytics' validator does (a box is kept once per class above --conf), so AP
matches Ultralytics' mAP50-95; --single-label gives the predictor's deployment behaviour (tag suffix _single).

Writes runs/<run>/preds/<split>_<tag>.json (raw predictions, reused by scripts/qualitative.py) and, for labelled
splits, results/<run>/coco_<split>_<tag>.json with both protocols (all boxes / official ignored regions).
--export also writes VisDrone-format .txt files (x,y,w,h,score,category+1,-1,-1) zipped for submission.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time

import yaml
from tqdm import tqdm

from visdrone_yolo.evaluation import coco_evaluate, image_paths, load_ground_truth
from visdrone_yolo.inference import (
    _from_result, nms_merge, predict_kwargs, predict_tiled, set_multi_label_nms, wbf_merge,
)
from visdrone_yolo.paths import RESULTS_DIR, RUNS_DIR


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--split", default="val", choices=("val", "test", "test-challenge"))
    p.add_argument("--weights", default="best.pt")
    p.add_argument("--imgsz", type=int, help="Full-image inference size (default: training imgsz)")
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=None, help="NMS IoU threshold (default: Ultralytics predict 0.5)")
    p.add_argument("--max-det", type=int, default=1000)
    p.add_argument("--nms-free", action="store_true", help="Use YOLO26's NMS-free one-to-one head")
    p.add_argument("--tta", action="store_true", help="Ultralytics flip/scale test-time augmentation")
    p.add_argument("--tiled", type=int, metavar="SLICE", help="Tile size in original pixels (enables tiling)")
    p.add_argument("--overlap", type=float, default=0.25)
    p.add_argument("--no-full-pass", action="store_true", help="Tiles only, no extra full-image pass")
    p.add_argument("--merge", choices=("nms", "wbf"), default="nms")
    p.add_argument("--merge-iou", type=float, default=0.55)
    p.add_argument("--half", action="store_true")
    p.add_argument("--device", default="0", help="CUDA index or cpu")
    p.add_argument("--limit", type=int, help="Only the first N images (quick checks)")
    p.add_argument("--export", action="store_true", help="Write VisDrone submission .txt files + zip")
    p.add_argument("--single-label", action="store_true", help="Predictor-style NMS: one class per box (deployment)")
    args = p.parse_args()

    import cv2
    from ultralytics import YOLO

    run_dir = RUNS_DIR / args.run
    imgsz = args.imgsz or int(yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8"))["imgsz"])
    model = YOLO(str(run_dir / "weights" / args.weights))
    kw = {**predict_kwargs(imgsz, args.conf, args.max_det, args.nms_free, args.tta, args.half, iou=args.iou),
          "device": args.device}
    set_multi_label_nms(not args.single_label)

    tag = "full" if not args.tiled else f"tiled{args.tiled}_o{int(args.overlap * 100)}_{args.merge}"
    tag += "_nmsfree" if args.nms_free else ""
    tag += "_single" if args.single_label else ""
    tag += "_tta" if args.tta else ""
    tag += "_nofull" if args.tiled and args.no_full_pass else ""
    tag += f"_iou{int(round(args.iou * 100))}" if args.iou is not None else ""
    tag += f"_miou{int(round(args.merge_iou * 100))}" if args.tiled and abs(args.merge_iou - 0.55) > 1e-6 else ""
    tag += f"_{imgsz}" if args.imgsz else ""
    tag += f"_first{args.limit}" if args.limit else ""

    paths = image_paths(args.split)[: args.limit]
    predictions, start = [], time.perf_counter()
    for image_id, path in enumerate(tqdm(paths, desc=f"{args.run} {args.split} {tag}")):
        if args.tiled:
            det = predict_tiled(model, cv2.imread(str(path)), args.tiled, args.overlap, kw,
                                full_pass=not args.no_full_pass, full_imgsz=imgsz)
            det = (wbf_merge if args.merge == "wbf" else nms_merge)(det, args.merge_iou)
        else:
            det = _from_result(model.predict(str(path), **kw)[0])
        predictions += det.top(args.max_det).to_coco(image_id)
    ms_per_img = (time.perf_counter() - start) * 1000 / max(len(paths), 1)

    pred_dir = run_dir / "preds"
    pred_dir.mkdir(exist_ok=True)
    (pred_dir / f"{args.split}_{tag}.json").write_text(json.dumps(predictions), encoding="utf-8")

    if args.export:
        out = run_dir / "submission" / f"{args.split}_{tag}"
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

    if args.split == "test-challenge":
        return
    if args.limit:  # score only the images that were predicted
        gt = load_ground_truth(args.split)
        keep = set(range(len(paths)))
        load_ground_truth.cache_clear()
        sub = {"images": [im for im in gt["images"] if im["id"] in keep],
               "annotations": [a for a in gt["annotations"] if a["image_id"] in keep], "ignore": gt["ignore"]}
        import visdrone_yolo.evaluation as ev
        ev.load_ground_truth = lambda split: sub  # noqa: E731
        coco_evaluate.__globals__["load_ground_truth"] = ev.load_ground_truth
    report = {
        "run": args.run, "split": args.split, "tag": tag, "imgsz": imgsz, "conf": args.conf,
        "iou": args.iou, "merge_iou": args.merge_iou if args.tiled else None,
        "ms_per_image_end_to_end": round(ms_per_img, 1),
        "coco": coco_evaluate(predictions, args.split, official=False, max_det=args.max_det),
        "official": coco_evaluate(predictions, args.split, official=True, max_det=args.max_det),
    }
    out_dir = RESULTS_DIR / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"coco_{args.split}_{tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    c, o = report["coco"], report["official"]
    print(f"[ok] {args.run} {args.split} {tag}: AP={c['AP']} AP50={c['AP50']} AP_small={c['AP_small']} | "
          f"official AP={o['AP']} | {ms_per_img:.0f} ms/img")


if __name__ == "__main__":
    main()
