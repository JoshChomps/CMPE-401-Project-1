"""Train a named experiment from configs/experiments.yaml.

Examples:
    python scripts/train.py --list
    python scripts/train.py baseline_yolo26n_640 --dry-run
    python scripts/train.py baseline_yolo26n_640
    python scripts/train.py baseline_yolo26n_640 --resume
    python scripts/train.py baseline_yolo26n_640 --smoke   # 1 epoch on 5% of train, writes to runs/_smoke
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from visdrone_yolo.experiments import load_experiments, resolve_experiment, to_train_kwargs
from visdrone_yolo.paths import RUNS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", nargs="?", help="Experiment name from configs/experiments.yaml")
    parser.add_argument("--list", action="store_true", help="List experiment names and exit")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved train kwargs and exit")
    parser.add_argument("--resume", action="store_true", help="Resume from runs/<name>/weights/last.pt")
    parser.add_argument("--smoke", action="store_true", help="Pipeline check: 1 epoch on 5%% of train data")
    args = parser.parse_args()

    if args.list:
        for name in load_experiments()[1]:
            print(name)
        return
    if not args.experiment:
        parser.error("experiment name required (or --list)")

    model_path, kwargs, pipeline = to_train_kwargs(resolve_experiment(args.experiment))
    if any(k.startswith(("sahi", "wbf")) for k in pipeline):
        raise SystemExit(f"{args.experiment} is an inference-time experiment; it has nothing to train.")

    if args.smoke:
        kwargs.update(epochs=1, fraction=0.05, project=str(RUNS_DIR / "_smoke"), exist_ok=True, plots=False)

    print(json.dumps({"model": model_path, **kwargs, "pipeline": pipeline}, indent=2))
    if args.dry_run:
        return
    run_dir = Path(kwargs["project"]) / kwargs["name"]
    if not args.resume and not args.smoke and run_dir.exists():
        # Ultralytics would silently train into "<name>-2", breaking every tool that reads runs/<name>.
        raise SystemExit(f"{run_dir} already exists: use --resume, or move/delete it to start over.")

    from ultralytics import YOLO  # imported late so --list/--dry-run stay fast

    start = time.perf_counter()
    if args.resume:
        last = RUNS_DIR / kwargs["name"] / "weights" / "last.pt"
        # Resume restores the checkpoint's own args; re-apply workers so config changes (RAM limits) take effect.
        YOLO(str(last)).train(resume=True, workers=kwargs["workers"])
    elif pipeline.get("p2_head"):
        # Ultralytics' stock <family>-p2.yaml adds a stride-4 head; the scale letter comes from the
        # weights name (yolo26s.pt -> yolo26s-p2.yaml). Only index+shape matches transfer (~360/902 tensors for s:
        # the backbone); the P2 YAML shifts neck indices, so the neck and all heads train from scratch.
        stem = Path(model_path).stem
        YOLO(f"{stem}-p2.yaml").load(model_path).train(**kwargs)
    else:
        YOLO(model_path).train(**kwargs)
    print(f"[ok] {args.experiment} finished in {(time.perf_counter() - start) / 3600:.2f} h")


if __name__ == "__main__":  # guard required on Windows: dataloader workers re-import this module
    main()
