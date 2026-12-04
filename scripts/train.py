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
    elif pipeline.get("p2_head") or pipeline.get("transfer_layers"):
        partial_transfer_model(model_path, pipeline).train(**kwargs)
    else:
        YOLO(model_path).train(**kwargs)
    print(f"[ok] {args.experiment} finished in {(time.perf_counter() - start) / 3600:.2f} h")


def partial_transfer_model(model_path: str, pipeline: dict):
    """Build <stem>.yaml or <stem>-p2.yaml and copy pretrained weights for layers [0, transfer_layers) only.

    Why not Ultralytics' .load(): it matches tensors by index and shape, and the P2 YAML inserts layers, so after the
    shared top-down path (layers 0-16) some pretrained tensors land in semantically different layers whose
    sub-tensor shapes happen to agree (12 tensors at layers 19, 20 and 22 for yolo26s). Copying an explicit, verified
    prefix avoids that, and lets the matched control (same YAML family without P2) get exactly the same transfer,
    so the comparison isolates the P2 head instead of "P2 head + partial re-initialization".
    """
    from ultralytics import YOLO

    n_layers = int(pipeline.get("transfer_layers", 17))
    stem = Path(model_path).stem
    model = YOLO(f"{stem}-p2.yaml" if pipeline.get("p2_head") else f"{stem}.yaml")
    pretrained = YOLO(model_path).model.float().state_dict()
    target = model.model.state_dict()
    layer = lambda key: int(key.split(".")[1])  # noqa: E731
    keep = {k: v for k, v in pretrained.items()
            if layer(k) < n_layers and k in target and target[k].shape == v.shape}
    expected = [k for k in target if layer(k) < n_layers]
    missing = [k for k in expected if k not in keep]
    if missing:  # the prefix must be architecturally identical; refuse a silent partial copy
        raise SystemExit(f"layers 0-{n_layers - 1} differ from {model_path}: e.g. {missing[:3]}")
    model.model.load_state_dict(keep, strict=False)
    print(f"[ok] transferred {len(keep)} tensors (layers 0-{n_layers - 1}) of {len(target)}; the rest start fresh")
    # A truthy ckpt makes Model.train() hand this in-memory model to the trainer (pretrained=True path) instead of
    # rebuilding it from the YAML or re-loading weights from a checkpoint path.
    model.ckpt = {"model": model.model}
    return model


if __name__ == "__main__":  # guard required on Windows: dataloader workers re-import this module
    main()
