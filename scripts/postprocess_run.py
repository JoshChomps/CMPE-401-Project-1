"""Post-process finished training runs: analysis, val metrics, COCO evaluations, latency benchmark, results table.

    python scripts/postprocess_run.py baseline_yolo26n_640     # one run
    python scripts/postprocess_run.py --pending                # every finished run not yet at the current version

Each step is skipped when its output already exists (use --force to redo), so the script is cheap to re-run.
The queue calls it fresh after every run, so changes here take effect without restarting the queue.
Bump VERSION when adding a step: --pending then backfills it for runs finished earlier.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from visdrone_yolo.experiments import resolve_experiment
from visdrone_yolo.paths import RESULTS_DIR, ROOT_DIR, RUNS_DIR

VERSION = 3  # 1: analysis + val metrics + full/tiled COCO evals; 2: + latency benchmark;
# 3: multi-label NMS (validator protocol) for every model, YOLO26 NMS-free head as an extra full-image eval
PY = sys.executable


def eval_batch(imgsz: int) -> int:
    return 8 if imgsz <= 640 else 4 if imgsz <= 960 else 2


def steps(name: str) -> list[tuple[Path | None, list[str]]]:
    """(output that marks the step done, or None to always run; command)."""
    settings = resolve_experiment(name)
    imgsz = int(settings["imgsz"])
    yolo26 = "yolo26" in str(settings["model"])
    out = RESULTS_DIR / name
    # Every model is compared on the same protocol: NMS head, multi-label NMS (as Ultralytics' validator).
    # YOLO26's NMS-free head is evaluated as well, as a head comparison.
    extra = [(out / "coco_val_full_nmsfree.json", ["scripts/predict_eval.py", name, "--split", "val", "--nms-free"])]
    return [
        (None, ["scripts/analyze_runs.py", name]),
        (out / "eval_val.json", ["scripts/evaluate.py", name, "--split", "val", "--batch", str(eval_batch(imgsz))]),
        (out / "coco_val_full.json", ["scripts/predict_eval.py", name, "--split", "val"]),
        (out / "coco_val_tiled640_o25_nms.json",
         ["scripts/predict_eval.py", name, "--split", "val", "--tiled", "640", "--merge", "nms"]),
        *(extra if yolo26 else []),
        (out / "speed.json", ["scripts/benchmark_speed.py", name]),
    ]


def process(name: str, force: bool) -> bool:
    log_file = RUNS_DIR / "_logs" / f"{name}.eval.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    ok = True
    for output, cmd in steps(name):
        if output is not None and output.exists() and not force:
            continue
        print(f"[..] {name}: {' '.join(cmd)}", flush=True)
        with log_file.open("a", encoding="utf-8", errors="replace") as f:
            f.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} {' '.join(cmd)} =====\n")
            f.flush()
            code = subprocess.run([PY, *cmd], cwd=ROOT_DIR, stdout=f, stderr=subprocess.STDOUT).returncode
        if code != 0:
            ok = False
            print(f"[!!] {name}: {cmd[0]} exited {code}; see {log_file.relative_to(ROOT_DIR)}", flush=True)
    if ok:
        (RUNS_DIR / name / ".postprocessed").write_text(str(VERSION), encoding="utf-8")
    return ok


def finished_runs() -> list[str]:
    return [p.parent.name for p in sorted(RUNS_DIR.glob("*/.done"))]


def pending_runs() -> list[str]:
    def version(name: str) -> int:
        marker = RUNS_DIR / name / ".postprocessed"
        return int(marker.read_text().strip() or 0) if marker.exists() else 0
    return [n for n in finished_runs() if version(n) < VERSION]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*")
    p.add_argument("--pending", action="store_true", help="Every finished run below the current VERSION")
    p.add_argument("--force", action="store_true", help="Redo steps whose outputs already exist")
    args = p.parse_args()

    names = args.runs + (pending_runs() if args.pending else [])
    if not names:
        print("[ok] nothing to post-process")
        return
    results = {name: process(name, args.force) for name in dict.fromkeys(names)}
    done = finished_runs()
    if done:
        subprocess.run([PY, "scripts/analyze_runs.py", *done, "--table", str(RESULTS_DIR / "experiments_table.md")],
                       cwd=ROOT_DIR, stdout=subprocess.DEVNULL)
    print(f"[ok] post-processed {sum(results.values())}/{len(results)} run(s)")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
