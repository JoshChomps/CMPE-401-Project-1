"""Run the training queue (configs/queue.yaml) unattended, one experiment at a time.

For each experiment, in order:
  * skip it if runs/<name>/.done exists, or alias it if its resolved settings match an earlier entry
  * wait until no other process is using the GPU (8 GB VRAM cannot be shared without a ~10x slowdown)
  * train it, resuming from last.pt if a previous attempt was interrupted
  * mark it done, then write the Part I/II analysis and val metrics to results/<name>/
Finally rebuild results/experiments_table.md over every finished run.

Safe to stop (close the window / Ctrl+C) and restart at any time. Log: runs/queue.log
    python scripts/run_queue.py            # run the queue
    python scripts/run_queue.py --plan     # show what would run, skip, or alias; no GPU use
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

from visdrone_yolo.experiments import load_experiments, resolve_experiment, to_train_kwargs
from visdrone_yolo.paths import CONFIGS_DIR, RESULTS_DIR, ROOT_DIR, RUNS_DIR

PY = sys.executable
LOG = RUNS_DIR / "queue.log"
POLL_S = 60
IDLE_CHECKS = 3  # GPU must be free on this many consecutive polls before a run starts


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    RUNS_DIR.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def gpu_users() -> list[str]:
    """PIDs of other processes holding a CUDA context (empty list = GPU free)."""
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout
    return [p.strip() for p in out.splitlines() if p.strip() and p.strip() != str(os.getpid())]


def wait_for_gpu() -> None:
    free_streak, announced = 0, False
    while free_streak < IDLE_CHECKS:
        users = gpu_users()
        if users:
            if not announced:
                log(f"waiting: GPU in use by PID(s) {', '.join(users)}; polling every {POLL_S}s")
                announced = True
            free_streak = 0
        else:
            free_streak += 1
        if free_streak < IDLE_CHECKS:
            time.sleep(POLL_S)
    if announced:
        log("GPU is free")


def signature(name: str) -> str:
    """Everything that affects training except the run name, so identical experiments collapse.

    Values equal to the Ultralytics default are dropped, so writing a default out explicitly
    (e.g. aug_default's mosaic: 1.0) does not make an otherwise identical run look different.
    """
    from ultralytics.utils import DEFAULT_CFG_DICT

    model, kwargs, pipeline = to_train_kwargs(resolve_experiment(name))
    kwargs.pop("name")
    kwargs = {k: v for k, v in kwargs.items() if DEFAULT_CFG_DICT.get(k, object()) != v}
    return json.dumps({"model": model, **kwargs, **pipeline}, sort_keys=True)


def plan() -> list[tuple[str, str, str | None]]:
    """[(name, action, alias_of)] where action is 'done', 'alias', 'resume' or 'train'."""
    queue = yaml.safe_load((CONFIGS_DIR / "queue.yaml").read_text(encoding="utf-8"))["queue"]
    seen: dict[str, str] = {}
    steps = []
    for name in queue:
        sig = signature(name)
        if sig in seen:
            steps.append((name, "alias", seen[sig]))
            continue
        seen[sig] = name
        run_dir = RUNS_DIR / name
        if (run_dir / ".done").exists():
            steps.append((name, "done", None))
        elif (run_dir / "weights" / "last.pt").exists():
            steps.append((name, "resume", None))
        else:
            steps.append((name, "train", None))
    return steps


def run(cmd: list[str]) -> int:
    log("$ " + " ".join(cmd[1:]))
    return subprocess.run(cmd, cwd=ROOT_DIR).returncode


def eval_batch(imgsz: int) -> int:
    return 8 if imgsz <= 640 else 4 if imgsz <= 960 else 2


def post_process(name: str) -> None:
    imgsz = int(resolve_experiment(name)["imgsz"])
    run([PY, "scripts/analyze_runs.py", name])
    run([PY, "scripts/evaluate.py", name, "--split", "val", "--batch", str(eval_batch(imgsz))])


def write_aliases(steps: list[tuple[str, str, str | None]]) -> None:
    """Map every experiment in experiments.yaml that duplicates a queued run onto that run."""
    queued = {signature(n): n for n, action, _ in steps if action != "alias"}
    aliases = {n: of for n, action, of in steps if action == "alias"}
    for name, entry in load_experiments()[1].items():
        if name in queued.values() or any(k.startswith(("sahi", "wbf")) for k in entry.get("overrides", {})):
            continue
        if (of := queued.get(signature(name))) is not None:
            aliases[name] = of
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "run_aliases.json").write_text(json.dumps(aliases, indent=2), encoding="utf-8")


def rebuild_table() -> None:
    done = [p.parent.name for p in sorted(RUNS_DIR.glob("*/.done"))]
    if done:
        run([PY, "scripts/analyze_runs.py", *done, "--table", str(RESULTS_DIR / "experiments_table.md")])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", action="store_true", help="Print the plan and exit")
    args = parser.parse_args()

    steps = plan()
    if args.plan:
        for name, action, of in steps:
            print(f"  {action:7s} {name}" + (f"  (same settings as {of})" if of else ""))
        write_aliases(steps)
        print(f"aliases -> {RESULTS_DIR / 'run_aliases.json'}")
        print((RESULTS_DIR / "run_aliases.json").read_text(encoding="utf-8"))
        return

    write_aliases(steps)
    log(f"queue started: {sum(a in ('train', 'resume') for _, a, _ in steps)} run(s) to do")
    failures = 0
    while True:
        # Re-plan each time so queue.yaml / experiments.yaml edits take effect between runs.
        todo = [(n, a) for n, a, _ in plan() if a in ("train", "resume")]
        todo = [(n, a) for n, a in todo if not (RUNS_DIR / n / ".failed").exists()]
        if not todo:
            break
        name, action = todo[0]
        run_dir = RUNS_DIR / name
        if action == "train" and run_dir.exists():
            # Leftover from a crash before the first checkpoint: move aside so Ultralytics reuses the name.
            stale = run_dir.with_name(f"{name}_stale_{datetime.now():%Y%m%d_%H%M%S}")
            shutil.move(run_dir, stale)
            log(f"moved incomplete {name} (no checkpoint) to {stale.name}")

        wait_for_gpu()
        log(f"{'resuming' if action == 'resume' else 'starting'} {name}")
        start = time.perf_counter()
        cmd = [PY, "scripts/train.py", name] + (["--resume"] if action == "resume" else [])
        code = run(cmd)
        hours = (time.perf_counter() - start) / 3600
        if code != 0:
            failures += 1
            log(f"FAILED {name} (exit {code}) after {hours:.2f} h")
            if not (run_dir / "weights" / "last.pt").exists() or failures >= 3:
                # Nothing to resume from, or repeated failures: park it so the rest of the queue proceeds.
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / ".failed").write_text(f"exit {code}\n", encoding="utf-8")
                log(f"parked {name}; delete runs/{name}/.failed to retry it")
                failures = 0
            continue
        failures = 0
        (run_dir / ".done").write_text(f"{datetime.now().isoformat()}\n", encoding="utf-8")
        log(f"finished {name} in {hours:.2f} h")
        post_process(name)
        rebuild_table()

    log("queue empty: all runs done (or parked as .failed)")


if __name__ == "__main__":
    main()
