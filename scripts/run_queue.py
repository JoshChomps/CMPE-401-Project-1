"""Run the training queue (configs/queue.yaml) unattended, one experiment at a time.

For each experiment, in order:
  * skip it if runs/<name>/.done exists, or alias it if its resolved settings match an earlier entry
  * wait until the machine has room: little VRAM in use by other jobs and enough free system RAM
  * train it, resuming from last.pt if a previous attempt was interrupted
  * while it trains, back off if another job starts competing for the GPU and RAM (both nearly exhausted
    for ~10 minutes): stop the run, wait for room again, and resume from its last finished epoch
  * mark it done, then write the Part I/II analysis, val metrics, and full-image + tiled COCO evaluation
Finally rebuild results/experiments_table.md over every finished run.

Safe to stop and restart at any time. Log: runs/queue.log; per-run output: runs/_logs/<name>.log
    python scripts/run_queue.py            # run the queue
    python scripts/run_queue.py --plan     # show what would run, skip, or alias; no GPU use
"""

from __future__ import annotations

import argparse
import ctypes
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
IDLE_CHECKS = 3  # resources must be free on this many consecutive polls before a run starts
# Start only when other jobs leave room. A YOLO run needs roughly 3-6 GB of the 8 GB VRAM and ~8 GB of RAM;
# small jobs from other projects can share the machine, large ones push both into swap (a ~100x slowdown).
MAX_USED_MIB = 2048
MIN_FREE_RAM_MIB = 2000  # this laptop idles at ~2-3 GB free with a browser and editors open
# Back off mid-run when VRAM is nearly full *and* RAM is nearly exhausted for CONTENTION_POLLS polls in a row.
CONTENDED_VRAM_MIB = 7600
CONTENDED_FREE_RAM_MIB = 1500
CONTENTION_POLLS = 10
MAX_STALLED_FAILURES = 3  # park a run after this many consecutive failures that made no epoch progress
PAUSED = -1000  # run_training() return code when the watchdog stopped the run


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    RUNS_DIR.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:  # file first: a paused console (QuickEdit) blocks print()
        f.write(line + "\n")
    print(line, flush=True)


def _smi(query: str) -> list[str]:
    out = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def gpu_state() -> tuple[int, list[str]]:
    """(VRAM in use across all processes in MiB, PIDs of other CUDA processes)."""
    used = int(_smi("--query-gpu=memory.used")[0])
    return used, [p for p in _smi("--query-compute-apps=pid") if p != str(os.getpid())]


def free_ram_mib() -> int:
    """Available physical memory (Windows GlobalMemoryStatusEx)."""
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return int(status.ullAvailPhys / 2**20)


def wait_for_room() -> None:
    free_streak, announced = 0, False
    while free_streak < IDLE_CHECKS:
        used, users = gpu_state()
        ram = free_ram_mib()
        if used > MAX_USED_MIB or ram < MIN_FREE_RAM_MIB:
            if not announced:
                log(f"waiting: {used} MiB VRAM in use (limit {MAX_USED_MIB}), {ram} MiB RAM free "
                    f"(need {MIN_FREE_RAM_MIB}); GPU PID(s) {', '.join(users) or 'none'}; polling every {POLL_S}s")
                announced = True
            free_streak = 0
        else:
            free_streak += 1
        if free_streak < IDLE_CHECKS:
            time.sleep(POLL_S)
    used, users = gpu_state()
    log(f"room to train: {used} MiB VRAM in use, {free_ram_mib()} MiB RAM free"
        + (f", sharing GPU with PID(s) {', '.join(users)}" if users else ""))


def signature(name: str) -> str:
    """Everything that affects training except the run name, so identical experiments collapse.

    Values equal to the Ultralytics default are dropped, so writing a default out explicitly
    (e.g. aug_default's mosaic: 1.0) does not make an otherwise identical run look different.
    Dataloader workers do not change what is learned and are ignored.
    """
    from ultralytics.utils import DEFAULT_CFG_DICT

    model, kwargs, pipeline = to_train_kwargs(resolve_experiment(name))
    kwargs.pop("name")
    kwargs.pop("workers", None)
    kwargs = {k: v for k, v in kwargs.items() if DEFAULT_CFG_DICT.get(k, object()) != v}
    return json.dumps({"model": model, **kwargs, **pipeline}, sort_keys=True)


def training_finished(last: Path) -> bool:
    """Ultralytics marks a completed (or early-stopped) run by stripping last.pt and setting epoch = -1."""
    import torch

    try:
        return torch.load(last, map_location="cpu", weights_only=False).get("epoch", 0) == -1
    except Exception:  # noqa: BLE001 - a truncated checkpoint is simply "not finished"
        return False


def plan() -> list[tuple[str, str, str | None]]:
    """[(name, action, alias_of)]; action is 'done', 'alias', 'finalize', 'resume' or 'train'."""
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
        last = run_dir / "weights" / "last.pt"
        if (run_dir / ".done").exists():
            steps.append((name, "done", None))
        elif last.exists():
            # Trained to the end but never marked done (e.g. the queue was stopped during post-processing).
            steps.append((name, "finalize" if training_finished(last) else "resume", None))
        else:
            steps.append((name, "train", None))
    return steps


def run(cmd: list[str], log_file: Path | None = None) -> int:
    """Run a step; with log_file, capture its full output there (appending) so failures can be diagnosed."""
    log("$ " + " ".join(cmd[1:]) + (f"  > {log_file.relative_to(ROOT_DIR)}" if log_file else ""))
    if log_file is None:
        return subprocess.run(cmd, cwd=ROOT_DIR).returncode
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8", errors="replace") as f:
        f.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} {' '.join(cmd[1:])} =====\n")
        f.flush()
        return subprocess.run(cmd, cwd=ROOT_DIR, stdout=f, stderr=subprocess.STDOUT, env=_env()).returncode


def _env() -> dict:
    return {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}


def run_training(cmd: list[str], log_file: Path) -> int:
    """Run training with a contention watchdog. Returns the exit code, or PAUSED if the watchdog stopped it."""
    log("$ " + " ".join(cmd[1:]) + f"  > {log_file.relative_to(ROOT_DIR)}")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8", errors="replace") as f:
        f.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} {' '.join(cmd[1:])} =====\n")
        f.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT_DIR, stdout=f, stderr=subprocess.STDOUT, env=_env())
        contended = 0
        while True:
            try:
                return proc.wait(timeout=POLL_S)
            except subprocess.TimeoutExpired:
                pass
            try:
                used, users = gpu_state()
            except (subprocess.CalledProcessError, ValueError, IndexError):
                continue
            # The venv python.exe is a launcher, so the process on the GPU is a child of proc, not proc itself.
            # Only another job on the GPU counts: a large model (P2 head) fills VRAM on its own, and pausing it
            # for that only throws away the partial epoch.
            others = [u for u in users if u not in training_pids(cmd[2])]
            ram = free_ram_mib()
            contended = contended + 1 if (others and used >= CONTENDED_VRAM_MIB
                                          and ram < CONTENDED_FREE_RAM_MIB) else 0
            if contended >= CONTENTION_POLLS:
                log(f"contention: {used} MiB VRAM in use and {ram} MiB RAM free for {CONTENTION_POLLS} polls "
                    f"(other GPU PID(s): {', '.join(others)}); stopping the run to resume later")
                # taskkill /T also stops the dataloader worker processes.
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
                proc.wait()
                return PAUSED


def epochs_done(run_dir: Path) -> int:
    csv = run_dir / "results.csv"
    return max(0, len(csv.read_text(encoding="utf-8").splitlines()) - 1) if csv.exists() else 0


def log_tail(log_file: Path, n: int = 12) -> None:
    """Copy the end of a failed run's output (the traceback) into queue.log."""
    if not log_file.exists():
        return
    # splitlines() also splits progress-bar carriage returns, so the last lines are the final output.
    lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in [ln for ln in lines if ln.strip()][-n:]:
        log(f"    | {line[:200]}")


def post_process_pending() -> None:
    """Analysis, val metrics, COCO evaluations and latency for every finished run that still needs them.

    A separate script, started fresh each time, so post-processing changes apply without restarting the queue.
    It runs while the GPU is otherwise idle (between training runs), which the latency benchmark relies on.
    """
    run([PY, "scripts/postprocess_run.py", "--pending"], RUNS_DIR / "_logs" / "postprocess.log")


def training_pids(name: str) -> list[str]:
    """PIDs of train.py processes already training `name` (e.g. orphaned when a previous queue was killed)."""
    script = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
              f"Where-Object {{ $_.CommandLine -match 'scripts/train.py {name}( |$)' }} | "
              "ForEach-Object { $_.ProcessId }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True).stdout
    return [p.strip() for p in out.splitlines() if p.strip()]


def write_aliases(steps: list[tuple[str, str, str | None]]) -> None:
    """Map every experiment in experiments.yaml that duplicates a queued run onto that run."""
    queued = {signature(n): n for n, action, _ in steps if action != "alias"}
    remote = yaml.safe_load((CONFIGS_DIR / "queue.yaml").read_text(encoding="utf-8")).get("colab") or []
    queued.update({signature(n): n for n in remote if signature(n) not in queued})
    aliases = {n: of for n, action, of in steps if action == "alias"}
    for name, entry in load_experiments()[1].items():
        if name in queued.values() or any(k.startswith(("sahi", "wbf")) for k in entry.get("overrides", {})):
            continue
        if (of := queued.get(signature(name))) is not None:
            aliases[name] = of
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "run_aliases.json").write_text(json.dumps(aliases, indent=2), encoding="utf-8")


def finish(name: str, hours: float | None = None) -> None:
    (RUNS_DIR / name / ".done").write_text(f"{datetime.now().isoformat()}\n", encoding="utf-8")
    log(f"finished {name}" + (f" in {hours:.2f} h" if hours is not None else " (completed earlier)"))
    post_process_pending()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", action="store_true", help="Print the plan and exit")
    args = parser.parse_args()

    steps = plan()
    write_aliases(steps)
    if args.plan:
        for name, action, of in steps:
            print(f"  {action:8s} {name}" + (f"  (same settings as {of})" if of else ""))
        print(f"aliases -> {RESULTS_DIR / 'run_aliases.json'}")
        return

    log(f"queue started: {sum(a in ('train', 'resume', 'finalize') for _, a, _ in steps)} run(s) to do")
    failures, last_progress = 0, -1
    while True:
        # Re-plan each time so queue.yaml / experiments.yaml edits take effect between runs.
        todo = [(n, a) for n, a, _ in plan() if a in ("finalize", "train", "resume")]
        todo = [(n, a) for n, a in todo if not (RUNS_DIR / n / ".failed").exists()]
        if not todo:
            break
        name, action = todo[0]
        run_dir = RUNS_DIR / name
        if action == "finalize":
            finish(name)
            continue
        if pids := training_pids(name):
            # Adopt instead of starting a duplicate; once it exits, re-planning finalizes or resumes it.
            log(f"adopting {name}: already training as PID(s) {', '.join(pids)}; waiting for it to finish")
            while training_pids(name):
                time.sleep(POLL_S)
            log(f"adopted {name} exited at epoch {epochs_done(run_dir)}")
            continue
        if action == "train" and run_dir.exists():
            # Leftover from a crash before the first checkpoint: move aside so Ultralytics reuses the name.
            stale = run_dir.with_name(f"{name}_stale_{datetime.now():%Y%m%d_%H%M%S}")
            shutil.move(run_dir, stale)
            log(f"moved incomplete {name} (no checkpoint) to {stale.name}")

        wait_for_room()
        post_process_pending()  # backfill steps added since earlier runs finished, while the GPU is idle
        log(f"{'resuming' if action == 'resume' else 'starting'} {name}")
        start = time.perf_counter()
        cmd = [PY, "scripts/train.py", name] + (["--resume"] if action == "resume" else [])
        # Outside run_dir on purpose: if run_dir already exists, Ultralytics trains into "<name>-2" instead.
        train_log = RUNS_DIR / "_logs" / f"{name}.log"
        code = run_training(cmd, train_log)
        hours = (time.perf_counter() - start) / 3600
        if code == PAUSED:
            log(f"paused {name} at epoch {epochs_done(run_dir)} after {hours:.2f} h; will resume when there is room")
            continue
        if code != 0:
            progress = epochs_done(run_dir)
            # A crash after real progress (e.g. CUDA OOM when another job grabbed VRAM) just resumes; only
            # failures that make no epoch progress count towards parking the run.
            failures = 1 if progress > last_progress else failures + 1
            last_progress = progress
            used, users = gpu_state()
            log(f"FAILED {name} (exit {code}) after {hours:.2f} h at epoch {progress}; "
                f"GPU now {used} MiB, other PID(s): {', '.join(users) or 'none'}")
            log_tail(train_log)
            if not (run_dir / "weights" / "last.pt").exists() or failures >= MAX_STALLED_FAILURES:
                # Nothing to resume from, or repeated failures: park it so the rest of the queue proceeds.
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / ".failed").write_text(f"exit {code}\n", encoding="utf-8")
                log(f"parked {name}; see runs/_logs/{name}.log, delete runs/{name}/.failed to retry it")
                failures, last_progress = 0, -1
            else:
                time.sleep(POLL_S)  # let whatever caused it (e.g. a memory spike) settle before retrying
            continue
        failures, last_progress = 0, -1
        finish(name, hours)

    log("queue empty: all runs done (or parked as .failed)")


if __name__ == "__main__":
    main()
