"""Canonical workspace paths for datasets, weights, runs, configs, and results."""

from pathlib import Path

ROOT_DIR: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = ROOT_DIR / "data" / "VisDrone"
WEIGHTS_DIR: Path = ROOT_DIR / "weights"
RUNS_DIR: Path = ROOT_DIR / "runs"
RESULTS_DIR: Path = ROOT_DIR / "results"
CONFIGS_DIR: Path = ROOT_DIR / "configs"


def ensure_workspace_dirs() -> None:
    """Create standard output and storage directories if they do not exist."""
    for path in (DATA_DIR, WEIGHTS_DIR, RUNS_DIR, RESULTS_DIR, CONFIGS_DIR):
        path.mkdir(parents=True, exist_ok=True)
