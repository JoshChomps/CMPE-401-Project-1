# CMPE 401 — Project 1: VisDrone Object Detection with YOLO

Object detection experiments on the VisDrone dataset using Ultralytics YOLO models (`YOLOv11`, `YOLOv26`, and `YOLOv8`), set up so runs, configs, evaluation scripts, and result artifacts are tracked cleanly in one place rather than scattered across notebooks [cite: 1, 8].

## What This Covers

- **Baselines (`Part I`)**: `YOLOv11n` and `YOLOv26n` trained at `640` input resolution with loss curves, `mAP`, precision, and recall logged under `results/` [cite: 1].
- **Loss & Fitting Analysis (`Part II`)**: Training vs. validation loss behavior across epochs, checking convergence, overfitting, and underfitting against dataset scale and model capacity [cite: 1].
- **Controlled Experiments (`Part III`)**: Systematic runs varying model scale (`n`, `s`, `m`), input resolution (`640` vs. `960`), and training settings [cite: 1].
- **Iterative Improvements (`Part IV`)**: Stepwise modifications tested against baselines (such as resolution scaling, optimizer choice like `MuSGD`, and small-object / `P2` head work) with quantitative tables and latency/accuracy trade-offs [cite: 1].
- **Multi-Version Comparison & Challenge Audit (`Part V` & Bonus)**: Cross-version comparisons (`YOLOv11`, `YOLOv26`, `YOLOv8`), `val` vs. `test-dev` checks, bootstrap confidence intervals, speed benchmarks, and challenge-set audit artifacts [cite: 1].

## Repo Layout

- `configs/` — Experiment and dataset configuration files [cite: 1]
- `src/visdrone_yolo/` — Core training, evaluation, and data/utility modules [cite: 1]
- `scripts/` — CLI entry points for training (`train.py`), evaluation (`evaluate.py`, `predict_eval.py`, `ensemble_eval.py`), benchmarking (`benchmark_speed.py`, `bootstrap_ci.py`), dataset checks (`audit_dataset.py`), run summaries (`analyze_runs.py`, `plot_summary.py`), and qualitative figures (`qualitative.py`) [cite: 1]
- `results/` — Run directories, `experiments_table.md`, `speed_benchmark.md`, `dataset_audit.json`, and summary plots [cite: 1]
- `docs/` — Project notes (`project_brief.md`, `experiment_plan.md`, `architecture_and_pipeline.md`) [cite: 1]
- `colab/` — Colab helpers/notebooks [cite: 1]

## Running Things

Dependencies are managed with `pyproject.toml` / `uv.lock` [cite: 1]:

```bash
uv sync
```

Typical workflows from the repo root:

```bash
# Audit dataset structure/labels
uv run python scripts/audit_dataset.py

# Train a model from a config
uv run python scripts/train.py --help

# Evaluate a trained run / generate summaries
uv run python scripts/evaluate.py --help
uv run python scripts/analyze_runs.py
uv run python scripts/benchmark_speed.py
```

## Results & Notes

See [results/experiments_table.md](results/experiments_table.md) and [results/speed_benchmark.md](results/speed_benchmark.md) for tabular metrics and inference timing, and `results/<run_name>/` for per-run logs, curves, and outputs [cite: 1].

### Notes That Still Need Your Own Words

> TODO (Josh): Fill in or adjust the sections below in your own voice before final submission:
> 1. **Loss Curves, Overfitting / Underfitting & Capacity vs. Dataset Size:** How training vs. validation loss behaved on VisDrone small/dense objects, and how `n`/`s`/`m` capacity and `640` vs. `960` resolution interacted with dataset size and under/overfitting [cite: 1].
> 2. **Iterative Improvement Justifications:** Why each specific change (resolution, scale, `MuSGD`, `P2`/small-object head, or model comparison) was chosen, what moved vs. didn't, and any trade-offs you want to highlight [cite: 1].
