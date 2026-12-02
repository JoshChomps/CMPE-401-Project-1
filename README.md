# VisDrone2019-DET Object Detection & Comparative YOLO Study

**CMPE 401 Instructor-Defined Project 1** — Design, optimization, and comparative evaluation of modern YOLO architectures (**YOLO26**, **YOLO11**, and **YOLOv8**) on the **VisDrone2019-DET** aerial small-object benchmark.

## Repository Layout

```text
.
├── configs/
│   ├── visdrone.yaml         # Ultralytics dataset configuration (local data/VisDrone)
│   └── experiments.yaml      # Declarative matrix for Parts I–V experiments
├── docs/
│   ├── README.md             # Documentation index
│   ├── project_brief.md      # Course requirements & dataset specification
│   ├── architecture_and_pipeline.md
│   └── experiment_plan.md    # Ablations, improvement cycles, & verification plan
├── results/                  # Tracked summary JSON/CSV metrics and report plots
├── scripts/
│   ├── download_resources.py # Pulls VisDrone2019-DET splits & YOLO weights
│   ├── audit_dataset.py      # Validates labels & computes scale/class/density stats
│   ├── train.py              # Trains a named experiment from configs/experiments.yaml
│   ├── analyze_runs.py       # Train-vs-val loss curves, metric curves, fitting diagnosis, tables
│   ├── evaluate.py           # val / test-dev metrics, per-class AP, size, speed, confusion matrix
│   ├── run_queue.py          # unattended, GPU-aware training queue (configs/queue.yaml)
│   ├── predict_eval.py       # full / tiled+WBF / TTA / NMS-free inference, COCO scoring, challenge export
│   ├── qualitative.py        # side-by-side TP/FP/missed panels and error breakdown
│   └── bootstrap_ci.py       # paired image-level bootstrap CIs for AP and AP differences
├── src/visdrone_yolo/        # Shared paths + experiment resolution (defaults, `base` chains, overrides)
├── data/                     # (gitignored) VisDrone images, YOLO labels, raw annotations
├── weights/                  # (gitignored) Pretrained YOLO checkpoints
├── runs/                     # (gitignored) Ultralytics training checkpoints & logs
└── pyproject.toml            # uv project manifest (Python 3.12 + PyTorch CUDA 12.8)
```

## Hardware Target

- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)
- **CPU:** Intel Core i7-12650H (16 logical processors)
- **RAM:** 16 GB

## Setup

### 1. Create the CUDA Python Environment (`uv`)

```powershell
uv sync
```

Verify CUDA availability:

```powershell
.venv\Scripts\python.exe -c "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), ultralytics.__version__)"
```

### 2. Pull Datasets & Pretrained Weights

```powershell
.venv\Scripts\python.exe scripts/download_resources.py
```

This downloads all four **VisDrone2019-DET** splits (`train`, `val`, `test-dev`, and `test-challenge`) into `data/VisDrone/`, preserves original annotations under `data/VisDrone/raw_annotations/` for occlusion/truncation analysis, converts labeled splits to YOLO format, and downloads starter checkpoints (`yolo26n.pt`, `yolo26s.pt`, `yolo26m.pt`, `yolo11n.pt`, `yolo11s.pt`, `yolov8n.pt`) into `weights/`.

### 3. Audit Dataset Integrity & Statistics

```powershell
.venv\Scripts\python.exe scripts/audit_dataset.py
```

Outputs a full integrity and distribution report to `results/dataset_audit.json`.

### 4. Train, Analyze, Evaluate

```powershell
.venv\Scripts\python.exe scripts/train.py --list                          # all experiment names
.venv\Scripts\python.exe scripts/train.py baseline_yolo26n_640 --dry-run  # print resolved settings
.venv\Scripts\python.exe scripts/train.py baseline_yolo26n_640 --smoke    # 1 epoch on 5% of train (pipeline check)
.venv\Scripts\python.exe scripts/train.py baseline_yolo26n_640            # full run -> runs/baseline_yolo26n_640/
.venv\Scripts\python.exe scripts/train.py baseline_yolo26n_640 --resume   # continue an interrupted run
```

```powershell
.venv\Scripts\python.exe scripts/analyze_runs.py baseline_yolo26n_640 baseline_yolo11n_640 --table results/part1_baselines.md
.venv\Scripts\python.exe scripts/evaluate.py baseline_yolo26n_640 --split val
```

`analyze_runs.py` writes `results/<run>/loss_curves.png`, `metric_curves.png` and `summary.json` (best/final metrics plus an automatic convergence / over- / underfitting diagnosis). `evaluate.py` writes `results/<run>/eval_<split>.json` and the normalized confusion matrix. Select models on `val`; run `--split test` (test-dev) only on final models.

> Train one experiment at a time and only when the GPU is otherwise idle: with 8 GB VRAM, a second CUDA job pushes training into shared system memory and slows it by more than an order of magnitude.

### 5. Inference Modes, Small-Object Metrics, and Qualitative Review

```powershell
.venv\Scripts\python.exe scripts/predict_eval.py baseline_yolo26n_640 --split val                        # full image
.venv\Scripts\python.exe scripts/predict_eval.py baseline_yolo26n_640 --split val --nms-free             # YOLO26 one-to-one head
.venv\Scripts\python.exe scripts/predict_eval.py baseline_yolo26n_640 --split val --tiled 640 --merge wbf
.venv\Scripts\python.exe scripts/qualitative.py --name nms_vs_tiled --preds baseline_yolo26n_640:full baseline_yolo26n_640:tiled640_o25_nms
```

`predict_eval.py` scores any inference mode COCO-style (AP, AP50/75, AP by object size, per-class AP) under two protocols: all boxes, and the official VisDrone one that drops boxes lying mostly inside annotated ignored regions. Use `--device cpu` while the GPU is training. `--export` writes the challenge-format `.txt` files plus a zip. `qualitative.py` reads the saved predictions and writes `results/qualitative/<name>/`: comparison panels (true positives, false positives, missed objects, with a zoom on the densest window) and `breakdown.md`, which reports recall by object size, occlusion and class, and false positives split into class confusion, localisation, duplicate and background.

Is a difference real? `bootstrap_ci.py` resamples images (1,000 paired replicates) and reports 95% intervals for AP, AP50 and AP_small, plus the difference from a reference set:

```powershell
.venv\Scripts\python.exe scripts/bootstrap_ci.py --name full_vs_tiled --preds baseline_yolo26n_640:full_nmsfree_nms70 baseline_yolo26n_640:tiled640_o25_nms_nmsfree
```

### 6. Unattended Queue

```powershell
.venv\Scripts\python.exe scripts/run_queue.py --plan   # what will train / is done / is aliased
.venv\Scripts\python.exe scripts/run_queue.py          # run it (stop and restart any time)
```

[`configs/queue.yaml`](configs/queue.yaml) lists the experiments in priority order. Before each run the queue waits until other jobs leave room: under 2 GB of VRAM in use and at least 5 GB of free RAM. During a run, a watchdog stops training if VRAM and RAM both stay nearly exhausted for 10 minutes, then resumes it from the last finished epoch once there is room again, so other projects on the same laptop take priority instead of both jobs stalling in swap. Interrupted runs resume from `last.pt`. Each finished run gets the Part I/II analysis, val metrics, and full-image and tiled COCO evaluation, and `results/experiments_table.md` is rebuilt. Experiments with identical resolved settings train once; `results/run_aliases.json` maps the duplicates (e.g. `cmp_yolo26n_640 -> baseline_yolo26n_640`). Progress is logged to `runs/queue.log` and each run's output to `runs/_logs/<name>.log`. A run that fails before its first checkpoint is parked with `runs/<name>/.failed`; delete that file to retry it.

## Documentation

See [docs/README.md](docs/README.md) for the complete documentation index:

- [Project Brief](docs/project_brief.md)
- [Architecture & Pipeline](docs/architecture_and_pipeline.md)
- [Experiment Plan](docs/experiment_plan.md)
