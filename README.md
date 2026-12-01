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
│   └── audit_dataset.py      # Validates labels & computes scale/class/density stats
├── src/visdrone_yolo/        # Shared package utilities and path definitions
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

This downloads all four **VisDrone2019-DET** splits (`train`, `val`, `test-dev`, and `test-challenge`) into `data/VisDrone/`, preserves original annotations under `data/VisDrone/raw_annotations/` for occlusion/truncation analysis, converts labeled splits to YOLO format, and downloads starter checkpoints (`yolo26n.pt`, `yolo26s.pt`, `yolo11n.pt`, `yolo11s.pt`, `yolov8n.pt`) into `weights/`.

### 3. Audit Dataset Integrity & Statistics

```powershell
.venv\Scripts\python.exe scripts/audit_dataset.py
```

Outputs a full integrity and distribution report to `results/dataset_audit.json`.

## Documentation

See [docs/README.md](docs/README.md) for the complete documentation index:

- [Project Brief](docs/project_brief.md)
- [Architecture & Pipeline](docs/architecture_and_pipeline.md)
- [Experiment Plan](docs/experiment_plan.md)
