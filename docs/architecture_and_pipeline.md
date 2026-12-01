# Architecture and Pipeline

## 1. End-to-End Experimental Pipeline

```mermaid
flowchart LR
    A["VisDrone2019-DET Zip Archives"] --> B["scripts/download_resources.py"]
    B --> C["data/VisDrone/images & labels + raw_annotations"]
    C --> D["scripts/audit_dataset.py"]
    D --> E["results/dataset_audit.json"]
    C --> F["Training Runner (configs/experiments.yaml)"]
    W["weights/ (yolo26*, yolo11*, yolov8*)"] --> F
    F --> G["runs/ Checkpoints & results.csv"]
    G --> H["Evaluation & Stratification (test-dev + val)"]
    G --> I["SAHI / WBF Inference (test-challenge)"]
    H --> J["results/ Tables, Plots & Bootstrap CIs"]
    I --> J
```

## 2. Compute & Hardware Budget

| Resource | Specification | Training Implications |
| --- | --- | --- |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM) | Enable `amp: true` (FP16 mixed precision). Use `batch=16` at `640` (`n`), `batch=8` (`s`), `batch=4` at `960` (`s`), `batch=2` at `1280` (`s`), or gradient accumulation (`nbs=64`) to keep effective batch size consistent. |
| **CPU** | 12th Gen Intel Core i7-12650H (10 cores / 16 threads) | Set `workers=4` on Windows to avoid dataloader shared-memory bottlenecks while keeping CPU utilization healthy. |
| **System RAM** | 15.7 GiB | Keep `cache=False` (or `cache="disk"` for fast NVMe) to prevent RAM exhaustion during 6,471-image training runs. |

## 3. Model Family Comparison: YOLO26 vs. YOLO11 vs. YOLOv8

| Feature | YOLOv8 | YOLO11 | YOLO26 |
| --- | --- | --- | --- |
| **Backbone / Neck Blocks** | C2f + SPPF | C3k2 + SPPF + C2PSA (spatial attention) | Streamlined edge-optimized backbone/neck |
| **Detection Head** | Decoupled + DFL (16 bins) | Decoupled + DFL (16 bins) | **DFL removed**; native **NMS-free dual-head** (one-to-many + one-to-one) |
| **Post-Processing** | Requires NMS | Requires NMS | **Native end-to-end (NMS-free)**, eliminating dense-crowd NMS suppression sensitivity |
| **Small-Object Enhancements** | Standard FPN+PAN (P3–P5) | C2PSA spatial attention helps small cues | **ProgLoss + STAL** (Small-Target-Aware Label Assignment) tailored for tiny objects |
| **Default Optimizer** | SGD / AdamW | SGD / AdamW | **MuSGD** (SGD + Muon-inspired momentum orthogonalization for smoother loss convergence) |

### Why This Matters for VisDrone2019-DET

1. **Dense crowds (`pedestrian`, `people`, `car`, `motor`):** Standard NMS struggles when dozens of small bounding boxes overlap in congested intersections. YOLO26's one-to-one NMS-free head directly addresses this failure mode—making a head-to-head dense-scene recall comparison against YOLO11/YOLOv8 scientifically meaningful.
2. **Ultra-small targets:** Even with STAL, standard YOLO detection strides (`P3=8`, `P4=16`, `P5=32`) downsample a `16×16` px pedestrian to `2×2` cells at P3. Adding a stride-4 **P2 head** preserves fine spatial detail for small-object detection.
