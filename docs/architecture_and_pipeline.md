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
    G --> H["Evaluation & Stratification (val + test-dev)"]
    G --> I["Tiled Inference & WBF Ensemble (val / test-dev / test-challenge)"]
    H --> J["results/ Tables, Plots & Bootstrap CIs"]
    I --> J
```

## 2. Compute & Hardware Budget

| Resource | Specification | Training Implications |
| --- | --- | --- |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM) | Enable `amp: true` (FP16 mixed precision). Use `batch=16` at `640` (`n`), `batch=8` (`s`), `batch=4` at `960` (`s`), `batch=2` at `1280` (`s`), or gradient accumulation (`nbs=64`) to keep effective batch size consistent. |
| **CPU** | 12th Gen Intel Core i7-12650H (10 cores / 16 threads) | Set `workers=2` on Windows (`+4` val workers) to avoid dataloader shared-memory and 16 GB RAM exhaustion during training. |
| **System RAM** | 15.7 GiB | Keep `cache=False` (or `cache="disk"` for fast NVMe) to prevent RAM exhaustion during 6,471-image training runs. |

## 3. Model Family Comparison: YOLO26 vs. YOLO11 vs. YOLOv8

| Feature | YOLOv8 | YOLO11 | YOLO26 |
| --- | --- | --- | --- |
| **Backbone / Neck Blocks** | C2f + SPPF | C3k2 + SPPF + C2PSA (spatial attention) | Streamlined edge-optimized backbone/neck |
| **Detection Head** | Decoupled + DFL (16 bins) | Decoupled + DFL (16 bins) | **DFL removed**; native **NMS-free dual-head** (one-to-many + one-to-one) |
| **Post-Processing** | Requires NMS | Requires NMS | **Native end-to-end (NMS-free)**, eliminating dense-crowd NMS suppression sensitivity |
| **Small-Object Enhancements** | Standard FPN+PAN (P3–P5) | C2PSA spatial attention helps small cues | **ProgLoss + STAL** (Small-Target-Aware Label Assignment) tailored for tiny objects |
| **Optimizer** | Any | Any | Introduced **MuSGD** (SGD + Muon-inspired momentum orthogonalization). In Ultralytics 8.4, `optimizer=auto` picks AdamW under 10k iterations and MuSGD above for all three families. Every run in this study pins SGD; MuSGD is tested as an ablation. |

### Why This Matters for VisDrone2019-DET

1. **Dense crowds (`pedestrian`, `people`, `car`, `motor`):** Standard NMS struggles when dozens of small bounding boxes overlap in congested intersections. YOLO26's one-to-one NMS-free head was designed for this failure mode, which makes a dense-scene recall comparison against YOLO11/YOLOv8 meaningful.
   - *Measured on our YOLO26n baseline (val):* with the same multi-label protocol on both sides, the NMS-free head scores slightly *lower* COCO AP than the one-to-many head + NMS (0.171 vs 0.175; the same order holds for every YOLO26 model we trained). It reaches more objects (AR@1000 0.368 vs 0.342) but ranks them less well. At each mode's best-F1 operating point its recall in dense frames (>100 objects) is also *lower* than the NMS path (0.398 vs 0.412): it leaves duplicate boxes in crowds (2,244 vs 246) and sometimes covers adjacent objects with one box. A light NMS (IoU 0.7) on its output halves the duplicates. Its real advantage is post-processing latency (1.3 vs 3.4 ms in the single-session RTX 4060 benchmark). An earlier comparison against single-label NMS (0.171 vs 0.158) had credited the head with a gain that came from the NMS protocol. See the README's Part III and Pipeline Audit, and `results/qualitative/yolo26n_nms_vs_nmsfree/`.
2. **Ultra-small targets:** Even with STAL, standard YOLO detection strides (`P3=8`, `P4=16`, `P5=32`) downsample a `16×16` px pedestrian to `2×2` cells at P3. Adding a stride-4 **P2 head** preserves fine spatial detail for small-object detection.
