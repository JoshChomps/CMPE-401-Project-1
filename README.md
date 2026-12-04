# Aerial Small-Object Detection on VisDrone: YOLO26, YOLO11 & YOLOv8

**CMPE 401 — Instructor-defined Project 1**

A structured, reproducible study of modern YOLO detectors on **VisDrone2019-DET** (Task 1, object detection in
drone images): a baseline (Part I), loss-curve and fitting analysis (Part II), controlled experiments (Part III),
theory-driven improvement cycles (Part IV), and a multi-version comparison (Part V).

**Headline result.** VisDrone is dominated by tiny objects: 60% of training boxes are under 32×32 px in the original
frames, and the 640 px baseline finds only 20% of objects under 16 px. Our tiled inference (640 px slices at native
resolution, 25% overlap, plus a full-frame pass) raises the YOLO26n baseline from **COCO AP 0.173 to 0.226** on val,
and AP on small objects from 0.092 to 0.147, with no retraining. Under the official VisDrone protocol the gain is
**+0.055 AP, 95% CI [+0.050, +0.060]** (paired image-level bootstrap, 1,000 replicates). Every number below is
measured on `val`; `test-dev` stays untouched until the final models are chosen.

## Repository Layout

```text
.
├── configs/
│   ├── visdrone.yaml          # Ultralytics dataset configuration (local data/VisDrone)
│   ├── experiments.yaml       # Every experiment: defaults, base chains, overrides (Parts I-V)
│   └── queue.yaml             # Training order for the unattended queue
├── docs/                      # Brief, architecture & pipeline, experiment plan
├── results/
│   ├── <run>/                 # Per run: loss/metric curves, summary + diagnosis, val metrics, COCO evals
│   ├── qualitative/           # Side-by-side TP/FP/missed panels and error breakdowns
│   ├── bootstrap/             # Paired bootstrap confidence intervals
│   ├── experiments_table.md   # Running table of finished runs
│   └── dataset_audit.json     # Label integrity, class balance, scale, density, occlusion
├── scripts/
│   ├── download_resources.py  # VisDrone splits (YOLO labels + raw annotations) and YOLO weights
│   ├── audit_dataset.py       # Dataset integrity and statistics
│   ├── train.py               # Train a named experiment
│   ├── run_queue.py           # Unattended, resource-aware training queue
│   ├── analyze_runs.py        # Train-vs-val loss curves, fitting diagnosis, comparison tables
│   ├── evaluate.py            # Ultralytics val/test-dev metrics, per-class AP, size, speed, confusion matrix
│   ├── predict_eval.py        # Full / tiled / TTA / NMS-free inference, COCO scoring, challenge export
│   ├── qualitative.py         # Comparison panels; recall by size, occlusion, density, class; FP causes
│   └── bootstrap_ci.py        # Paired image-level bootstrap CIs for AP and AP differences
├── src/visdrone_yolo/         # Paths, experiment resolution, COCO evaluation, tiled inference
├── pyproject.toml             # uv project (Python 3.12, PyTorch CUDA 12.8, Ultralytics)
└── README.md
```

## Quickstart Setup

### 1. Environment (Python 3.12 + CUDA)

```powershell
uv sync
```

```powershell
.venv\Scripts\python.exe -c "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"
```

Tested on an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), i7-12650H, 16 GB RAM, `torch 2.11.0+cu128`,
`ultralytics 8.4.224`.

### 2. Data, weights and audit

```powershell
.venv\Scripts\python.exe scripts/download_resources.py
```

```powershell
.venv\Scripts\python.exe scripts/audit_dataset.py
```

All four splits go to `data/VisDrone/`. Labelled splits are converted to YOLO format, and the raw annotations
(occlusion, truncation, ignored regions) are kept for the official-protocol evaluation.

### 3. Train and evaluate

```powershell
.venv\Scripts\python.exe scripts/run_queue.py --plan
```

```powershell
.venv\Scripts\python.exe scripts/run_queue.py
```

The queue trains [`configs/queue.yaml`](configs/queue.yaml) in order and is safe to stop and restart. It waits
until other jobs leave room (under 2 GB of VRAM in use and at least 2 GB of free RAM). If another job exhausts
both mid-run, it stops training and later resumes from the last finished epoch. Every finished run gets its
loss analysis, Ultralytics val metrics, and full-image and tiled COCO evaluation. Experiments with identical
settings train once ([`results/run_aliases.json`](results/run_aliases.json)). Individual steps:

```powershell
.venv\Scripts\python.exe scripts/train.py baseline_yolo26n_640
```

```powershell
.venv\Scripts\python.exe scripts/predict_eval.py baseline_yolo26n_640 --split val --nms-free --tiled 640
```

```powershell
.venv\Scripts\python.exe scripts/qualitative.py --name full_vs_tiled --preds baseline_yolo26n_640:full_nmsfree_nms70 baseline_yolo26n_640:tiled640_o25_nms_nmsfree
```

```powershell
.venv\Scripts\python.exe scripts/bootstrap_ci.py --name full_vs_tiled --preds baseline_yolo26n_640:full_nmsfree_nms70 baseline_yolo26n_640:tiled640_o25_nms_nmsfree
```

## Project Checklist

- [x] Data pipeline: download, YOLO conversion, raw annotations kept, integrity audit (0 invalid rows)
- [x] **Part I:** YOLO26n baseline (+ YOLO11n reference baseline), 50 epochs at 640 px
- [x] **Part II:** Train-vs-val loss analysis and fitting diagnosis for both baselines
- [x] **Part III, round 1:** Controlled inference-time experiments on YOLO26n (NMS vs. NMS-free head vs. hybrid)
- [x] **Part III, round 2 (started):** Optimizer (SGD vs. MuSGD) done; model scale and resolution queued, plus a seed-noise control
- [x] **Part IV, cycle 1:** Tiled (slicing-aided) inference, with bootstrap confidence intervals
- [ ] **Part IV, cycle 2:** Stride-4 P2 head vs. a matched control (same partial weight transfer) — queued
- [x] **Part V:** YOLO26n vs. YOLO11n vs. YOLOv8n: accuracy with bootstrap CIs, GPU latency, size, confusion matrices
- [ ] **Part V extension:** `s`-scale comparison (YOLO26s vs. YOLO11s) — queued
- [ ] **Competition:** `test-challenge` submission (VisDrone-format export implemented in `predict_eval.py --export`)

---

## Dataset

VisDrone2019-DET, 10 classes. Raw categories 0 (ignored region) and 11 (others) and `score = 0` boxes are
excluded from the labels; ignored regions are kept for evaluation. Full audit:
[`results/dataset_audit.json`](results/dataset_audit.json).

| Split | Images | Boxes | Objects/img (mean / max) | < 32² px | < 16² px |
| :--- | ---: | ---: | :---: | :---: | :---: |
| train | 6,471 | 343,204 | 53.0 / 902 | 60.5% | 26.0% |
| val | 548 | 38,759 | 70.7 / 317 | 68.6% | 30.8% |
| test-dev | 1,610 | 75,102 | 46.6 / 461 | 67.7% | 36.4% |
| test-challenge | 1,580 | (unlabelled) | — | — | — |

Class balance is extreme: `car` is 42% of training boxes, `awning-tricycle` 0.9%.

---

## Part I — Baseline Model

YOLO26n (COCO-pretrained), 640 px, 50 epochs, batch 16, SGD `lr0=0.01`, seed 42, default Ultralytics augmentation
(mosaic off for the last 10 epochs). YOLO11n uses the identical recipe as a reference.

| Model | Params | GFLOPs | Train time | Precision | Recall | mAP50 | mAP50-95 | COCO AP | AP small |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO26n** | 2.54 M | 6.1 | 3.66 h | 0.430 | 0.336 | 0.321 | 0.176 | 0.171 | 0.091 |
| YOLO11n | 2.61 M | 6.6 | 3.06 h | 0.441 | 0.335 | 0.324 | 0.181 | 0.166 | 0.081 |

*Precision to mAP50-95: Ultralytics `val` (best checkpoint). COCO AP / AP small: our COCO-style evaluator
(`faster-coco-eval`, max 1,000 detections, AP small = objects under 32² px), with YOLO26n on its NMS-free head.
The two scorers interpolate precision differently, so compare within a column.*

Per-class AP50-95 (YOLO26n, val): car 0.480 · bus 0.270 · van 0.238 · truck 0.177 · pedestrian 0.148 ·
motor 0.146 · tricycle 0.107 · people 0.091 · awning-tricycle 0.070 · bicycle 0.032. The weakest classes are the
smallest (people, bicycle) and the rarest (awning-tricycle, tricycle).

- Curves: [loss](results/baseline_yolo26n_640/loss_curves.png) · [metrics](results/baseline_yolo26n_640/metric_curves.png) · [confusion matrix](results/baseline_yolo26n_640/eval_val_confusion_matrix_normalized.png) · Metrics: [`eval_val.json`](results/baseline_yolo26n_640/eval_val.json), [`summary.json`](results/baseline_yolo26n_640/summary.json)

---

## Part II — Loss Curve and Fitting Analysis

![YOLO26n train vs val loss](results/baseline_yolo26n_640/loss_curves.png)

**Convergence.** All loss components fall smoothly. Total training loss goes from 5.33 to 3.35 and validation
loss from 4.52 to 3.47. mAP50-95 climbs quickly and then flattens (0.134 at epoch 10, 0.166 at 30, 0.175 at 50).

**The mosaic step.** Training loss sits *above* validation loss for the first 40 epochs and drops below it when
mosaic augmentation switches off (dotted line). Training batches are 4-image mosaics with random scaling, so they
are harder than the clean validation images. Training and validation losses are therefore not directly
comparable, and the absolute gap is biased. What diagnoses fitting is the trend.

**Overfitting: none.** Validation loss reaches its minimum in the *final* epoch for both baselines and never
rises, and the train/val gap after epoch 40 stays small (0.12 for YOLO26n, 0.15 for YOLO11n). This follows from
**dataset size relative to model capacity**: 6,471 images is modest, but they hold 343,204 labelled instances,
about 135 for every thousand parameters of a 2.5 M-parameter `n` model. Strong augmentation further enlarges the
effective dataset, and a nano model cannot memorise that much instance-level variety in 50 epochs.

**Underfitting: yes, from resolution and capacity.** Both models plateau at a low level (mAP50-95 0.18), recall
is 0.34, and recall falls steeply with object size: **0.87 for objects over 96 px, 0.20 for objects under 16 px**
(official protocol, best-F1 operating point). The cause is input resolution. VisDrone frames are 1,360–2,000 px
wide, so at 640 px a 16 px pedestrian shrinks to 5–7 px, smaller than one cell of the stride-8 P3 feature map.
The rare classes add a second, data-limited form of underfitting: `awning-tricycle` (0.9% of boxes) scores 0.07
AP. YOLO11n's mAP was still rising at epoch 50 (+0.006 over the last 10 epochs), so it is also slightly short of
convergence. These diagnoses motivate the Part III axes (model scale, input resolution) and the Part IV cycles
(tiling, a P2 head).

---

## Part III — Structured Experimental Design

### Round 1 (complete): post-processing for YOLO26n's dual head

**Setting.** YOLO26 has two detection heads: an NMS-free one-to-one head and a one-to-many head that needs NMS.
In Ultralytics 8.4 the default (`nms=None`) runs the NMS path; `nms=False` selects the NMS-free head. Only the
post-processing changes; the weights (YOLO26n baseline) and data (all 548 val images) are fixed.

| Variant | COCO AP | AP50 | AP small | AR@1000 | ΔAP vs NMS [95% CI] | Best-F1 | Duplicate FPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| One-to-many head + NMS (Ultralytics default) | 0.158 | 0.288 | 0.080 | 0.241 | — | **0.538** | **246** |
| NMS-free one-to-one head | 0.171 | 0.313 | 0.091 | **0.368** | +0.014 [+0.011, +0.017] | 0.517 | 2,244 |
| NMS-free head + class-wise NMS at IoU 0.7 | **0.173** | **0.322** | **0.092** | 0.355 | +0.016 [+0.013, +0.019] | 0.529 | 1,031 |

**Analysis.** The NMS-free head ranks detections better across all confidence levels: AP rises by +0.014 and
recall at 1,000 detections by +0.13, because NMS suppresses true neighbours in crowds. At a single deployment
threshold the ranking flips. The one-to-one head leaves duplicate boxes in crowded scenes (9× more than NMS) and
sometimes covers two adjacent objects with one box (see the bus/truck panel below), so plain NMS has the best
F1. Its recall in dense frames (over 100 objects) is *not* higher than the NMS path (0.398 vs 0.412), contrary
to the intuition that an NMS-free head is the answer to crowds. A light NMS on top of the NMS-free head keeps the
AP gain and halves the duplicates. **Conclusion:** for COCO-style AP (the competition metric) use the NMS-free
head with light NMS; for a fixed-threshold deployment, the default NMS path is slightly better.

### Round 2 (in progress): training ablations

One variable per comparison, everything else fixed ([`configs/experiments.yaml`](configs/experiments.yaml)):

| Axis | Settings | Status |
| :--- | :--- | :--- |
| Optimizer | SGD vs. MuSGD (YOLO26n, 640) | done: MuSGD 0.180 vs. 0.176 mAP50-95, COCO AP 0.176 vs. 0.171 (single seed; see noise control) |
| Training noise | YOLO26n baseline, seed 42 vs. seed 1 | queued: the noise floor every single-seed difference is judged against |
| Model scale | YOLO26 n / s / m at 640 | n done; s training; m queued |
| Input resolution | YOLO26s at 640 / 960 | queued |

Pruned on purpose: augmentation, LR-schedule and horizon variants (cosine vs. linear, `lr0` 0.005, 100 epochs) and
1280 px were dropped from the queue. They are single-seed ablations with small expected effects or a 13–14 h cost,
and Part II showed the bottleneck is resolution and capacity, not optimisation. They remain defined in
`configs/experiments.yaml`.

**Design corrections found while building the matrix** (each would have silently invalidated an experiment):
Ultralytics `copy_paste` only pastes instance *segments*, so on box-only VisDrone labels it is a no-op (replaced
by MixUp). `optimizer=auto` ignores `lr0` and switches between AdamW (`lr=0.000714`) and MuSGD by iteration
count, which would have confounded the LR and epoch ablations (every run now pins SGD). The default
`max_det=300` caps recall on images with up to 461 objects (raised to 1,000). Ultralytics' `.load()` transfers
weights by layer index and shape, so for the P2 model it copied 12 pretrained tensors into semantically different
layers whose sub-tensor shapes happened to agree (now replaced by an explicit, verified prefix transfer).

---

## Part IV — Iterative Model Improvement

### Cycle 1 (complete): slicing-aided tiled inference

**Baseline.** YOLO26n at 640 px, NMS-free head + NMS@0.7 (the best full-image mode from Part III): COCO AP 0.173.

**Experimental settings.** Same weights, same 548 val images, official ignored-region protocol for the CIs.

**Controlled modification.** Instead of downscaling a 1,360–2,000 px frame to 640 px, cut it into 640×640 tiles
at native resolution with 25% overlap, predict all tiles in one batch, and add one full-frame pass so large
objects that span tiles are still found whole. Tile boxes touching an interior tile border are dropped: the
overlap guarantees that the object appears whole in a neighbouring tile, while the clipped fragment would
survive IoU-based merging as a false positive. Boxes are merged per class with NMS.

**Evaluation.**

| Inference | COCO AP | AP50 | AP small | AP medium | AP large | Best-F1 | ms/img (FP16, end-to-end) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| Full image, 640 px | 0.173 | 0.322 | 0.092 | 0.262 | **0.433** | 0.529 | 20.0 |
| **Tiled 640 + full pass** | **0.226** | **0.402** | **0.147** | **0.315** | 0.418 | **0.598** | 44.3 |
| Δ [95% CI] (official protocol) | +0.055 [+0.050, +0.060] | +0.084 [+0.076, +0.091] | +0.060 [+0.055, +0.068] | | | | |

Recall at each mode's best-F1 operating point:

| Group | Full image | Tiled | Gain |
| :--- | :---: | :---: | :---: |
| Objects < 16 px | 0.196 | 0.319 | +0.123 |
| Objects 16–32 px | 0.440 | 0.526 | +0.086 |
| Objects 32–96 px | 0.702 | 0.748 | +0.046 |
| Objects ≥ 96 px | 0.865 | 0.870 | +0.005 |
| Dense frames (> 100 objects) | 0.402 | 0.493 | +0.091 |
| Sparse frames (< 30 objects) | 0.586 | 0.628 | +0.042 |
| Heavy occlusion | 0.226 | 0.276 | +0.050 |

**Analysis.** The gain is exactly where Part II located the deficit. It grows as objects get smaller and as
scenes get denser, and it vanishes for large objects (AP large drops slightly, because tiles cut large objects
and only the full-frame pass sees them whole). Precision also improves (0.636 → 0.676 at the best-F1 point), so
the extra recall is not bought with false positives. On the first 100 images we also compared merge methods:
Weighted Boxes Fusion scored 0.214 AP against 0.229 for NMS, because averaging boxes from views at different
scales blurs their coordinates and costs AP at strict IoU thresholds. YOLO11n and YOLOv8n gain about the same
(0.166 → 0.228 and 0.165 → 0.229), so the effect is a property of the data, not of one architecture.

**Conclusion.** Adopted. Tiling costs 2.2× the inference time (20 → 44 ms per image, 50 → 23 FPS on the RTX 4060)
for +0.055 AP. The natural next step is to train at a scale matched to the tiles, which cycle 2 (a stride-4 P2 head)
and the resolution ablation address.

![Full image vs tiled, densest val frame](results/qualitative/yolo26n_full_vs_tiled/panels/0000295_02400_d_0000033.jpg)

*Blue: true positive, orange: false positive, aqua: missed object, grey: ignored region. The lower row zooms on
the densest 400×400 px window.*

### Cycle 2 (queued): stride-4 P2 head

`iter_2_p2_small_object_head` (Ultralytics' `yolo26s-p2.yaml`) against `iter_2_p2_control` (`yolo26s.yaml`), both
at 640 px. The P2 architecture inserts layers, so only layers 0–16 (backbone and the shared top-down path) can carry
pretrained weights. Comparing it with a fully pretrained YOLO26s would test "P2 head + re-initialised neck". The
control therefore gets the identical transfer (layers 0–16, 290 weight tensors, checked inside the trainer) and
trains the rest from scratch, so the P2 head is the only difference.

A regularization cycle (`iter_1_regularization_control`) is deferred: Part II found no overfitting, so it would
target a problem the models do not have. It is re-enabled only if the larger models' curves show a widening gap.

---

## Part V — Multi-Version YOLO Comparison

Three generations at matched (nano) scale, identical recipe: 640 px, 50 epochs, batch 16, SGD `lr0=0.01`, seed 42,
same data and augmentation. YOLO26n is evaluated on its NMS-free head (Part III).

### Accuracy (val, 548 images)

| Model | mAP50-95 (Ultralytics) | COCO AP, full image | AP small, full | COCO AP, tiled | AP small, tiled | Converged? |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **YOLO26n** | 0.176 | **0.171** | **0.091** | 0.226 | 0.147 | yes (best epoch 48) |
| YOLO11n | 0.181 | 0.166 | 0.081 | 0.228 | 0.150 | still rising at epoch 50 |
| YOLOv8n | **0.182** | 0.165 | 0.083 | **0.229** | **0.150** | still rising at epoch 50 |

Paired bootstrap, official protocol, difference from YOLO26n ([`nano_models_full`](results/bootstrap/nano_models_full.md),
[`nano_models_tiled`](results/bootstrap/nano_models_tiled.md)):

| | ΔAP, full image [95% CI] | ΔAP small, full | ΔAP, tiled [95% CI] | ΔAP small, tiled |
| :--- | :---: | :---: | :---: | :---: |
| YOLO11n − YOLO26n | −0.006 [−0.010, −0.002] | −0.011 [−0.015, −0.007] | +0.001 [−0.003, +0.006] | +0.001 [−0.005, +0.006] |
| YOLOv8n − YOLO26n | −0.006 [−0.011, −0.002] | −0.009 [−0.015, −0.005] | +0.003 [−0.002, +0.007] | +0.001 [−0.005, +0.007] |

### Efficiency (RTX 4060 Laptop, batch 1, CUDA-synchronised medians over 200 val images)

| Model | Params | GFLOPs | Checkpoint | Train time | Inference | Post-process | Model total | End-to-end, full | End-to-end, tiled |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO26n (NMS-free head) | 2.54 M | **6.1** | **5.2 MB** | 3.66 h | 11.5 ms | **0.5 ms** | 13.1 ms (77 FPS) | **17.9 ms** | **44.3 ms** |
| YOLO26n (NMS head) | 2.54 M | 6.1 | 5.2 MB | — | 12.2 ms | 1.6 ms | 15.8 ms (63 FPS) | 21.6 ms | — |
| YOLO11n | 2.61 M | 6.6 | 5.2 MB | **3.06 h** | 10.6 ms | 1.6 ms | 13.3 ms (75 FPS) | 18.9 ms | 46.9 ms |
| YOLOv8n | 3.14 M | 8.8 | 6.2 MB | 3.17 h | **8.9 ms** | 1.9 ms | **12.2 ms (82 FPS)** | 18.8 ms | 47.9 ms |

*Model total = preprocess + inference + post-process (FP32). End-to-end adds JPEG decode; tiled is FP16 with all
tiles of a frame in one batch. Full per-mode numbers: `results/<run>/speed.json`. Train time is wall-clock and
includes stretches where the GPU was shared with other jobs (YOLOv8n ran its first 11 epochs at 2.5 it/s instead
of 6.3), so it is not a controlled comparison; the latency columns are, measured on an otherwise idle GPU.*

**Analysis.**

1. **Accuracy depends on the inference mode.** On full frames, YOLO26n is significantly better than both
   predecessors (+0.006 AP, +0.01 AP small, intervals exclude zero). The gain comes from its NMS-free head, which
   keeps more true neighbours in crowds (Part III). Under tiled inference the three models are statistically tied
   (every interval spans zero): tiling recovers the same small objects for all of them, and their remaining
   differences are within noise. Ultralytics' own metric ranks them in the opposite order, by 0.005. Its AP
   computation (interpolation, matching, detection limits) differs from COCO's, so a single headline number is not enough to rank
   models this close.
2. **GFLOPs do not predict latency at batch 1.** YOLOv8n has the most compute (8.8 GFLOPs, +45% over YOLO26n) but
   the fastest network pass (8.9 ms), most likely because its plain C2f blocks run as fewer, larger GPU kernels
   than YOLO11's C3k2 + C2PSA attention or YOLO26's blocks. At this size the GPU is limited by kernel launches rather than arithmetic, which
   is also why FP16 brings no speed-up at batch 1 (13.1 → 14.8 ms for YOLO26n).
3. **YOLO26's NMS-free head pays off end to end.** Post-processing drops from 1.6 ms to 0.5 ms, giving YOLO26n the
   fastest end-to-end time (17.9 ms) despite a slower network pass than YOLOv8n.
4. **Training dynamics differ.** YOLO26n converged (best epoch 48), while YOLO11n and YOLOv8n were still improving
   at epoch 50 (+0.006 mAP over the last 10 epochs), so a longer schedule would favour the older models slightly.
5. **Same error profile.** All three share the Part I failure modes: per-class AP50-95 differs by at most 0.025
   between models, `car` absorbs other vehicles, and tiny people and bicycles are missed. Normalized confusion
   matrices: [YOLO26n](results/baseline_yolo26n_640/eval_val_confusion_matrix_normalized.png) ·
   [YOLO11n](results/baseline_yolo11n_640/eval_val_confusion_matrix_normalized.png) ·
   [YOLOv8n](results/cmp_yolov8n_640/eval_val_confusion_matrix_normalized.png). In YOLO26n's matrix (confidence
   0.25), 55% of vans are labelled `car` (only 28% `van`), as are 30% of trucks and 32% of awning-tricycles. 20% of
   `people` are labelled `pedestrian`, and 36–42% of pedestrians, people and bicycles go undetected.

**Conclusion.** At nano scale the three generations are within 0.006 AP; inference strategy (tiling: +0.06 AP)
matters an order of magnitude more than the choice among them. YOLO26n is the best full-frame model and the fastest
end to end, with the fewest GFLOPs. The `s`-scale comparison (YOLO26s vs. YOLO11s) is queued.

---

## Statistical Verification

- **Bootstrap CIs** ([`results/bootstrap/`](results/bootstrap)): `bootstrap_ci.py` resamples the 548 val images
  1,000 times. All sets are scored on the same resamples (paired), so differences are tested with
  image-to-image variation removed. Each replicate reweights pre-matched detections instead of re-matching,
  which makes 1,000 replicates take minutes.
- **The matcher is checked against the reference tool:** our COCO-style matcher reproduces `faster-coco-eval`
  to four decimal places (AP 0.1605 / 0.1742, AP small 0.0825 vs 0.0826).
- **Evaluator self-test:** feeding the ground truth back as predictions scores AP = 1.0 in every size bucket,
  and the evaluator rebuilds exactly the 38,759 val boxes counted by the dataset audit.
- **Official protocol:** every headline number is also reported with VisDrone's ignored-region rule (boxes
  lying mostly inside annotated ignored regions are dropped, not scored as false positives). It shifts AP by
  +0.002 to +0.005 and changes no conclusion.

---

## Documentation

See [`docs/README.md`](docs/README.md):
- [`docs/project_brief.md`](docs/project_brief.md): course requirements and dataset specification
- [`docs/architecture_and_pipeline.md`](docs/architecture_and_pipeline.md): pipeline, compute budget, YOLO26 vs YOLO11 vs YOLOv8, measured NMS-free findings
- [`docs/experiment_plan.md`](docs/experiment_plan.md): Parts I–V protocol, improvement cycles and verification track
