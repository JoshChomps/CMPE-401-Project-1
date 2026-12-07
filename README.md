# Aerial Small-Object Detection on VisDrone: YOLO26, YOLO11 & YOLOv8

**CMPE 401 — Instructor-defined Project 1**

A structured, reproducible study of modern YOLO detectors on **VisDrone2019-DET** (Task 1, object detection in
drone images): a baseline (Part I), loss-curve and fitting analysis (Part II), controlled experiments (Part III),
theory-driven improvement cycles (Part IV), and a multi-version comparison (Part V).

**Headline result.** VisDrone is dominated by tiny objects: 60% of training boxes are under 32×32 px in the original
frames, and the 640 px baseline finds only 19% of objects under 16 px. Our tiled inference (640 px slices at native
resolution, 25% overlap, plus a full-frame pass) raises the YOLO26n baseline from **COCO AP 0.175 to 0.231** (NMS)
and **0.236** (fixed WBF) on val, and AP on small objects from 0.091 to 0.153 / 0.156, with no retraining. Under the
official VisDrone protocol the tiling gain is **+0.059 AP, 95% CI [+0.054, +0.064]** (paired image-level bootstrap,
1,000 replicates; **+0.064** with WBF). Training at a higher resolution attacks the same deficit: YOLO26s at 960 px
reaches **0.304** on full frames, +0.070 AP over 640 px and well above the twice-as-large YOLO26m at 640 px (0.278).
With tiled WBF, YOLO26m (**0.332**) and YOLO26s at 960 px (0.328) are statistically close, and fusing them with
cross-model WBF reaches **0.354 COCO AP** (**0.361 official AP**, **+0.027** over the best single NMS-tiled model,
95% CI [+0.024, +0.029]). Every model-selection decision was locked on `val` and verified on the untouched
`test-dev` holdout (1,610 images, zero sequence overlap), where every ranking holds and the ensemble reaches **0.290
COCO AP / 0.293 official AP** (more than double the `0.146` baseline). A validated 1,580-image `test-challenge`
submission zip is exported and audited (`74.0%` cross-model consensus).

## Repository Layout

```text
.
├── configs/
│   ├── visdrone.yaml          # Ultralytics dataset configuration (local data/VisDrone)
│   ├── experiments.yaml       # Every experiment: defaults, base chains, overrides (Parts I-V)
│   └── queue.yaml             # Training order: local queue, plus the runs trained on Colab
├── colab/train_on_colab.ipynb # Trains the Colab runs with checkpoints on Google Drive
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
│   ├── ensemble_eval.py       # Cross-model WBF fusion, COCO scoring, challenge export, consensus audit
│   ├── benchmark_speed.py     # Single-session RTX 4060 latency benchmark (FP32, FP16, tiled + merge)
│   ├── qualitative.py         # Comparison panels; recall by size, occlusion, density, class; FP causes
│   ├── plot_summary.py        # Speed-accuracy Pareto frontier and val vs. test-dev generalization plots
│   └── bootstrap_ci.py        # Paired image-level & sequence-cluster bootstrap CIs for AP differences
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
settings train once ([`results/run_aliases.json`](results/run_aliases.json)).

The two most expensive runs (listed under `colab:` in the queue file) train on Google Colab with
[`colab/train_on_colab.ipynb`](colab/train_on_colab.ipynb): same settings, a project folder on Google Drive
(`MyDrive/CMPE-401-Project-1/`: drop a `git archive` zip of the code in `code/`), checkpoints every epoch, automatic resume
after a crash, and the runtime released when the runs finish. Their run folders come back to `runs/` and are evaluated and timed locally,
so every model is measured on the same machine. Cross-GPU and PyTorch-build differences between Colab (Tesla T4) and
the local RTX 4060 remain a hardware caveat, though typical run-to-run seed noise (0.001 AP, Part III) is an order of
magnitude smaller than the +0.04–0.07 AP gains measured on those runs. Individual steps:

```powershell
.venv\Scripts\python.exe scripts/train.py baseline_yolo26n_640
```

```powershell
.venv\Scripts\python.exe scripts/predict_eval.py baseline_yolo26n_640 --split val --tiled 640
```

```powershell
.venv\Scripts\python.exe scripts/qualitative.py --name full_vs_tiled --preds baseline_yolo26n_640:full_nmsfree_nms70 baseline_yolo26n_640:tiled640_o25_nms_nmsfree
```

```powershell
.venv\Scripts\python.exe scripts/bootstrap_ci.py --name full_vs_tiled --preds baseline_yolo26n_640:full baseline_yolo26n_640:tiled640_o25_nms
```

## Project Checklist

- [x] Data pipeline: download, YOLO conversion, raw annotations kept, integrity audit (0 invalid rows)
- [x] **Part I:** YOLO26n baseline (+ YOLO11n reference baseline), 50 epochs at 640 px
- [x] **Part II:** Train-vs-val loss analysis and fitting diagnosis for both baselines
- [x] **Part III, round 1:** Controlled inference-time experiments on YOLO26n (NMS vs. NMS-free head, single- vs. multi-label NMS)
- [x] **Part III, round 2:** Seed-noise control, optimizer (SGD vs. MuSGD), model scale n → s → m, input resolution 640 → 960 px
- [x] **Part IV, cycle 1:** Tiled (slicing-aided) inference, with bootstrap confidence intervals
- [x] **Part IV, cycle 2:** Stride-4 P2 head vs. a matched control (same partial weight transfer): +0.014 AP on full frames, no gain with tiling
- [x] **Part IV, cycle 3:** Multi-model WBF ensemble (`yolo26m@640` tiled-WBF + `yolo26s@960` tiled-WBF): **0.354** COCO / **0.361** official AP on `val`
- [x] **Part V:** YOLO26n vs. YOLO11n vs. YOLOv8n: accuracy with bootstrap CIs, single-session GPU latency, size, confusion matrices
- [x] **Part V extension:** `s`-scale comparison (YOLO26s vs. YOLO11s)
- [x] **Holdout evaluation (`test-dev`):** 8 key models + ensemble evaluated on 1,610 unseen images (zero sequence overlap)
- [x] **Pipeline audit:** labels, split overlap, training arguments, scoring, WBF scoring, speed timing, submission export
- [x] **Competition:** `test-challenge` submission (1,580 `.txt` files validated + cross-model consensus audit)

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
| **YOLO26n** | 2.54 M | 6.1 | 3.66 h | 0.430 | 0.336 | 0.321 | 0.176 | 0.175 | 0.091 |
| YOLO11n | 2.61 M | 6.6 | 3.06 h | 0.441 | 0.335 | 0.324 | 0.181 | 0.182 | 0.093 |

*Precision to mAP50-95: Ultralytics `val` (best checkpoint). COCO AP / AP small: our COCO-style evaluator
(`faster-coco-eval`, max 1,000 detections, AP small = objects under 32² px) on predictions made with the
validator's multi-label NMS protocol (one-to-many head). Scoring Ultralytics' own saved predictions with it
reproduces its mAP50-95 to 0.0001 ([Pipeline Audit](#pipeline-audit)). Note that `BaseValidator` uses NMS `iou=0.7`
whereas `BasePredictor` defaults to `PREDICT_IOU=0.5`; explicitly passing `--iou 0.7` in `predict_eval.py` closes half
the gap on YOLO26m (0.2784 → 0.2795 vs. 0.2801 `eval_val`) while leaving YOLO26n (0.1742 vs. 0.1745) and YOLO26s@960
(0.3040 vs. 0.3040) essentially unchanged, confirming `predict`-mode preprocessing accounts for the remaining
0.001–0.003 difference. With this shared SGD recipe YOLO26n is 0.007 AP behind YOLO11n; Parts III and V show the gap
closes with MuSGD.*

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
is 0.34, and recall falls steeply with object size: **0.88 for objects over 96 px, 0.19 for objects under 16 px**
(official protocol, best-F1 operating point on the NMS head). The cause is input resolution. VisDrone frames are
1,360–2,000 px wide, so at 640 px a 16 px pedestrian shrinks to 5–7 px, smaller than one cell of the stride-8 P3 feature
map. The rare classes add a second, data-limited form of underfitting: `awning-tricycle` (0.9% of boxes) scores 0.07
AP. YOLO11n's mAP was still rising at epoch 50 (+0.006 over the last 10 epochs), so it is also slightly short of
convergence.

**Scaling capacity (`n → s → m`) and resolution (`640 → 960 px`).** Across all 11 runs, validation total loss reaches
its minimum at epoch 49 or 50 (never rising more than 0.3% above its minimum, so classic overfitting does not occur).
However, higher-capacity and higher-resolution runs (`yolo26s`, `yolo11s`, `yolo26m`, `yolo26s@960`, and `yolo26n`
trained with `MuSGD`) exhibit a **mild generalization plateau**: over the final 10 epochs `val` total loss flattens
(0.7–1.0% drop) while `train` loss continues falling (3.2–4.1%), leaving a `val - train` `cls_loss` gap of +0.13 to
+0.15 (see `results/scale_yolo26m_640/loss_curves.png` and `results/res_yolo26s_960/loss_curves.png`). By contrast,
`iter_2_p2_small_object_head` peaks earliest at epoch 42 (0.2315) and plateaus through epoch 50. These diagnoses
motivate the Part III axes (model scale, input resolution) and the Part IV cycles (tiling, a P2 head, ensemble fusion).

---

## Part III — Structured Experimental Design

### Round 1 (complete): post-processing for YOLO26n's dual head

**Setting.** YOLO26 has two detection heads: an NMS-free one-to-one head and a one-to-many head that needs NMS.
In Ultralytics 8.4 the default (`nms=None`) runs the NMS path; `nms=False` selects the NMS-free head. NMS itself can
keep one class per box (*single-label*, what Ultralytics' `predict` does) or every class whose score passes the
threshold (*multi-label*, what its `val` does). Only post-processing changes; the weights (YOLO26n baseline) and
data (all 548 val images) are fixed.

| Variant | COCO AP | AP50 | AP small | AR@1000 | ΔAP vs. row 1 [95% CI] | Best-F1 | Duplicate FPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| One-to-many head + multi-label NMS (validator protocol) | **0.175** | **0.326** | 0.091 | 0.342 | — | — | — |
| One-to-many head + single-label NMS (`predict` default) | 0.158 | 0.288 | 0.080 | 0.241 | −0.017 [−0.019, −0.016] | **0.538** | **246** |
| NMS-free one-to-one head | 0.171 | 0.313 | 0.091 | **0.368** | −0.004 [−0.005, −0.001] | 0.517 | 2,244 |
| NMS-free head + class-wise NMS at IoU 0.7 | 0.173 | 0.322 | **0.092** | 0.355 | −0.002 [−0.004, +0.001] | 0.529 | 1,031 |

*ΔAP: official protocol, paired bootstrap ([`yolo26n_nms_vs_nmsfree`](results/bootstrap/yolo26n_nms_vs_nmsfree.md)).
Best-F1 and duplicates: at each variant's F1-optimal confidence, IoU ≥ 0.5
([breakdown](results/qualitative/yolo26n_nms_vs_nmsfree/breakdown.md)). Multi-label NMS is an evaluation protocol,
not a deployment mode, so it has no fixed-threshold entry.*

**Analysis.**

1. **The NMS protocol matters more than the head.** Multi-label NMS adds 0.017 AP over single-label on the same
   boxes. VisDrone's classes are visually confusable (car/van, pedestrian/people, bicycle/motor). Multi-label NMS
   keeps a low-scoring second class for an ambiguous box, so when the top class is wrong the right one is still in
   the ranked list. AP integrates over all thresholds and these extra detections sit at the bottom of the ranking,
   so they add recall (AR@1000 0.24 → 0.34) at almost no precision cost.
2. **Under a matched protocol the NMS head is slightly better.** The first version of this experiment compared the
   NMS-free head against single-label NMS and credited the head with +0.014 AP. But the NMS-free head takes its
   top-k over all box × class scores, so it is multi-label by construction: that comparison measured the protocol,
   not the head (see [Pipeline Audit](#pipeline-audit)). Matched, the NMS head leads by 0.004 AP (the interval
   excludes zero), mostly at AP50, and the two tie on small objects. The same order holds on every YOLO26 model
   trained since: YOLO26n seed 1 (0.174 vs. 0.171), YOLO26n with MuSGD (0.182 vs. 0.176) and YOLO26s (0.235 vs.
   0.230; ΔAP −0.005 [−0.007, −0.003], [`s_models`](results/bootstrap/s_models.md)). The NMS-free head reaches more objects (AR@1000 +0.026) but ranks them less well.
3. **At a single deployment threshold, single-label NMS is best.** The one-to-one head leaves 9× more duplicate
   boxes in crowded scenes and sometimes covers two adjacent objects with one box
   ([panels](results/qualitative/yolo26n_nms_vs_nmsfree/panels)). Its recall in dense frames (over 100 objects) is
   *not* higher than the NMS path (0.398 vs. 0.412), contrary to the intuition that an NMS-free head is the answer
   to crowds. A light NMS on top of it halves the duplicates.

**Conclusion.** Evaluate and submit with the one-to-many head and multi-label NMS, since the competition is scored
by AP; deploy at a fixed threshold with single-label NMS. The NMS-free head's advantage is latency (post-processing
1.3 ms instead of 3.4 ms, Part V), not accuracy.

### Round 2 (complete): training ablations

One variable per comparison, everything else fixed ([`configs/experiments.yaml`](configs/experiments.yaml)). COCO AP
on val, full image / tiled; Δ with 95% CI from the paired bootstrap (official protocol):

| Axis | Settings | Result |
| :--- | :--- | :--- |
| Training noise | YOLO26n, seed 42 vs. seed 1 | 0.175 / 0.231 vs. 0.174 / 0.229; ΔAP −0.001 [−0.003, +0.002] / −0.002 [−0.005, +0.001] (both span zero) |
| Optimizer | SGD vs. MuSGD (YOLO26n, 640) | 0.175 / 0.231 vs. **0.182 / 0.237**; ΔAP +0.008 [+0.005, +0.011] / +0.006 [+0.002, +0.009] |
| Model scale | YOLO26 n → s → m (640) | 0.175 / 0.231 → 0.235 / 0.284 → **0.278 / 0.327**; AP small (full image) 0.091 → 0.139 → 0.178; s → m ΔAP +0.044 [+0.040, +0.049] / +0.044 [+0.039, +0.049] |
| Input resolution | YOLO26s at 640 → 960 | 0.235 / 0.284 → **0.304 / 0.324**; AP small (full image) 0.139 → 0.205; ΔAP +0.070 [+0.065, +0.075] / +0.039 [+0.034, +0.044] |

**Reading single-seed results.** A bootstrap interval covers image sampling, not training randomness: two runs that
differ only in their seed can differ by more than the interval suggests. The seed-1 rerun measures that directly.
It moved AP by 0.001 (full image) and 0.002 (tiled) and mAP50-95 by 0.001, so YOLO26n training is stable and
MuSGD's +0.008 is several times the seed difference. One seed pair is a single draw, so we treat differences under
about 0.003 AP as unresolved. Note two caveats on the optimizer comparison: (1) for this 50-epoch schedule
(`ceil(6471 / 64) * 50 = 5,100 <= 10,000` iterations), Ultralytics' `optimizer=auto` would have picked **AdamW**
(`lr=0.000714`), not MuSGD (which only triggers above 10,000 iterations), and (2) Ultralytics' `MuSGD` applies a
3× learning-rate multiplier to selected fine-tuning parameter groups alongside Muon momentum orthogonalization,
so `opt_musgd_yolo26n_640` did not hold effective LR identical to `SGD`. Pinning SGD gives a controlled baseline
across families, at a 0.008 AP cost to YOLO26n in Part V.

**Scale.** n → s (3.9× the parameters, 3.7× the GFLOPs) is the largest single gain: +0.061 AP on full frames and
+0.048 AP on small objects. Tiling still adds +0.049 on top of the `s` model (+0.057 for `n`). A larger model
recovers some small objects by itself, but most of the resolution deficit remains, so scale and tiling are
complementary.

**Resolution vs. capacity.** Both axes target the underfitting found in Part II, starting from YOLO26s at 640 px
([`s_resolution_scale`](results/bootstrap/s_resolution_scale.md),
[`s_resolution_scale_tiled`](results/bootstrap/s_resolution_scale_tiled.md),
[`res960_tiling`](results/bootstrap/res960_tiling.md), [`best_models_tiled`](results/bootstrap/best_models_tiled.md)):

| YOLO26 | Params | GFLOPs | COCO AP, full | AP small | AP large | COCO AP, tiled | AP small, tiled | Model time (FP32) | End-to-end, tiled |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| s, 640 px | 9.96 M | 22.8 | 0.235 | 0.139 | 0.506 | 0.284 | 0.202 | 34.5 ms | 114.0 ms |
| **s, 960 px** | 9.96 M | 51.9 | **0.304** | **0.205** | 0.594 | 0.324 | 0.229 | 37.8 ms | 112.2 ms (93.3 ms @ 960) |
| m, 640 px | 21.79 M | 75.0 | 0.278 | 0.178 | **0.618** | **0.327** | **0.239** | 38.8 ms | 126.8 ms |

*Tiled: 640 px tiles + full pass (plus 960 px tiles for `s, 960 px`). Latency: NMS head, batch 1, all three timed back
to back in one idle session (Part V).*

1. **Resolution is the larger and cheaper lever.** 640 → 960 px keeps the weights the same size and costs 2.3× the
   GFLOPs. It gains +0.070 AP on full frames and +0.066 on small objects, the largest effect of any training
   change in this study. s → m (2.2× the parameters, 3.3× the GFLOPs) gains +0.044 and +0.040. On full frames
   YOLO26s at 960 beats YOLO26m at 640 by 0.026 AP [+0.021, +0.030] with 0.7× the GFLOPs and slightly lower latency
   (37.8 vs. 38.8 ms full-frame; 93.3 vs. 126.8 ms tiled).
   Capacity pays off mainly on large objects (AP large 0.618 for `m` vs. 0.594 at 960): the deficit on small ones
   is about pixels, not about model size.
2. **Resolution and tiling overlap; capacity and tiling add up.** Tiling adds +0.049 AP to both 640 px models but
   only +0.020 [+0.016, +0.024] to the 960 px model. At 960 px a 1,360–2,000 px frame is shown at 0.48–0.71× its
   native scale instead of 0.32–0.47×, so the model already recovers much of what tiling recovers. Tiled, the two
   end level: YOLO26m leads by 0.004 AP [−0.000, +0.009] (the interval just touches zero), but keeps a real lead on
   small objects (+0.010 [+0.004, +0.017]).
3. **Tile size does not matter for the 960 model.** 960 px tiles score the same as 640 px tiles (0.3238 vs.
   0.3235) and need fewer tiles per frame (93.3 vs. 112.2 ms e2e).
4. **Neither run overfits.** Best epochs 49 and 50, +0.0023 (960 px) and +0.0043 (`m`) mAP50-95 over the last 10 epochs,
   and validation total loss at its minimum in epoch 50; both show only a mild post-mosaic `cls_loss` plateau (+0.13 to
   +0.14 gap), not rising validation loss. A 22 M-parameter model still does not memorise 343k instances in 50 epochs.

Both runs trained on Colab (Tesla T4, 5.0 h and 4.5 h) at batch 4, the largest that fits, against batch 8 for
YOLO26s at 640 (`batch 16` for nano). Ultralytics accumulates gradients up to a nominal batch of 64 (`nbs=64`) and
scales weight decay (`0.0005`) to match, so the optimiser sees the same effective batch size. What remains is
BatchNorm statistics computed over 4 instead of 8 or 16 images per microbatch—a hardware-imposed confounder that is
small relative to the +0.04–0.07 AP effects measured here.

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

**Baseline.** YOLO26n at 640 px on full frames (one-to-many head, multi-label NMS; Part III): COCO AP 0.175.

**Experimental settings.** Same weights, same 548 val images, official ignored-region protocol for the CIs.

**Controlled modification.** Instead of downscaling a 1,360–2,000 px frame to 640 px, cut it into 640×640 tiles
at native resolution with 25% overlap (160 px), predict all tiles in one batch, and add one full-frame pass so large
objects that span tiles are still found whole. Tile boxes touching an interior tile border are dropped: for objects
smaller than the 160 px overlap, the overlap guarantees the object appears whole in a neighbouring tile while clipped
fragments are suppressed; larger objects (> 160 px) rely on the full-frame pass. Boxes are merged per class with NMS
(or WBF, tested below).

**Evaluation.**

| Inference | COCO AP | AP50 | AP small | AP medium | AP large |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full image, 640 px | 0.175 | 0.326 | 0.091 | 0.263 | 0.435 |
| Tiled 640 + full pass (NMS) | 0.231 | 0.409 | 0.153 | 0.318 | **0.440** |
| **Tiled 640 + full pass (WBF)** | **0.236** | **0.412** | **0.156** | **0.321** | 0.431 |
| Δ NMS vs. full [95% CI] (official) | +0.059 [+0.054, +0.064] | +0.087 [+0.080, +0.095] | +0.067 [+0.060, +0.074] | | |
| Δ WBF vs. NMS [95% CI] (official) | +0.005 [+0.004, +0.006] | +0.003 [+0.002, +0.004] | +0.003 [+0.002, +0.004] | | |

Recall at each mode's best-F1 operating point on the adopted one-to-many NMS head
([`yolo26n_full_vs_tiled_nms`](results/qualitative/yolo26n_full_vs_tiled_nms/breakdown.md)); best-F1 rises from 0.539
to 0.603:

| Group | Full image | Tiled (NMS) | Gain |
| :--- | :---: | :---: | :---: |
| Objects < 16 px | 0.192 | 0.308 | +0.116 |
| Objects 16–32 px | 0.459 | 0.544 | +0.085 |
| Objects 32–96 px | 0.727 | 0.760 | +0.033 |
| Objects ≥ 96 px | 0.875 | 0.884 | +0.009 |
| Dense frames (> 100 objects) | 0.417 | 0.503 | +0.086 |
| Sparse frames (< 30 objects) | 0.616 | 0.650 | +0.034 |
| Heavy occlusion | 0.234 | 0.281 | +0.047 |

**Analysis.** The gain is exactly where Part II located the deficit. It grows as objects get smaller and as
scenes get denser, and precision also improves (0.640 → 0.678 at the best-F1 point), so the extra recall is not
bought with false positives (localisation FPs drop 3,540 → 2,709). Every model gains with tiled NMS: YOLO11n
0.182 → 0.237, YOLOv8n 0.182 → 0.237, YOLO26n-MuSGD 0.182 → 0.237, YOLO11s 0.227 → 0.274, YOLO26s 0.235 → 0.284,
YOLO26m 0.278 → 0.327, and YOLO26s@960 0.304 → 0.324.

Two caveats surface across the full matrix:
1. **WBF vs. NMS (bug corrected).** An earlier 100-image check reported WBF worse than NMS (0.214 vs. 0.229) because
   `wbf_merge` averaged member scores (`sum / count`), which downgraded high-confidence tile boxes when matched to
   weak full-frame boxes. Fixing single-model WBF to preserve cluster max confidence (`score_mode="max"`) reverses the
   conclusion across all 548 `val` images: WBF beats NMS on YOLO26n (0.236 vs. 0.231; official +0.0048 [+0.0037,
   +0.0059], `p=0.000`, [`wbf_vs_nms_yolo26n`](results/bootstrap/wbf_vs_nms_yolo26n.md)), YOLO26m@640 (0.332 vs. 0.327;
   official +0.0046 [+0.0036, +0.0057], `p=0.000`), and YOLO26s@960 (0.328 vs. 0.324), and reproduces on `test-dev`.
   We also tested `--iou 0.7 --merge-iou 0.65` on `val`, which shifted AP by less than 0.001 (0.3280 vs. 0.3271 on
   YOLO26m@640).
2. **`AP_large` drops on 10 of 11 models.** Only `baseline_yolo26n_640` ticked up on `AP_large` (0.435 → 0.440); all
   10 other runs dropped by −0.005 to −0.037 (e.g., YOLO11n 0.469 → 0.440, YOLO11s 0.486 → 0.449, YOLO26s
   0.506 → 0.487, YOLO26m 0.618 → 0.605, YOLO26s@960 0.594 → 0.575). Two factors cause this: (a) 398 `val` GT boxes
   exceed the 160 px tile overlap, so clipped partial-object detections >2 px from a border can survive `nms_merge`
   against the full-frame box, and (b) 64–87% of `val` images hit the `max_det=1000` global cap in tiled mode
   (truncating at median score 0.003–0.007).

**Conclusion.** Adopted. Tiling costs ~2.3–2.7× the end-to-end inference time per frame (45 → 112 ms for YOLO26n,
FP16, single-session RTX 4060; 47 → 93 ms for YOLO26s@960 tiled-960) for +0.02–0.06 AP.

![Full image vs tiled, densest val frame](results/qualitative/yolo26n_full_vs_tiled_nms/panels/0000295_02400_d_0000033.jpg)

*Blue: true positive, orange: false positive, aqua: missed object, grey: ignored region. The lower row zooms on
the densest 400×400 px window.*

### Cycle 2 (complete): stride-4 P2 head

**Baseline.** `iter_2_p2_control`: YOLO26s (`yolo26s.yaml`) at 640 px with the partial weight transfer described
below. COCO AP 0.220 on full frames.

**Experimental settings.** The Part III recipe at `s` scale (640 px, 50 epochs, batch 8, SGD, seed 42), same data.
The P2 architecture inserts layers, so only layers 0–16 (backbone and the shared top-down path) can carry
pretrained weights. Comparing it with a fully pretrained YOLO26s would test "P2 head + re-initialised neck". The
control therefore gets the identical transfer (layers 0–16, 348 weight tensors, checked inside the trainer) and
trains the rest from scratch, so the P2 head is the only difference.

**Controlled modification.** `iter_2_p2_small_object_head` (Ultralytics' `yolo26s-p2.yaml`) adds a stride-4
detection level: the top-down path continues to the P2 feature map, and the head predicts at strides 4, 8, 16 and
32 instead of 8, 16 and 32. A 16 px pedestrian, about 6 px at 640 px input, then spans 1.5 cells instead of under
one. Parameters fall slightly (9.96 → 9.72 M) and GFLOPs rise from 22.8 to 27.3.

**Evaluation** ([`p2_head`](results/bootstrap/p2_head.md), [`p2_head_tiled`](results/bootstrap/p2_head_tiled.md)):

| Model | COCO AP, full | AP50 | AP small | COCO AP, tiled | AP small, tiled | Model time (FP32) | End-to-end, tiled |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| Control (partial transfer) | 0.220 | 0.390 | 0.127 | **0.271** | 0.189 | **34.7 ms** | **108.9 ms** |
| **P2 head (partial transfer)** | **0.234** | **0.412** | **0.144** | 0.269 | **0.199** | 40.7 ms | 124.5 ms |
| Δ [95% CI] (official protocol) | +0.014 [+0.010, +0.017] | +0.023 [+0.017, +0.027] | +0.017 [+0.012, +0.022] | −0.002 [−0.006, +0.002] | +0.009 [+0.004, +0.014] | | |
| *YOLO26s, fully pretrained (reference)* | *0.235* | *0.408* | *0.139* | *0.284* | *0.202* | *34.5 ms* | *114.0 ms* |

*Latency: single-session RTX 4060 medians (NMS head; FP32 model time / FP16 tiled end-to-end). Training took 2.0 h
for the control; the P2 model's 14.2 h wall-clock time includes watchdog pauses and system sleep, not model compute.*

**Analysis.**

1. **On full frames the P2 head works as intended.** +0.014 AP, and the gain is concentrated where expected: AP
   small +0.017, AP50 +0.023, with the largest per-class gains on the small classes (pedestrian 0.191 → 0.210,
   people 0.117 → 0.134, motor 0.184 → 0.209 AP50-95). At `IoU >= 0.50` best-F1
   ([`p2_head_vs_control`](results/qualitative/p2_head_vs_control/breakdown.md)), recall rises from 0.228 to 0.259 on
   `<16 px` targets while `>=96 px` recall is unchanged (0.892 vs. 0.891) — showing that P2's `-0.041` `AP_large`
   drop (`0.480 → 0.440`) comes from looser bounding-box localisation at strict IoU 0.75–0.95 rather than missed large
   objects.
2. **With tiling the gain disappears.** Tiled, the P2 model is level with its control on AP (−0.002, interval
   spans zero) and keeps only a smaller small-object edge (+0.009). Tiles show objects at native scale, so a 16 px
   pedestrian already spans two cells of the stride-8 map; the stride-4 map then adds little. Tiling and the P2 head fix the
   same deficit, as do tiling and higher resolution (Part III, round 2).
3. **The weight transfer costs as much as the head gains.** The control, with a re-initialised neck and head,
   is 0.015 AP below the fully pretrained YOLO26s on full frames and 0.013 below it tiled. The P2 model therefore
   only catches up with a stock YOLO26s on full frames (0.234 vs. 0.235) and stays 0.015 below it tiled. A fair
   test of a *pretrained* P2 model would need P2 weights pretrained on COCO, which Ultralytics does not ship.
4. **The one-to-one head benefits less.** Comparing NMS-free heads, the P2 model is only +0.004 AP above the
   control (0.229 vs. 0.224 official; AP small +0.009), against +0.014 for the NMS heads, so most of the gain comes
   through the one-to-many head. (Point estimates: this pair was not bootstrapped directly.)

**Conclusion.** Not adopted. A stride-4 head is the right fix for full-frame inference at 640 px (+0.014 AP for
+20% GFLOPs), but it costs the pretrained neck and head, and it brings nothing once tiling is used. Training at 960
px (+0.070 AP full frame, all layers pretrained) is the better use of the same compute.

A regularization cycle (`iter_1_regularization_control`) is deferred: Part II found no classic overfitting (`val` loss
lowest at epoch 49–50 across all runs, with only a mild post-mosaic `cls_loss` plateau on larger models).

### Cycle 3 (complete): multi-model WBF ensemble

**Baseline.** Single-best tiled detector on `val`: `scale_yolo26m_640` with tiled-640 NMS (**0.327** COCO / **0.334**
official AP) and tiled-640 WBF (**0.332** COCO / **0.339** official AP).

**Experimental settings.** Two complementary models trained at different capacity/resolution trade-offs:
`scale_yolo26m_640` (21.8 M params, trained at 640 px, `tiled640_o25_wbf`) and `res_yolo26s_960` (10.0 M params,
trained at 960 px, `tiled960_o25_wbf`). No retraining.

**Controlled modification.** Fuse per-image detections across both models via `wbf_ensemble` (Solovyev et al. WBF,
equal `1:1` weights, `iou_thr=0.60`, `max_det=1000`, `scripts/ensemble_eval.py`), preserving at most one box per
model per cluster so single-model duplicates cannot inflate fused scores.

**Evaluation** ([`ensemble_val`](results/bootstrap/ensemble_val.md)):

| Model / Ensemble (val, 548 images) | COCO AP | AP50 | AP small | Official AP | Δ Official AP vs. row 1 [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `scale_yolo26m_640` (`tiled640_o25_nms`) | 0.3271 | 0.5413 | 0.2385 | 0.3342 | — |
| `res_yolo26s_960` (`tiled960_o25_nms`) | 0.3238 | 0.5341 | 0.2299 | 0.3301 | −0.0042 [−0.0086, +0.0004] (`p=0.078`) |
| `scale_yolo26m_640` (`tiled640_o25_wbf`) | 0.3316 | 0.5421 | 0.2420 | 0.3388 | +0.0046 [+0.0036, +0.0057] (`p=0.000`) |
| **2-model WBF ensemble (`m640wbf_s960wbf_i60`)** | **0.3538** | **0.5702** | **0.2591** | **0.3608** | **+0.0265 [+0.0236, +0.0293] (`p=0.000`)** |

**Analysis & Conclusion.** Adopted for final holdout testing and `test-challenge` submission. Fusing two genuinely
diverse detectors (scale `m` at 640 px vs. `s` trained at 960 px, evaluated on 640 vs. 960 tile grids;
[`res960_vs_scale_m`](results/qualitative/res960_vs_scale_m/breakdown.md)) gains **+0.0222 COCO AP** over the best
single WBF-tiled model and **+0.0267** over NMS-tiled, pushing `val` performance to **more than double** the `0.175`
baseline. Because both models must run per frame (~220 ms combined on RTX 4060 FP16), the ensemble targets offline
/ maximum-accuracy competition inference rather than real-time streaming.

---

## Part V — Multi-Version YOLO Comparison

Three generations at matched (nano) scale, identical recipe: 640 px, 50 epochs, batch 16, SGD `lr0=0.01`, seed 42,
same data and augmentation. YOLO26n is also shown with MuSGD (Part III). Every model is evaluated the same way:
one-to-many head, multi-label NMS.

### Accuracy, nano scale (val, 548 images)

| Model | mAP50-95 (Ultralytics) | COCO AP, full image | AP small, full | COCO AP, tiled | AP small, tiled | Converged? |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| YOLO26n (SGD) | 0.176 | 0.175 | 0.091 | 0.231 | 0.153 | yes (best epoch 48) |
| YOLO26n (MuSGD) | 0.181 | **0.182** | **0.098** | **0.237** | 0.159 | yes (best epoch 45) |
| YOLO11n | 0.181 | **0.182** | 0.093 | **0.237** | **0.160** | still rising at epoch 50 |
| YOLOv8n | **0.182** | **0.182** | 0.094 | **0.237** | 0.157 | still rising at epoch 50 |

Paired bootstrap, official protocol, difference from YOLO26n with SGD ([`nano_models_full`](results/bootstrap/nano_models_full.md),
[`nano_models_tiled`](results/bootstrap/nano_models_tiled.md)):

| | ΔAP, full image [95% CI] | ΔAP small, full | ΔAP, tiled [95% CI] | ΔAP small, tiled |
| :--- | :---: | :---: | :---: | :---: |
| YOLO26n MuSGD − SGD | +0.008 [+0.005, +0.011] | +0.007 [+0.004, +0.010] | +0.006 [+0.002, +0.009] | +0.007 [+0.002, +0.011] |
| YOLO11n − YOLO26n | +0.007 [+0.003, +0.011] | +0.002 [−0.002, +0.006] | +0.005 [+0.002, +0.010] | +0.005 [+0.001, +0.010] |
| YOLOv8n − YOLO26n | +0.008 [+0.004, +0.012] | +0.003 [−0.001, +0.007] | +0.006 [+0.002, +0.010] | +0.004 [−0.001, +0.009] |

### Accuracy, `s` scale

Same recipe at batch 8 (the largest that fits in 8 GB for both models). The last row is the paired bootstrap
difference under the official protocol ([`s_models`](results/bootstrap/s_models.md), [`s_models_tiled`](results/bootstrap/s_models_tiled.md)):

| Model | Params | GFLOPs | mAP50-95 (Ultralytics) | COCO AP, full | AP small, full | COCO AP, tiled | AP small, tiled |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO26s** | 9.96 M | 22.8 | **0.237** | **0.235** | **0.139** | **0.284** | **0.202** |
| YOLO11s | 9.43 M | 21.7 | 0.227 | 0.227 | 0.125 | 0.274 | 0.193 |
| YOLO26s − YOLO11s [95% CI] | | | | +0.009 [+0.004, +0.013] | +0.015 [+0.009, +0.022] | +0.011 [+0.006, +0.015] | +0.011 [+0.005, +0.018] |

### Efficiency (Single-Session RTX 4060 Laptop, batch 1, CUDA-synchronised medians over 200 val images)

All 9 models were timed back-to-back in one uninterrupted idle session (`conf=0.25`, `max_det=1000`, single-label NMS;
full breakdown in [`results/speed_benchmark.md`](results/speed_benchmark.md)):

| Model | Params | GFLOPs | Checkpoint | FP32 model | FP32 e2e | FP16 e2e | Tiled-640 FP16 e2e | Extra |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| YOLO26n (NMS-free) | 2.54 M | **6.1** | **5.2 MB** | 31.8 ms | 41.8 ms | 45.3 ms | 98.6 ms | post 1.3 ms |
| YOLO26n (NMS) | 2.54 M | **6.1** | **5.2 MB** | 33.8 ms | 43.1 ms | 45.0 ms | 111.7 ms | post 3.4 ms |
| YOLO11n | 2.61 M | 6.6 | 5.2 MB | 34.1 ms | 44.5 ms | 41.4 ms | 106.7 ms | |
| YOLOv8n | 3.14 M | 8.8 | 6.2 MB | **25.6 ms** | **34.5 ms** | **36.3 ms** | **90.2 ms** | |
| YOLO26s (NMS) | 9.96 M | 22.8 | 19.4 MB | 34.5 ms | 43.7 ms | 42.5 ms | 114.0 ms | nmsfree tiled 97.2 ms |
| YOLO11s | 9.43 M | 21.7 | 18.3 MB | 30.7 ms | 39.5 ms | 40.1 ms | 100.5 ms | |
| YOLO26s-P2 (NMS) | 9.72 M | 27.3 | 19.1 MB | 40.7 ms | 49.2 ms | 51.2 ms | 124.5 ms | control 34.7 / 108.9 ms |
| YOLO26s@960 (NMS) | 9.96 M | 51.9 | 19.4 MB | 37.8 ms | 47.5 ms | 47.2 ms | 112.2 ms | tiled-960 **93.3 ms** |
| YOLO26m@640 (NMS) | 21.79 M | 75.0 | 42.0 MB | 38.8 ms | 47.8 ms | 47.5 ms | 126.8 ms | nmsfree tiled 114.0 ms |

*`FP32 model`: median per-image sum of preprocess + inference + postprocess; `e2e` adds JPEG decode and CUDA
synchronisation; tiled FP16 includes cross-tile `nms_merge` + `top(1000)`. Note: single-session medians under load
state differ in absolute scale from earlier per-run checks (10–13 ms on AC boost with `max_det=300` and no tiled
merge), which is why single-session back-to-back timing is essential for cross-model comparisons.*

![Speed-accuracy Pareto frontier](results/pareto_accuracy_vs_latency.png)

**Analysis.**

1. **With a shared SGD recipe YOLO26n trails; with MuSGD it ties.** YOLO11n and YOLOv8n beat YOLO26n-SGD by
   0.007–0.008 AP on full frames and 0.005–0.006 tiled (intervals exclude zero, several times the seed noise).
   Trained with MuSGD, YOLO26n gains exactly that much (+0.008) and ends level with both. We did not train YOLO11n or
   YOLOv8n with MuSGD, so "each model with its best optimizer" is only half tested.
2. **At `s` scale YOLO26 leads**, with SGD for both: +0.009 AP on full frames, +0.011 tiled, and +0.015 AP on small
   objects. The ranking flips between scales, so a comparison at one scale would have misled in either direction.
3. **The scorers agree.** Ultralytics' mAP50-95 and our COCO AP are within 0.002 for every model and rank them the
   same way. (An earlier version of this README reported that they disagreed; that was the NMS protocol bug
   described in the [Pipeline Audit](#pipeline-audit).)
4. **Latency is kernel-launch bound at batch 1.** In the unified single-session benchmark, YOLOv8n is fastest
   (25.6 ms model / 34.5 ms e2e / 90.2 ms tiled-640), while YOLO26n, YOLO11n, and YOLO26s all sit at ~31–35 ms
   full-frame despite a 3.7× GFLOP jump. Tiling `YOLO26s@960` at 960 px (`93.3 ms`) is actually faster than tiling it
   at 640 px (`112.2 ms`) because fewer tiles are batched per frame. Within every YOLO26 model, the NMS-free head saves
   ~2 ms full-frame post-processing (`1.3` vs `3.4 ms`) and 10–17 ms on tiled frames.
5. **Training dynamics differ.** YOLO26n converged (best epoch 48), while YOLO11n and YOLOv8n were still improving
   at epoch 50 (+0.006 mAP over the last 10 epochs), so a longer schedule would favour the older models slightly.
6. **Same error profile.** All three share the Part I failure modes: per-class AP50-95 differs by at most 0.025
   between models, `car` absorbs other vehicles, and tiny people and bicycles are missed. Normalized confusion
   matrices: [YOLO26n](results/baseline_yolo26n_640/eval_val_confusion_matrix_normalized.png) ·
   [YOLO11n](results/baseline_yolo11n_640/eval_val_confusion_matrix_normalized.png) ·
   [YOLOv8n](results/cmp_yolov8n_640/eval_val_confusion_matrix_normalized.png). In YOLO26n's matrix (confidence
   0.25), 55% of vans are labelled `car` (only 28% `van`), as are 30% of trucks and 32% of awning-tricycles. 20% of
   `people` are labelled `pedestrian`, and 36–42% of pedestrians, people and bicycles go undetected.

**Conclusion.** The generations are close, and which one leads depends on scale and optimizer: at nano scale
YOLO26n matches YOLO11n and YOLOv8n once trained with MuSGD, and at `s` scale YOLO26 is ahead by about 0.01 AP.
Inference strategy (tiling: +0.05–0.06 AP), input resolution (640 → 960 px: +0.07 AP) and model scale (n → s:
+0.06 AP, s → m: +0.04 AP) matter several times more than the generation.

---

## Holdout Evaluation (`test-dev`, 1,610 images)

`test-dev` shares zero video sequences with `train` and remained untouched until every model and inference setting was
locked on `val`. Absolute AP is 0.03–0.06 lower than on `val` because `test-dev` has a higher share of ultra-tiny
`<16² px` boxes (36.4% vs. 30.8% on `val`), fewer `tricycle` examples (0.7% vs. 2.7%), and zero sequence overlap
with `train`. Crucially, **every relative ranking and improvement from `val` reproduces with zero reversals**:

| Model / Ensemble | `val` Full AP | `test-dev` Full AP | `val` Tiled AP | `test-dev` Tiled AP | `test-dev` Official AP (Tiled) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| YOLO26n (SGD, 640) | 0.1745 | 0.1459 | 0.2312 (NMS) / 0.2359 (WBF) | 0.1937 (NMS) / 0.1969 (WBF) | 0.1959 (NMS) / 0.1992 (WBF) |
| YOLO26n (MuSGD, 640) | 0.1822 | 0.1501 | 0.2366 (NMS) | 0.1971 (NMS) | 0.1993 |
| YOLO11n (SGD, 640) | 0.1820 | 0.1483 | 0.2370 (NMS) | 0.1986 (NMS) | 0.2008 |
| YOLOv8n (SGD, 640) | 0.1820 | 0.1483 | 0.2369 (NMS) | 0.1970 (NMS) | 0.1990 |
| YOLO11s (SGD, 640) | 0.2265 | 0.1864 | 0.2740 (NMS) | 0.2256 (NMS) | 0.2279 |
| YOLO26s (SGD, 640) | 0.2351 | 0.1913 | 0.2843 (NMS) | 0.2316 (NMS) | 0.2340 |
| YOLO26m (SGD, 640) | 0.2784 | 0.2287 | 0.3271 (NMS) / 0.3316 (WBF) | 0.2644 (NMS) / 0.2680 (WBF) | 0.2674 (NMS) / 0.2711 (WBF) |
| YOLO26s (SGD, 960) | **0.3040** | **0.2415** | 0.3238 (NMS) / 0.3278 (WBF) | 0.2642 (NMS) / 0.2678 (WBF) | 0.2668 (NMS) / 0.2704 (WBF) |
| **2-model WBF ensemble** | — | — | **0.3538** | **0.2899** | **0.2929** |

Paired bootstrap differences on `test-dev` (1,000 replicates, official protocol;
[`test_dev_tiling_wbf`](results/bootstrap/test_dev_tiling_wbf.md),
[`test_dev_models_full`](results/bootstrap/test_dev_models_full.md),
[`test_dev_final`](results/bootstrap/test_dev_final.md)):

- **Tiling + WBF (`YOLO26n`):** NMS tiling adds **+0.0487 [+0.0457, +0.0524]** (`p=0.000`) over full frames (`0.1472 → 0.1959`), and WBF tiling adds **+0.0520 [+0.0490, +0.0556]** (`p=0.000`, `0.1992`).
- **`s`-scale generation (`YOLO26s` vs. `YOLO11s`, full):** `YOLO26s` leads by **+0.0051 [+0.0022, +0.0081]** (`p=0.000`, `0.1931` vs. `0.1880`).
- **Resolution vs. capacity (full frame):** `YOLO26s@960` gains **+0.0508 [+0.0467, +0.0545]** (`p=0.000`) over `640 px`, beating `YOLO26m@640` (**+0.0381 [+0.0343, +0.0414]**).
- **Tiled top single models vs. ensemble:** `YOLO26m@640` tiled-WBF (`0.2711`) and `YOLO26s@960` tiled-960 WBF (`0.2704`) are statistically tied (`−0.0006 [−0.0042, +0.0036]`, `p=0.850`), and the **2-model WBF ensemble** reaches **0.2929 [0.2852, 0.3030]** — **+0.0219 [+0.0196, +0.0243]** (`p=0.000`) over the best single model and **2.0×** the `0.1472` baseline.

![Validation vs. held-out test-dev generalization](results/val_vs_testdev_comparison.png)

---

## Pipeline Audit

Before trusting any comparison, each stage was checked against an independent reference:

| Stage | Check | Result |
| :--- | :--- | :--- |
| Labels | YOLO labels against the raw VisDrone annotations, all three labelled splits | every box matches to 0.001 px; none extends past its image |
| Loading | Ultralytics' dataset scan | 0 corrupt images; 4 duplicate labels dropped in train |
| Splits | Video-sequence ids shared between splits | train and val share 24 sequences (28 of 548 val images, 5% of val boxes); the nearest training frame is at least 100 frames away. Dropping those images moves AP by about 0.002 and changes no ranking. test-dev shares none. |
| Training | Every run's saved `args.yaml` against its experiment definition; `results.csv` of resumed runs | intended settings in every run; epochs 1–50 continuous across resumes; no NaN losses |
| Predictions | Image-id and coordinate alignment | predictions match their own image's ground truth, not a neighbour's; no box outside its image |
| Scoring | Ultralytics `val`'s own saved predictions through our evaluator | 0.1760 vs. Ultralytics' 0.1759 (NMS head), 0.1729 vs. 0.1728 (NMS-free head) |

**Bugs found and fixed.**

1. **Evaluation protocol (affected results; corrected).** Our inference used Ultralytics' `predict`, which runs
   single-label NMS, while its `val` runs multi-label NMS. Every full-image NMS-head number was therefore about
   0.017 AP too low. That credited YOLO26's NMS-free head with an accuracy gain that belongs to the protocol (Part
   III), ranked YOLO26n above YOLO11n and YOLOv8n on full frames when it is 0.007 behind (Part V), and was explained
   away as "the two scorers differ". It surfaced in the scoring check above: Ultralytics' predictions matched its
   own number to 0.0001 under our scorer, while ours scored 0.018 lower with half as many boxes (243k vs. 489k).
   Fixed in `inference.set_multi_label_nms`: `predict_eval.py` now defaults to multi-label NMS (`--single-label`
   for deployment analysis), every run was re-evaluated, and the single-label results are kept as `*_single`. No
   retraining was needed, and the tiling result was unaffected (+0.055 AP before, +0.059 after).
2. **P2 weight transfer (caught before training).** Ultralytics' `.load()` copied 12 pretrained tensors into the
   wrong layers of the P2 model (Part III, design corrections).
3. **Queue watchdog (cost time, not results).** It compared GPU processes against the PID of the venv's launcher
   instead of the training process, so the P2 model, which fills the 8 GB GPU on its own, was paused seven times
   for "contention" with itself, each time losing a partial epoch. It now counts only other jobs.
4. **WBF confidence dilution (fixed; flipped conclusion).** `wbf_merge` averaged cluster scores (`sum / count`),
   which downgraded high-confidence native-tile detections when fused with weak full-frame boxes and caused the earlier
   100-image WBF check to trail NMS. Switching single-model tiled WBF to `score_mode="max"` and adding `wbf_ensemble`
   flipped WBF into a consistent +0.004–0.005 AP gain across all models.
5. **Speed benchmark omissions (fixed & re-timed).** `benchmark_speed.py` previously omitted `nms_merge` in tiled timing,
   skipped `tiled640_fp16_nms` for YOLO26, used `max_det=300`, and summed stage medians instead of taking the median of
   per-image sums. Fixed and re-run across all 9 models in one idle session (`results/speed_benchmark.md`).
6. **Sub-pixel submission export boxes (caught by zip validator).** On `test-challenge`, 85 ultra-low-confidence
   (`score < 0.001`) edge boxes had thickness `< 0.05 px` that rounded to `0.0` in `:.1f` export. Both
   `predict_eval.py` and `ensemble_eval.py` now filter `round(w, 1) <= 0` or `round(h, 1) <= 0` during export, leaving
   1,402,464 valid non-empty detections across 1,580 files.

---

## Competition (`test-challenge`, 1,580 unlabeled images) & Unlabeled Self-Verification Audit

The final 2-model WBF ensemble (`scale_yolo26m_640:tiled640_o25_wbf` + `res_yolo26s_960:tiled960_o25_wbf`, `iou_thr=0.60`,
`max_det=1000`) was exported to `runs/_ensemble/m640wbf_s960wbf_i60/submission/test-challenge.zip` and verified
([`results/challenge_audit/audit.md`](results/challenge_audit/audit.md)):

- **Format validation:** 1,580 `.txt` files matching `test-challenge/*.jpg`, 1,402,464 rows (`0` empty files, `0` malformed or zero-area rows).
- **Cross-model consensus (`conf >= 0.25`, same-class IoU ≥ 0.50):** `71.8%` of `yolo26m@640` detections (93,835 boxes)
  match `yolo26s@960` and `76.3%` of `yolo26s@960` detections (87,324 boxes) match `yolo26m@640`, giving a **74.0%
  combined consensus rate**. Fused predictions average **53.3** detections/image (`conf >= 0.25`; median 39.0, p90 112.1, max 386).
- **Class-distribution alignment:** Predicted class proportions at `conf >= 0.25` match the `val` and `test-dev` ground-truth
  profiles (`pedestrian + people` 37.5% vs. 36.0–36.5%, `car` 30.5% vs. 36.3–37.4%, `motor` 10.7% vs. 7.8–12.6%),
  while high-disagreement inspection surfaces nighttime out-of-distribution scenes (e.g., harbor boats) where WBF
  suppresses single-model hallucinations.

![Unlabeled consensus audit: high-agreement vs. out-of-distribution frame](results/challenge_audit/panels/agree_9999954_00000_d_0000056.jpg)

---

## Statistical Verification

- **Bootstrap CIs** ([`results/bootstrap/`](results/bootstrap)): `bootstrap_ci.py` resamples the 548 `val` images (or
  1,610 `test-dev` images) 1,000 times. All sets are scored on the same resamples (paired), removing image-to-image
  variation. Each replicate reweights pre-matched detections instead of re-matching, and reports **two-sided**
  bootstrap p-values alongside 95% percentile intervals.
- **Sequence-cluster bootstrap check:** Because `val` frames come from `76` video sequences, we also ran
  sequence-clustered bootstrap (`--cluster-seq`). CIs widen by ~1.9×, while every headline conclusion holds:
  `yolo26n` tiling gain `+0.0588 [+0.0495, +0.0669]` (`p=0.000`, [`yolo26n_full_vs_tiled_seq`](results/bootstrap/yolo26n_full_vs_tiled_seq.md));
  `yolo26s@960` vs `yolo26m@640` tiled `−0.0042 [−0.0099, +0.0018]` (`p=0.154`, [`best_models_tiled_seq`](results/bootstrap/best_models_tiled_seq.md)).
- **Training noise:** bootstrap intervals cover image/sequence sampling only. A second training seed (Part III, round 2)
  measures run-to-run variation directly: 0.001 AP.
- **The bootstrap matcher is checked against the reference tool:** its point estimates reproduce `faster-coco-eval`
  to four decimal places (official AP 0.1777, 0.1742 and 0.2365 for the three main YOLO26n sets).
- **Our scorer is checked against Ultralytics':** see the scoring row of the [Pipeline Audit](#pipeline-audit).
- **Evaluator self-test:** feeding the ground truth back as predictions scores AP = 1.0 in every size bucket,
  and the evaluator rebuilds exactly the 38,759 val boxes counted by the dataset audit.
- **Official protocol:** `coco_evaluate(..., official=True)` drops detections and GT boxes overlapping annotated ignored
  regions by >50% (`drop_ignored` removes 150 of 38,759 `val` GT boxes; `maxDets=1000` is used throughout instead of
  VisDrone's 500-box cap to avoid truncating dense frames). It shifts AP by +0.002 to +0.007 and changes no ranking.

---

## Documentation

See [`docs/README.md`](docs/README.md):
- [`docs/project_brief.md`](docs/project_brief.md): course requirements and dataset specification
- [`docs/architecture_and_pipeline.md`](docs/architecture_and_pipeline.md): pipeline, compute budget, YOLO26 vs YOLO11 vs YOLOv8, measured YOLO26 head findings
- [`docs/experiment_plan.md`](docs/experiment_plan.md): Parts I–V protocol, improvement cycles and verification track
