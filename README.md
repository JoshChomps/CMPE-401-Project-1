# Small Objects, Big Frames: YOLO26 vs. YOLO11 vs. YOLOv8 on VisDrone

**CMPE 401 — Instructor-defined Project 1** · *Design, Optimization, and Comparative Evaluation of Modern YOLO
Models for Real-World Object Detection*

Detecting objects in drone footage is difficult because frames are 1,360–2,000 px wide while most targets are only
a few pixels across. This project fine-tunes and evaluates Ultralytics YOLO26 on **VisDrone2019-DET** across the five
parts of the assignment: a baseline, a fitting analysis of its loss curves, controlled experiments, theory-driven
improvement cycles, and a comparison with YOLO11 and YOLOv8. Every model was selected on `val`, every claimed gain
carries a 95% bootstrap confidence interval, and the final choices were confirmed on the untouched `test-dev` split
before a `test-challenge` submission was exported.

| Step | Model and inference | `val` COCO AP | `test-dev` COCO AP |
| :--- | :--- | :---: | :---: |
| Baseline (Part I) | YOLO26n, full frame at 640 px | 0.175 | 0.146 |
| + tiled inference (Part IV, cycle 1) | YOLO26n, 640 px tiles + full pass, WBF merge | 0.236 | 0.197 |
| + higher training resolution (Part III) | YOLO26s trained at 960 px, full frame | 0.304 | 0.242 |
| + larger model and tiling (Part III, IV) | YOLO26m at 640 px, tiled, WBF merge | 0.332 | 0.268 |
| **Final: two-model ensemble (Part IV, cycle 3)** | **YOLO26m + YOLO26s@960, both tiled, fused with WBF** | **0.354** | **0.290** |

*COCO AP = mAP@0.50:0.95 over all 10 classes. The final model roughly doubles the baseline on both splits (2.03× on
`val`, 1.99× on `test-dev`).*

![Accuracy vs. latency for every model and inference mode](results/pareto_accuracy_vs_latency.png)

*AP uses the evaluation protocol (confidence 0.001); latency uses deployment settings (confidence 0.25, FP16,
batch 1, RTX 4060, one timing session). The ensemble is plotted at the sum of its two models' times, an upper bound:
timed directly, the full pipeline is faster than that sum (Part IV, cycle 3).*

![The final ensemble detecting people on an unlabelled night-time test-challenge frame](results/challenge_audit/panels/agree_9999968_00000_d_0000005.jpg)

*The final ensemble on an unlabelled night-time `test-challenge` frame: YOLO26m at 640 px (left), YOLO26s at 960 px
(middle) and their WBF fusion (right), with the white square enlarged below. Blue boxes are found by both models,
orange by one only. Each model finds 34 objects above confidence 0.25, almost all of them people; they agree on
32, and the fusion keeps 33.*

## Key Findings

1. **Most errors come from object size rather than overfitting.** 60% of training boxes are under 32×32 px, and the
   640 px baseline recalls only 19% of objects under 16 px. No run overfits: validation loss is at or within 0.3% of its
   minimum in the final epochs of all 11 runs (Part II).
2. **Tiled inference gives a large jump with no retraining.** Predicting 640 px tiles at native resolution adds +0.059
   AP to the baseline (95% CI [+0.054, +0.064]), and every model gains (Part IV, cycle 1).
3. **Higher input resolution helps more than a bigger backbone.** Training YOLO26s at 960 px instead of 640 px gains
   +0.070 AP. Doubling the model to YOLO26m gains +0.044, at more compute. On `test-dev` the 960 px gain is largest on
   the four smallest classes, +46–66% AP against 13–31% for the rest (Part III, Final Evaluation).
4. **Model generation makes a smaller difference than resolution, tiling, or scale.** YOLO26, YOLO11 and YOLOv8
   differ by under 0.01 AP, and the winner flips with model scale and optimizer (Part V).
5. **A stride-4 P2 head only helps on full frames.** It adds +0.014 AP on full frames but nothing once tiling is
   used, because both fix the same resolution deficit (Part IV, cycle 2).
6. **Validation rankings carry over to `test-dev`.** Every ranking found on `val` reproduces on the 1,610-image
   `test-dev` holdout. A pipeline audit found and fixed nine problems, including one that had inflated an early
   result (Pipeline Audit).

## Contents

- [Objective and Approach](#objective-and-approach)
- [Quickstart](#quickstart)
- [Dataset](#dataset)
- [Part I — Baseline Model](#part-i--baseline-model)
- [Part II — Loss Curves and Fitting Analysis](#part-ii--loss-curves-and-fitting-analysis)
- [Part III — Structured Experiments](#part-iii--structured-experiments)
- [Part IV — Iterative Model Improvement](#part-iv--iterative-model-improvement)
- [Part V — Multi-Version YOLO Comparison](#part-v--multi-version-yolo-comparison)
- [Final Evaluation on `test-dev`](#final-evaluation-on-test-dev)
- [Competition Submission (`test-challenge`)](#competition-submission-test-challenge)
- [Pipeline Audit and Statistical Verification](#pipeline-audit-and-statistical-verification)
- [Limitations and Future Work](#limitations-and-future-work)
- [Repository Layout](#repository-layout)
- [References](#references)
- [AI Disclosure](#ai-disclosure)

---

## Objective and Approach

**Objective.** Fine-tune a modern YOLO detector for dense, small-object aerial imagery; diagnose how it fits; and
improve it through controlled, justified changes, then compare it quantitatively with earlier YOLO versions.

**Approach.** One variable changes per comparison, and everything else is pinned. All 11 training runs share one
recipe: COCO-pretrained weights, 50 epochs, SGD with `lr0=0.01`, seed 42, default Ultralytics augmentation with
mosaic switched off for the last 10 epochs, and up to 1,000 detections per image. `val` (548 images) is used for
every decision; `test-dev` (1,610 images) stays untouched until the end. Each comparison is scored with a COCO-style
evaluator and tested with a paired image-level bootstrap (1,000 replicates) under VisDrone's official
ignored-region protocol.

**Models trained** (definitions in [`configs/experiments.yaml`](configs/experiments.yaml)):

| Run | Model | Params | Input | Batch | Purpose |
| :--- | :--- | ---: | :---: | :---: | :--- |
| `baseline_yolo26n_640` | YOLO26n | 2.54 M | 640 | 16 | Part I baseline |
| `baseline_yolo11n_640` | YOLO11n | 2.61 M | 640 | 16 | Part I reference, Part V |
| `cmp_yolov8n_640` | YOLOv8n | 3.14 M | 640 | 16 | Part V |
| `seed1_yolo26n_640` | YOLO26n, seed 1 | 2.54 M | 640 | 16 | Training-noise control |
| `opt_musgd_yolo26n_640` | YOLO26n, MuSGD optimizer | 2.54 M | 640 | 16 | Optimizer ablation |
| `scale_yolo26s_640` | YOLO26s | 9.96 M | 640 | 8 | Model scale, Part V |
| `cmp_yolo11s_640` | YOLO11s | 9.43 M | 640 | 8 | Part V at `s` scale |
| `scale_yolo26m_640` | YOLO26m | 21.79 M | 640 | 4 | Model scale (trained on Colab) |
| `res_yolo26s_960` | YOLO26s | 9.96 M | 960 | 4 | Input resolution (trained on Colab) |
| `iter_2_p2_control` | YOLO26s, partial weight transfer | 9.96 M | 640 | 8 | Cycle 2 control |
| `iter_2_p2_small_object_head` | YOLO26s-P2, partial weight transfer | 9.72 M | 640 | 8 | Cycle 2 |

*Batch sizes are the largest that fit in 8 GB. Ultralytics accumulates gradients up to a nominal batch of 64, so
the effective batch is the same for every run.*

**Hardware.** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), i7-12650H, 16 GB RAM; `torch 2.11.0+cu128`,
`ultralytics 8.4.224`. The two largest runs trained on a Google Colab Tesla T4 with identical settings and were
evaluated and timed locally, so every model is measured on the same machine.

---

## Quickstart

**1. Environment** (Python 3.12, CUDA 12.8, managed with [uv](https://docs.astral.sh/uv/)):

```powershell
uv sync
```

**2. Data and pretrained weights.** Downloads all four VisDrone splits to `data/VisDrone/`, converts the labelled
ones to YOLO format (keeping the raw annotations for the official protocol), fetches the COCO-pretrained YOLO
weights, and audits the labels:

```powershell
uv run python scripts/download_resources.py
```

```powershell
uv run python scripts/audit_dataset.py
```

**3. Train.** Either one experiment by name, or the whole study through the resumable queue (it waits for a free
GPU, resumes after interruptions, and evaluates every run when it finishes):

```powershell
uv run python scripts/train.py baseline_yolo26n_640
```

```powershell
uv run python scripts/run_queue.py
```

`scripts/train.py --list` lists every defined experiment. The two Colab runs (`res_yolo26s_960`,
`scale_yolo26m_640`) use [`colab/train_on_colab.ipynb`](colab/train_on_colab.ipynb): put a `git archive` zip of the
repository in `MyDrive/CMPE-401-Project-1/code/`, run all cells, and copy the finished run folders back to `runs/`.

**4. Evaluate.** Full-frame and tiled COCO evaluation, the final ensemble, and a bootstrap comparison:

```powershell
uv run python scripts/postprocess_run.py baseline_yolo26n_640
```

```powershell
uv run python scripts/predict_eval.py scale_yolo26m_640 --split val --tiled 640 --merge wbf
```

```powershell
uv run python scripts/ensemble_eval.py --name m640wbf_s960wbf_i60 --split val --iou-thr 0.6 --preds scale_yolo26m_640:tiled640_o25_wbf res_yolo26s_960:tiled960_o25_wbf
```

```powershell
uv run python scripts/bootstrap_ci.py --name full_vs_tiled --preds baseline_yolo26n_640:full baseline_yolo26n_640:tiled640_o25_nms
```

`postprocess_run.py` produces everything under `results/<run>/`: loss and metric curves, the fitting diagnosis,
Ultralytics validation metrics, COCO evaluations and a latency benchmark. Adding `--split test-challenge --export`
to `predict_eval.py` or `ensemble_eval.py` writes a VisDrone-format submission zip.

**5. Test.** Regression tests for the bugs listed under [Pipeline Audit](#pipeline-audit-and-statistical-verification):

```powershell
uv run pytest
```

**Trained models.** Checkpoints are not committed (about 165 MB across the 11 runs). Every run is reproducible
from its name with the commands above; training takes 1.3–4.6 h per `n`/`s` model on the RTX 4060 and about
5 h per Colab run.

---

## Dataset

[VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset), Task 1 (object detection in images), 10 classes.
Raw categories 0 (ignored region) and 11 (others) and `score = 0` boxes are excluded from training labels; ignored
regions are kept for evaluation. Full audit: [`results/dataset_audit.json`](results/dataset_audit.json).

| Split | Images | Boxes | Objects per image (mean / max) | Boxes < 32² px | Boxes < 16² px |
| :--- | ---: | ---: | :---: | :---: | :---: |
| train | 6,471 | 343,204 | 53.0 / 902 | 60.5% | 26.0% |
| val | 548 | 38,759 | 70.7 / 317 | 68.6% | 30.8% |
| test-dev | 1,610 | 75,102 | 46.6 / 461 | 67.7% | 36.4% |
| test-challenge | 1,580 | unlabelled | — | — | — |

Three things about the dataset explain most of what happens later: objects are tiny (two thirds of `val` boxes are under 32×32 px), scenes
are crowded (up to 902 objects in one image), and classes are imbalanced (`car` is 42% of training boxes,
`awning-tricycle` 0.9%).

What matters to the detector is an object's size *after* the frame is resized to the network input. YOLO26, YOLO11
and YOLOv8 detect on feature maps with strides 8, 16 and 32, so an object smaller than 8 px falls inside a single
cell of the finest map.

![Cumulative share of training boxes by size at 640 and 960 px input](results/box_size_vs_stride.png)

| Boxes smaller than one stride-8 cell | train | val | test-dev |
| :--- | :---: | :---: | :---: |
| at 640 px input | 33.3% | 31.0% | 40.5% |
| at 960 px input | 16.7% | 13.4% | 23.9% |

*Box size is sqrt(w·h) after resizing the long side to the input size
([`scripts/plot_box_sizes.py`](scripts/plot_box_sizes.py), [`results/box_sizes.json`](results/box_sizes.json)).*

At 640 px a third of all objects, and almost three quarters of pedestrians and people in `test-dev`, are below that
limit. Training at 960 px halves the share. That size shift is what the resolution, tiling, and P2 experiments in
Parts III and IV are testing.

---

## Part I — Baseline Model

YOLO26n at 640 px with the shared recipe. YOLO11n, trained identically, is the reference.

| Model | Params | GFLOPs | Precision | Recall | mAP50 | mAP50-95 | COCO AP | AP small |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO26n** | 2.54 M | 6.1 | 0.430 | 0.336 | 0.321 | 0.176 | 0.175 | 0.091 |
| YOLO11n | 2.61 M | 6.6 | 0.441 | 0.335 | 0.324 | 0.181 | 0.182 | 0.093 |

*Precision through mAP50-95: Ultralytics `val` on the best checkpoint. COCO AP and AP small (objects under 32² px):
my COCO-style evaluator on saved predictions; it reproduces Ultralytics' mAP50-95 to 0.0001 when given the same
predictions (Pipeline Audit).*

Per-class AP50-95 for YOLO26n: car 0.480 · bus 0.270 · van 0.238 · truck 0.177 · pedestrian 0.147 · motor 0.146 ·
tricycle 0.107 · people 0.090 · awning-tricycle 0.070 · bicycle 0.032. The weakest classes are the smallest
(people, bicycle) and the rarest (awning-tricycle, tricycle).

Curves and metrics: [loss curves](results/baseline_yolo26n_640/loss_curves.png) ·
[metric curves](results/baseline_yolo26n_640/metric_curves.png) ·
[confusion matrix](results/baseline_yolo26n_640/eval_val_confusion_matrix_normalized.png) ·
[`eval_val.json`](results/baseline_yolo26n_640/eval_val.json) · [`summary.json`](results/baseline_yolo26n_640/summary.json).
Every run in [`results/experiments_table.md`](results/experiments_table.md) has the same set.

---

## Part II — Loss Curves and Fitting Analysis

![YOLO26n training vs. validation loss](results/baseline_yolo26n_640/loss_curves.png)

**Convergence.** Every loss component falls smoothly. Total training loss goes from 5.33 to 3.35 and validation
loss from 4.52 to 3.47. mAP50-95 rises quickly and then flattens: 0.134 at epoch 10, 0.166 at epoch 30, 0.175 at
epoch 50.

**Reading the gap.** Training loss sits *above* validation loss for the first 40 epochs and drops below it when
mosaic augmentation switches off (dotted line). Mosaic batches stitch four randomly scaled images together and are
harder than clean validation images, so the absolute train/val gap is biased. Because of that offset, the curve trend
matters more than the raw gap.

**What the YOLO26 curves measure.** YOLO26 trains two heads at once, and Ultralytics logs the box, classification
and L1 losses of the one-to-one (NMS-free) branch only. The objective it optimises also includes the one-to-many
branch, whose weight decays from 0.8 to 0.1 over training, and mAP is measured through that one-to-many head.
YOLO11 and YOLOv8 have a single head and log its losses (with a DFL term instead of L1). The curves are therefore
read for their trends; absolute loss values are not compared across model families.

**Overfitting: none.** Validation loss reaches its minimum in the final epoch for both baselines and never rises,
and the gap after epoch 40 stays small (0.12 for YOLO26n, 0.15 for YOLO11n). The reason is **dataset size relative
to model capacity**. 6,471 images is modest, but they hold 343,204 labelled objects, about 135 per thousand
parameters of a 2.5 M-parameter nano model. Augmentation enlarges that further, and a nano model cannot memorise
so much instance-level variety in 50 epochs.

**Underfitting: yes, caused by resolution and capacity.** Both baselines plateau low (mAP50-95 0.18, recall 0.34),
and recall drops sharply for smaller boxes: 0.88 for objects over 96 px, but 0.19 for objects under 16 px (official
protocol, best-F1 operating point). VisDrone frames are 1,360–2,000 px wide, so at 640 px input a 16 px pedestrian
shrinks to 5–7 px, smaller than one cell of the stride-8 feature map that detects small objects. Rare classes add
a second, data-limited form of underfitting (`awning-tricycle`: 0.9% of boxes, 0.07 AP). YOLO11n and YOLOv8n were
still improving at epoch 50 (+0.006 mAP over the last 10 epochs), so they are also slightly short of convergence.

**Larger models.** The pattern holds across all 11 runs: validation loss reaches its minimum at epoch 49 or 50 and
never rises more than 0.3% above it. The larger and higher-resolution models (YOLO26s, YOLO11s, YOLO26m,
YOLO26s@960, the P2 control and YOLO26n with MuSGD) show a mild plateau instead: over the last 10 epochs validation
loss flattens while training loss keeps falling, leaving a classification-loss gap of +0.13 to +0.15
([YOLO26m curves](results/scale_yolo26m_640/loss_curves.png),
[YOLO26s@960 curves](results/res_yolo26s_960/loss_curves.png)). This looks more like capacity starting to saturate
on the training set than classic overfitting.

**Takeaway for later runs.** Since the main problem is small-object resolution and capacity rather than overfitting,
Part III focuses on model scale and input size, Part IV tests tiling, a P2 head, and ensembling, and extra
regularization was skipped.

---

## Part III — Structured Experiments

### Round 1: post-processing for YOLO26's two heads

**Setting.** YOLO26 has two detection heads: a one-to-many head that needs non-maximum suppression (NMS) and an
NMS-free one-to-one head. NMS can keep one class per box (*single-label*, Ultralytics' `predict` default) or every
class above the threshold (*multi-label*, Ultralytics' `val`). Weights (YOLO26n baseline) and data (548 `val`
images) are fixed; only post-processing changes.

**Hypothesis.** The NMS-free head, designed to avoid suppressing neighbours in crowds, matches the NMS head on AP and
beats it in dense frames.

| Variant | COCO AP | AP50 | AP small | AR@1000 | ΔAP vs. row 1 [95% CI] | Best F1 | Duplicate FPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| One-to-many head + multi-label NMS | **0.175** | **0.326** | 0.091 | 0.342 | — | — | — |
| One-to-many head + single-label NMS | 0.158 | 0.288 | 0.080 | 0.241 | −0.017 [−0.019, −0.016] | **0.538** | **246** |
| NMS-free one-to-one head | 0.171 | 0.313 | 0.091 | **0.368** | −0.004 [−0.005, −0.001] | 0.517 | 2,244 |
| NMS-free head + NMS at IoU 0.7 | 0.173 | 0.322 | **0.092** | 0.355 | −0.002 [−0.004, +0.001] | 0.529 | 1,031 |

*Bootstrap: [`yolo26n_nms_vs_nmsfree`](results/bootstrap/yolo26n_nms_vs_nmsfree.md). Best F1 and duplicates at each
variant's F1-optimal confidence ([breakdown](results/qualitative/yolo26n_nms_vs_nmsfree/breakdown.md)).*

**Analysis.**

1. **The NMS protocol matters more than the head.** Multi-label NMS adds 0.017 AP on identical boxes. VisDrone's
   classes are easily confused (car/van, pedestrian/people, bicycle/motor); keeping a second class for an
   ambiguous box keeps the right answer in the ranked list, which AP rewards.
2. **Matched for protocol, the NMS head is slightly better.** The NMS-free head is multi-label by construction, so
   it must be compared with multi-label NMS. Then the NMS head leads by 0.004 AP, and it does so on every YOLO26
   model trained (YOLO26s: 0.235 vs. 0.230). The NMS-free head finds more objects (AR@1000 +0.026) but ranks them
   less well.
3. **The NMS-free head still struggles in crowds.** It leaves 9× more duplicate boxes in crowded scenes, and its
   recall in frames with over 100 objects is *lower* than the NMS path (0.398 vs. 0.412).

**Conclusion.** Hypothesis not supported: matched for protocol, the NMS head is slightly more accurate overall and
in crowds. Evaluate and submit with the one-to-many head and multi-label NMS, since AP rewards it; deploy at a
fixed threshold with single-label NMS. The NMS-free head's real advantage is latency (1.3 ms vs. 3.4 ms of
post-processing, Part V).

### Round 2: training ablations

COCO AP on `val`, full frame / tiled. Δ: paired bootstrap, official protocol, 95% CI.

| Axis | Settings | Result |
| :--- | :--- | :--- |
| Training noise | YOLO26n, seed 42 vs. seed 1 | 0.175 / 0.231 vs. 0.174 / 0.229; ΔAP −0.001 [−0.003, +0.002] / −0.002 [−0.005, +0.001] |
| Optimizer | YOLO26n, SGD vs. MuSGD | 0.175 / 0.231 vs. **0.182 / 0.237**; ΔAP +0.008 [+0.005, +0.011] / +0.006 [+0.002, +0.009] |
| Model scale | YOLO26 n → s → m, 640 px | 0.175 / 0.231 → 0.235 / 0.284 → **0.278 / 0.327**; s → m ΔAP +0.044 [+0.040, +0.049] / +0.044 [+0.039, +0.049] |
| Input resolution | YOLO26s, 640 → 960 px | 0.235 / 0.284 → **0.304 / 0.324**; ΔAP +0.070 [+0.065, +0.075] / +0.039 [+0.034, +0.044] |

**Seed-to-seed noise.** A bootstrap interval covers image sampling, not training randomness, so I
retrained YOLO26n with a different seed. AP moved by 0.001–0.002, so I treat differences under about 0.003 AP as
unresolved. Every effect reported below is many times larger.

**Optimizer.** MuSGD (SGD with Muon-style orthogonalized momentum, from YOLO26's release) adds +0.008 AP. Two
caveats: Ultralytics' `optimizer=auto` would have chosen AdamW for this schedule (MuSGD only above 10,000
iterations), and MuSGD scales the learning rate of some parameter groups, so it is not a pure like-for-like
swap. Every other run pins SGD for a uniform recipe.

**Resolution vs. capacity.** Both target the underfitting found in Part II, starting from YOLO26s at 640 px.
*Hypothesis:* if the deficit is pixels rather than model size, training at 960 px should gain more than doubling the
model at similar compute, and the gain should concentrate on small objects
([`s_resolution_scale`](results/bootstrap/s_resolution_scale.md),
[`s_resolution_scale_tiled`](results/bootstrap/s_resolution_scale_tiled.md),
[`res960_tiling`](results/bootstrap/res960_tiling.md)):

| YOLO26 | Params | GFLOPs | COCO AP, full | AP small | AP large | COCO AP, tiled | AP small, tiled | Latency, full (FP32) / tiled (FP16) |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: |
| s, 640 px | 9.96 M | 22.8 | 0.235 | 0.139 | 0.506 | 0.284 | 0.202 | 43.7 / 114.0 ms |
| **s, 960 px** | 9.96 M | 51.9 | **0.304** | **0.205** | 0.594 | 0.324 | 0.230 | 47.5 / 93.3 ms |
| m, 640 px | 21.79 M | 75.0 | 0.278 | 0.178 | **0.618** | **0.327** | **0.239** | 47.8 / 126.8 ms |

*Tiled: NMS merge, 640 px tiles (960 px tiles for the 960 px model; 640 px tiles give the same AP). Latency:
end-to-end per frame, RTX 4060, all models timed in one session (Part V).*

1. **Input resolution gives more gain per FLOP than scaling the model.** 640 → 960 px keeps the model the same size
   and gains +0.070 AP and +0.066 AP small. Doubling the model (s → m) gains +0.044 and +0.040 at 3.3× the GFLOPs.
   On full frames YOLO26s at 960 px beats YOLO26m by 0.026 AP [+0.021, +0.030]. Giving the network more input pixels
   helps small targets directly, whereas extra parameters mainly improve larger objects.
2. **Tiling stacks better with model scale than with higher training resolution.** Tiling adds +0.049 AP to both
   640 px models but only +0.020 to the 960 px model, which already sees frames at 0.48–0.71× native scale instead of
   0.32–0.47×. Tiled, the two end level: YOLO26m leads by 0.004 AP [−0.000, +0.009], with a real edge on small
   objects (+0.010).
3. **No overfitting at any size.** Both converge at epoch 49–50 with validation loss at its minimum.

The hypothesis is supported, and the per-class `test-dev` results confirm it: the 960 px model gains 46–66% AP on
the four smallest classes against 13–31% on the rest ([Final Evaluation](#final-evaluation-on-test-dev)).

**Skipped ablations.** Augmentation, learning-rate schedule, 100-epoch and 1,280 px variants are defined in
`configs/experiments.yaml` but were not trained: Part II showed the bottleneck is resolution and capacity rather
than optimisation, and 1,280 px would have cost 13–14 GPU-hours.

**Design corrections made while building the matrix**, which would otherwise have broken specific comparisons: Ultralytics' `copy_paste` is a no-op on box-only labels (replaced by MixUp); `optimizer=auto` ignores
`lr0` (every run now pins SGD); the default `max_det=300` caps recall on images with up to 461 objects (raised to
1,000); and `.load()` copied 12 pretrained tensors into the wrong layers of the P2 model (replaced by an explicit,
verified transfer).

---

## Part IV — Iterative Model Improvement

Each cycle follows *Baseline → Experimental settings → Controlled modification → Evaluation → Analysis →
Conclusion*, and each is aimed at the small-object resolution bottleneck from Part II.

### Cycle 1: slicing-aided tiled inference (adopted)

**Baseline.** YOLO26n at 640 px on full frames (one-to-many head, multi-label NMS): COCO AP 0.175.

**Justification.** At 640 px a 16 px pedestrian becomes 5–7 px. Tiles at native resolution show it at full size
to the same model, so no retraining is needed.

**Hypothesis.** Tiling raises AP, with the gain growing as objects get smaller and scenes denser, and close to zero
for large objects that the full frame already resolves.

**Experimental settings.** Same weights, same 548 `val` images, official protocol for the confidence intervals.

**Controlled modification.** Cut each frame into 640×640 tiles at native resolution with 25% (160 px) overlap,
predict all tiles in one batch, and add one full-frame pass so large objects are still seen whole. Tile boxes
touching an interior tile border are dropped (the overlap guarantees that objects under 160 px appear whole in a
neighbouring tile). Boxes are merged per class with NMS or, as a second variant, Weighted Boxes Fusion (WBF).

| Inference | COCO AP | AP50 | AP small | AP medium | AP large |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full image, 640 px | 0.175 | 0.326 | 0.091 | 0.263 | 0.435 |
| Tiled + full pass, NMS merge | 0.231 | 0.409 | 0.153 | 0.318 | **0.440** |
| **Tiled + full pass, WBF merge** | **0.236** | **0.412** | **0.156** | **0.325** | 0.439 |
| Δ NMS tiling vs. full [95% CI] | +0.059 [+0.054, +0.064] | +0.087 [+0.080, +0.095] | +0.067 [+0.060, +0.074] | | |
| Δ WBF vs. NMS merge [95% CI] | +0.005 [+0.004, +0.006] | +0.003 [+0.002, +0.004] | +0.003 [+0.002, +0.004] | | |

Recall at each mode's best-F1 operating point
([breakdown](results/qualitative/yolo26n_full_vs_tiled_nms/breakdown.md)):

| Group | Full image | Tiled | Gain |
| :--- | :---: | :---: | :---: |
| Objects < 16 px | 0.192 | 0.308 | **+0.116** |
| Objects 16–32 px | 0.459 | 0.544 | +0.085 |
| Objects 32–96 px | 0.727 | 0.760 | +0.033 |
| Objects ≥ 96 px | 0.875 | 0.884 | +0.009 |
| Dense frames (> 100 objects) | 0.417 | 0.503 | **+0.086** |
| Sparse frames (< 30 objects) | 0.616 | 0.650 | +0.034 |

**Analysis.** Most of the improvement shows up on the smallest targets and densest frames, with almost no change on
objects ≥ 96 px. Precision also goes up (0.640 → 0.678 at best F1), so the higher recall does not come at the cost of
extra false positives. Every model gains: YOLO11n and YOLOv8n 0.182 → 0.237, YOLO11s 0.227 →
0.274, YOLO26s 0.235 → 0.284, YOLO26m 0.278 → 0.327. WBF beats NMS as the merge step on every model tested
(+0.004–0.005 AP), because it averages the coordinates of overlapping boxes instead of discarding all but one.
The one cost is on large objects: AP large drops slightly for 10 of the 11 models (by 0.005–0.037), because
clipped fragments of objects wider than the 160 px overlap can survive the merge.

**Conclusion.** The results match the hypothesis, so tiled inference is adopted. It costs about 2.5× the inference
time (45 → 112 ms per frame for YOLO26n, both FP16) for up to +0.06 AP, with no retraining.

![Full image vs. tiled on the densest val frame](results/qualitative/yolo26n_full_vs_tiled_nms/panels/0000295_02400_d_0000033.jpg)

*Blue: true positive, orange: false positive, aqua: missed object, grey: ignored region. The lower row zooms in on
the densest 400×400 px window.*

### Cycle 2: stride-4 P2 detection head (not adopted)

**Baseline.** `iter_2_p2_control`: YOLO26s at 640 px with the same partial weight transfer as the P2 model.
COCO AP 0.220.

**Justification.** YOLO's smallest detection level has stride 8, so a 6 px object occupies less than one cell. A
stride-4 (P2) level gives it 1.5 cells, the architectural counterpart of tiling.

**Hypothesis.** Against a control with the same weight transfer, the P2 head raises AP on small objects, on full
frames and with tiling.

**Experimental settings.** The `s`-scale recipe (640 px, batch 8). The P2 architecture inserts layers, so only
layers 0–16 (backbone and shared top-down path) can keep pretrained weights. Comparing with a fully pretrained
YOLO26s would have tested "P2 head + re-initialised neck", so the control receives the identical transfer and the
P2 head is the only difference.

**Controlled modification.** Ultralytics' `yolo26s-p2.yaml`: detection at strides 4, 8, 16 and 32 instead of 8,
16 and 32 (9.72 M parameters, 27.3 GFLOPs vs. 22.8).

| Model | COCO AP, full | AP50 | AP small | COCO AP, tiled | AP small, tiled | Latency, full (FP32) / tiled (FP16) |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| Control (partial transfer) | 0.220 | 0.390 | 0.127 | **0.271** | 0.189 | **43.7 / 108.9 ms** |
| **P2 head (partial transfer)** | **0.234** | **0.412** | **0.144** | 0.269 | **0.199** | 49.2 / 124.5 ms |
| Δ [95% CI] | +0.014 [+0.010, +0.017] | +0.023 [+0.017, +0.027] | +0.017 [+0.012, +0.022] | −0.002 [−0.006, +0.002] | +0.009 [+0.004, +0.014] | |
| *Reference: YOLO26s, fully pretrained* | *0.235* | *0.408* | *0.139* | *0.284* | *0.202* | *43.7 / 114.0 ms* |

*Bootstrap: [`p2_head`](results/bootstrap/p2_head.md), [`p2_head_tiled`](results/bootstrap/p2_head_tiled.md).*

**Analysis.**

1. **On full frames the P2 head works as designed.** +0.014 AP, concentrated on small objects (AP small +0.017)
   and small classes (pedestrian 0.193 → 0.211, people 0.117 → 0.133, motor 0.186 → 0.208 AP50-95). Recall on
   objects under 16 px rises from 0.228 to 0.259
   ([breakdown](results/qualitative/p2_head_vs_control/breakdown.md)).
2. **With tiling the gain disappears.** In a native-resolution tile a 16 px pedestrian already spans two stride-8
   cells, so the extra level adds little. Once objects are scaled up by tiling, the stride-4 head is largely redundant.
3. **The weight transfer costs as much as the head gains.** The control is 0.015 AP below a fully pretrained
   YOLO26s, so the P2 model only catches up with it on full frames and stays 0.015 behind it tiled. A fair test
   of a pretrained P2 model would need COCO-pretrained P2 weights, which Ultralytics does not publish.

**Conclusion.** The hypothesis holds on full frames only, so the P2 head is not adopted. It helps full-frame
inference at 640 px, but it sacrifices the pretrained neck and brings nothing once tiling is used. Training at 960 px (+0.070 AP, all layers pretrained) is
the better use of the same compute.

### Cycle 3: two-model WBF ensemble (adopted)

**Baseline.** The best single model: YOLO26m at 640 px, tiled with WBF merge, COCO AP 0.332.

**Justification.** YOLO26m (more capacity, better on large objects) and YOLO26s@960 (more resolution, better on
small objects) are statistically tied but make different errors
([comparison](results/qualitative/res960_vs_scale_m/breakdown.md)). Fusing two models that disagree in different
places should beat either one.

**Hypothesis.** The fused ensemble beats the best single model by more than the 0.003 AP noise floor.

**Experimental settings.** No retraining. YOLO26m with 640 px tiles and YOLO26s@960 with 960 px tiles, both with
WBF merging; same 548 `val` images.

**Controlled modification.** Fuse the two models' detections per image with WBF (equal weights, IoU 0.60, at most
one box per model per cluster so neither model's duplicates can inflate a score;
[`scripts/ensemble_eval.py`](scripts/ensemble_eval.py)).

| Model (`val`, tiled) | COCO AP | AP50 | AP small | Official AP | Δ official AP vs. row 1 [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| YOLO26m, NMS merge | 0.327 | 0.541 | 0.239 | 0.334 | — |
| YOLO26s@960, NMS merge | 0.324 | 0.534 | 0.230 | 0.330 | −0.004 [−0.009, +0.000] |
| YOLO26m, WBF merge | 0.332 | 0.542 | 0.242 | 0.339 | +0.005 [+0.004, +0.006] |
| **Ensemble, WBF** | **0.354** | **0.570** | **0.259** | **0.361** | **+0.027 [+0.024, +0.029]** |

*Bootstrap: [`ensemble_val`](results/bootstrap/ensemble_val.md).*

**Analysis and conclusion.** The results support the hypothesis, so the ensemble is adopted for the final evaluation
and competition submission. It adds +0.022 AP over the best single model and lifts `val` AP to 2.03× the baseline.
Running two models costs at most about 220 ms per frame, the sum of the two models' tiled times in the Part V
session. Timed directly in a later session ([`results/ensemble/speed.json`](results/ensemble/speed.json)), the
complete pipeline, with both models' WBF merges and the cross-model fusion, took 132 ms per frame, less than the two
models with NMS merging timed alone in that session (147 ms, since the frame is decoded once instead of twice). The
cross-model fusion itself takes 4 ms at confidence 0.25. The GPU ran faster in that session than in Part V, so only
same-session times are compared. That cost suits offline batch evaluation or a competition submission, not
real-time video.

### Error analysis: baseline to final ensemble

At each configuration's F1-optimal confidence on `val` (548 images, 38,609 non-ignored ground-truth objects,
official protocol, IoU ≥ 0.50), moving from the 640 px YOLO26n baseline to the two-model WBF ensemble raises recall
from 46.5% (17,966 TP / 20,643 FN) to 67.8% (26,185 TP / 12,424 FN) while reducing false positives from 10,115 to
8,288 (precision 64.0% → 76.0%, F1 0.539 → 0.717;
[`results/error_analysis.json`](results/error_analysis.json),
[`scripts/plot_error_analysis.py`](scripts/plot_error_analysis.py)). Localisation errors drop by more than half
(3,537 → 1,582) as higher resolution, tiling, and box fusion tighten boxes around small objects.

![Error breakdown across study milestones](results/error_progression.png)

![Normalized detection confusion matrices: baseline vs. final ensemble](results/confusion_matrix_comparison.png)

In a detection confusion matrix, the diagonal shows per-class recall (true positives), off-diagonal cells show
cross-class confusions, the bottom row (`missed (FN)`) shows undetected ground-truth objects, and the right column
(`background (FP)`) shows unmatched false positives. The bottom-right corner (`—`) has no count because object
detection has no discrete negative bounding boxes, so true negatives (TN) are undefined.

Compared with the baseline, the ensemble recovers far more small targets (`pedestrian` 0.36 → 0.63, `motor`
0.37 → 0.64, `bicycle` 0.12 → 0.36) and doubles recall on `truck` (0.25 → 0.56) and `tricycle` (0.20 → 0.49).
Class confusion remains the largest false-positive category (4,724 of 8,288 FPs in the ensemble). The breakdown
counts it the TIDE way (Bolya et al., 2020): any false positive overlapping an object of another class at IoU ≥ 0.5.
More than half of these (2,575) are a second, wrong label on an object the ensemble also detected with its true
class, which multi-label NMS allows (a box scored as both `pedestrian` and `people`, say). The other 2,149 are
genuine mislabels of objects it missed. Only those can appear off the diagonal of the confusion matrix, which pairs
each false positive with at most one missed object, so it shows 2,058 confusions and counts the rest as background
false positives. The genuine mislabels are concentrated in VisDrone's visually similar pairs: 24% of `van` instances
are still labelled `car`, 15% of `awning-tricycle` instances are labelled `tricycle`, and 11% of `bicycle` instances
are labelled `motor`. These matrices are computed at each mode's F1-optimal threshold under the official
ignored-region protocol; the per-run matrices linked in Parts I and V use Ultralytics' fixed `conf=0.25`
validation plot.

---

## Part V — Multi-Version YOLO Comparison

Three YOLO generations at the same scale and recipe, each evaluated the same way (one-to-many head, multi-label
NMS). YOLO26n with MuSGD is included because Part III showed the optimizer matters at this scale.

### Accuracy, nano scale

| Model | mAP50-95 (Ultralytics) | COCO AP, full | AP small, full | COCO AP, tiled | AP small, tiled | Converged? |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| YOLO26n (SGD) | 0.176 | 0.175 | 0.091 | 0.231 | 0.153 | yes (best epoch 48) |
| YOLO26n (MuSGD) | 0.181 | **0.182** | **0.098** | **0.237** | 0.159 | yes (best epoch 45) |
| YOLO11n | 0.181 | **0.182** | 0.093 | **0.237** | **0.160** | still rising at epoch 50 |
| YOLOv8n | **0.182** | **0.182** | 0.094 | **0.237** | 0.157 | still rising at epoch 50 |

| Difference from YOLO26n (SGD) | ΔAP, full [95% CI] | ΔAP, tiled [95% CI] |
| :--- | :---: | :---: |
| YOLO26n, MuSGD | +0.008 [+0.005, +0.011] | +0.006 [+0.002, +0.009] |
| YOLO11n | +0.007 [+0.003, +0.011] | +0.005 [+0.002, +0.010] |
| YOLOv8n | +0.008 [+0.004, +0.012] | +0.006 [+0.002, +0.010] |

*Bootstrap: [`nano_models_full`](results/bootstrap/nano_models_full.md),
[`nano_models_tiled`](results/bootstrap/nano_models_tiled.md).*

### Accuracy, `s` scale

| Model | Params | GFLOPs | mAP50-95 (Ultralytics) | COCO AP, full | AP small, full | COCO AP, tiled | AP small, tiled |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO26s** | 9.96 M | 22.8 | **0.237** | **0.235** | **0.139** | **0.284** | **0.202** |
| YOLO11s | 9.43 M | 21.7 | 0.227 | 0.227 | 0.125 | 0.274 | 0.193 |
| Δ YOLO26s − YOLO11s [95% CI] | | | | +0.009 [+0.004, +0.013] | +0.015 [+0.009, +0.022] | +0.011 [+0.006, +0.015] | +0.011 [+0.005, +0.018] |

*Bootstrap: [`s_models`](results/bootstrap/s_models.md), [`s_models_tiled`](results/bootstrap/s_models_tiled.md).*

### Efficiency

All models timed back to back in one idle session: RTX 4060 Laptop GPU, batch 1, confidence 0.25, CUDA-synchronised
medians over 200 `val` images ([`results/speed_benchmark.md`](results/speed_benchmark.md)).

| Model | Params | GFLOPs | Checkpoint | Train time | Model time (FP32) | End-to-end (FP32) | End-to-end, tiled (FP16) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO26n, NMS head | 2.54 M | **6.1** | **5.2 MB** | 3.7 h | 33.8 ms | 43.1 ms | 111.7 ms |
| YOLO26n, NMS-free head | 2.54 M | **6.1** | **5.2 MB** | — | 31.8 ms | 41.8 ms | 98.6 ms |
| YOLO11n | 2.61 M | 6.6 | 5.2 MB | 3.1 h | 34.1 ms | 44.5 ms | 106.7 ms |
| YOLOv8n | 3.14 M | 8.8 | 6.2 MB | 3.2 h | **25.6 ms** | **34.5 ms** | **90.2 ms** |
| YOLO26s | 9.96 M | 22.8 | 19.4 MB | 4.6 h | 34.5 ms | 43.7 ms | 114.0 ms |
| YOLO11s | 9.43 M | 21.7 | 18.3 MB | 1.5 h | 30.7 ms | 39.5 ms | 100.5 ms |

*Model time: preprocessing + inference + post-processing. End-to-end adds image decoding. Train time is wall-clock
on a shared laptop GPU, so it is indicative only. The `s`, `m`, 960 px and P2 models are in
[`speed_benchmark.md`](results/speed_benchmark.md).*

**Analysis.**

1. **The generations are within 0.01 AP of each other, and the winner depends on the setup.** At nano scale with
   SGD, YOLO11n and YOLOv8n lead YOLO26n by 0.007–0.008 AP; trained with MuSGD, YOLO26n closes exactly that gap.
   At `s` scale YOLO26 leads YOLO11 by 0.009 AP and by 0.015 on small objects. A comparison at one scale alone would
   have misled in either direction.
2. **Latency is not set by GFLOPs on this GPU.** At batch 1 a laptop GPU is limited by kernel launches and clocks:
   YOLO26n, YOLO11n and YOLO26s all take 32–35 ms despite a 3.7× spread in GFLOPs, and YOLOv8n is fastest. Within
   YOLO26, the NMS-free head cuts post-processing from 3.4 to 1.3 ms per frame, and tiled frames from 5 to 17 ms
   faster depending on the model.
3. **Training dynamics differ.** YOLO26n converged by epoch 48; YOLO11n and YOLOv8n were still improving at epoch
   50, so a longer schedule would favour the older models slightly.
4. **All three make the same mistakes.** Per-class AP differs by at most 0.025 between generations. In YOLO26n's
   confusion matrix 55% of vans are labelled `car`, as are 30% of trucks, and 36–42% of pedestrians, people and
   bicycles go undetected ([YOLO26n](results/baseline_yolo26n_640/eval_val_confusion_matrix_normalized.png) ·
   [YOLO11n](results/baseline_yolo11n_640/eval_val_confusion_matrix_normalized.png) ·
   [YOLOv8n](results/cmp_yolov8n_640/eval_val_confusion_matrix_normalized.png)).

**Conclusion.** On VisDrone, switching YOLO generation makes a much smaller difference than changing how the model
sees small objects. Inference strategy (tiling, +0.05–0.06 AP), input resolution (+0.07 AP) and model scale
(+0.04–0.06 AP) each matter several times more.

---

## Final Evaluation on `test-dev`

`test-dev` (1,610 images) shares no video sequences with `train` and was not used for any decision. Absolute AP is
0.03–0.06 lower than on `val`, because `test-dev` has more ultra-tiny objects (36.4% under 16 px vs. 30.8%) and
fewer tricycles. **Every ranking and improvement found on `val` reproduces, with no reversals.**

| Model | `val`, full | `test-dev`, full | `val`, tiled | `test-dev`, tiled |
| :--- | :---: | :---: | :---: | :---: |
| YOLO26n (SGD) | 0.175 | 0.146 | 0.236 | 0.197 |
| YOLO26n (MuSGD) | 0.182 | 0.150 | 0.237 | 0.197 |
| YOLO11n | 0.182 | 0.148 | 0.237 | 0.199 |
| YOLOv8n | 0.182 | 0.148 | 0.237 | 0.197 |
| YOLO11s | 0.227 | 0.186 | 0.274 | 0.226 |
| YOLO26s | 0.235 | 0.191 | 0.284 | 0.232 |
| YOLO26m | 0.278 | 0.229 | 0.332 | 0.268 |
| YOLO26s@960 | **0.304** | **0.242** | 0.328 | 0.268 |
| **Two-model ensemble** | — | — | **0.354** | **0.290** |

*COCO AP. Tiled: WBF merge where available (YOLO26n, YOLO26m, YOLO26s@960; 960 px tiles for YOLO26s@960),
NMS merge otherwise.*

Paired bootstrap on `test-dev` ([`test_dev_tiling_wbf`](results/bootstrap/test_dev_tiling_wbf.md),
[`test_dev_models_full`](results/bootstrap/test_dev_models_full.md),
[`test_dev_final`](results/bootstrap/test_dev_final.md)), official AP:

- **Tiling** adds +0.049 [+0.046, +0.052] with NMS and +0.052 [+0.049, +0.056] with WBF.
- **Resolution beats capacity**: YOLO26s@960 gains +0.051 [+0.047, +0.055] over 640 px, against +0.038
  [+0.034, +0.041] for YOLO26m.
- **YOLO26s beats YOLO11s** by +0.005 [+0.002, +0.008].
- **The two best single models tie** (−0.001 [−0.004, +0.004]), and the **ensemble** adds +0.022
  [+0.020, +0.024] over the better one, reaching 0.293 official AP (1.99× the baseline's 0.147).
- **Resampling the 61 video sequences instead of images** widens the intervals (about 2× for the ensemble, 3.5×
  for tiling, whose gain varies most between scenes), and both gains still exclude zero: tiling +0.049
  [+0.039, +0.063] and the ensemble +0.022 [+0.017, +0.027]
  ([`test_dev_tiling_wbf_seq`](results/bootstrap/test_dev_tiling_wbf_seq.md),
  [`test_dev_final_seq`](results/bootstrap/test_dev_final_seq.md)).

![Validation vs. test-dev AP for every model](results/val_vs_testdev_comparison.png)

**Per class: size explains both the val-to-test drop and the resolution gain.** AP50-95 from Ultralytics `val`;
object sizes are for `test-dev` at 640 px input:

| Class | Share of train boxes | Median size | Below stride 8 | YOLO26n, `val` | YOLO26n, `test-dev` | YOLO26s 640 → 960 px, `test-dev` | Gain from 960 px |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| people | 7.9% | 5.4 px | 73.6% | 0.090 | 0.039 | 0.054 → 0.089 | **+66%** |
| pedestrian | 23.1% | 5.5 px | 71.1% | 0.147 | 0.085 | 0.121 → 0.176 | **+46%** |
| motor | 8.6% | 8.8 px | 42.2% | 0.146 | 0.092 | 0.125 → 0.186 | **+49%** |
| bicycle | 3.0% | 9.1 px | 41.6% | 0.032 | 0.027 | 0.048 → 0.076 | **+60%** |
| car | 42.2% | 13.4 px | 22.4% | 0.480 | 0.395 | 0.459 → 0.519 | +13% |
| tricycle | 1.4% | 13.9 px | 16.2% | 0.107 | 0.062 | 0.113 → 0.148 | +31% |
| van | 7.3% | 14.3 px | 15.3% | 0.238 | 0.182 | 0.243 → 0.314 | +29% |
| awning-tricycle | 0.9% | 15.3 px | 13.2% | 0.070 | 0.070 | 0.115 → 0.148 | +29% |
| truck | 3.8% | 22.4 px | 9.4% | 0.177 | 0.188 | 0.256 → 0.330 | +29% |
| bus | 1.7% | 24.5 px | 7.2% | 0.270 | 0.316 | 0.391 → 0.452 | +16% |

*Rows sorted by median object size. Sizes: [`results/box_sizes.json`](results/box_sizes.json); AP:
`results/<run>/eval_{val,test}.json`.*

- **Small classes drive most of the `val` → `test-dev` drop.** The four classes with median size under 10 px
  (people, pedestrian, motor, bicycle) account for 57% of the summed per-class AP lost between `val` and `test-dev`.
  People lose 57% of their AP and pedestrians 43%, while truck and bus, the largest objects, score *higher* on `test-dev`.
- **The 960 px gains concentrate in those same classes.** Training at 960 px instead of 640 px raises their `test-dev`
  AP by 46–66%, against 13–31% for every larger class. Frequency does not predict this: `pedestrian` is 23% of
  training boxes and `bus` 1.7%, yet the YOLO26n baseline scores `bus` almost four times higher (0.316 vs. 0.085 on
  `test-dev`). Target size matters much more than class frequency here.

---

## Competition Submission (`test-challenge`)

The final ensemble was run on the 1,580 unlabelled `test-challenge` images and exported in VisDrone format
(`ensemble_eval.py --split test-challenge --export`, which writes
`runs/_ensemble/m640wbf_s960wbf_i60/submission/test-challenge.zip`). Without labels, the submission was checked three
ways ([`results/challenge_audit/audit.md`](results/challenge_audit/audit.md)):

- **Format.** 1,580 files, one per image, 1,402,464 detections (every fused box down to confidence 0.001, at most
  1,000 per image), no malformed or zero-size boxes.
- **Agreement between the two models.** At confidence ≥ 0.25, 72.4% of boxes are paired one-to-one with a box from
  the other model (same class, IoU ≥ 0.5). Above that threshold the fused output averages 53 detections per image
  (median 39, maximum 386); one image has none.
- **Class balance.** Predicted class shares broadly follow the labelled splits (`car` 30.5% vs. 36–37%;
  `pedestrian` + `people` 37.5% vs. 36%). The main departures are trucks (6.2% vs. 1.9–3.5%) and people versus
  pedestrians, the same confusion seen in Part V. The frames where the two models disagree most are night-time and
  harbour scenes, which `train` barely covers.

The frame at the top of this README is one of the audit's high-agreement examples; the frames where the two models
disagree most are in [`results/challenge_audit/panels/`](results/challenge_audit/panels/).

---

## Pipeline Audit and Statistical Verification

Each part of the pipeline was checked before using its numbers in comparisons:

| Stage | Check | Result |
| :--- | :--- | :--- |
| Labels | YOLO labels vs. raw VisDrone annotations, all labelled splits | every box matches to 0.001 px |
| Splits | Video sequences shared between splits | `train`/`val` share 24 sequences (5% of `val` boxes, at least 100 frames apart; removing them moves AP by about 0.002); `test-dev` shares none |
| Training | Each run's saved arguments vs. its definition; resumed runs | intended settings everywhere; epochs continuous across resumes; no NaN losses |
| Scoring | Ultralytics' own predictions through my evaluator | 0.1760 vs. Ultralytics' 0.1759 |
| Evaluator | Ground truth fed back as predictions | AP = 1.0 in every size bucket |
| Bootstrap | Point estimates vs. `faster-coco-eval` | identical to four decimals |

**Bugs found and fixed.** The audit caught the problems below; every affected result was recomputed, and
`tests/` covers the fixes that can recur.

| Bug | Effect | Fix |
| :--- | :--- | :--- |
| Inference used single-label NMS while Ultralytics `val` uses multi-label | Full-frame AP 0.017 too low; falsely credited YOLO26's NMS-free head with a gain and misranked the nano models | Multi-label NMS by default; all runs re-evaluated |
| `.load()` copied 12 tensors into the wrong layers of the P2 model | Would have corrupted cycle 2 | Explicit, verified layer transfer (caught before training) |
| Queue watchdog mistook the training process for a competing job | P2 run paused seven times (time lost, results unaffected) | Watchdog counts only other processes |
| WBF averaged confidence scores within a cluster | WBF looked worse than NMS (0.214 vs. 0.229 on 100 images) | Keep the cluster's maximum score; WBF now wins on every model |
| Speed benchmark omitted the tile merge and used `max_det=300` | Tiled latency understated | Fixed; all models re-timed in one session |
| Sub-pixel boxes rounded to zero width in the submission export | 85 invalid rows in the zip | Export drops boxes that round to zero size |
| Older bootstrap reports printed the one-sided share of Δ ≤ 0 as `p=`; newer ones printed `p=0.000` | 14 reports showed `p=1.000` for clear differences; a resampling p-value cannot be 0 | One two-sided p-value with the +1 correction in all 21 reports (no resampling rerun needed) |
| Consensus audit let several boxes from one model match the same box from the other | `test-challenge` agreement overstated (74.0% vs. 72.4%) | One-to-one matching |
| Ensemble latency was the sum of the two models' NMS-merged times | The WBF merges were never timed | Full pipeline timed directly; the sum is an upper bound |

**Statistics.** `scripts/bootstrap_ci.py` resamples images 1,000 times and scores all prediction sets on the same
resamples (a paired bootstrap), reporting 95% percentile intervals and two-sided p-values. The p-values use the +1
correction of Phipson & Smyth (2010), so with 1,000 resamples the smallest reportable value is 0.002 rather than an
impossible 0. Because frames come from video sequences (76 in `val`, 61 in `test-dev`), the key comparisons were
repeated with a sequence-level bootstrap: intervals on the differences widen by 0.9–3.7×, and every conclusion
holds on both splits
([`yolo26n_full_vs_tiled_seq`](results/bootstrap/yolo26n_full_vs_tiled_seq.md),
[`best_models_tiled_seq`](results/bootstrap/best_models_tiled_seq.md),
[`test_dev_tiling_wbf_seq`](results/bootstrap/test_dev_tiling_wbf_seq.md),
[`test_dev_final_seq`](results/bootstrap/test_dev_final_seq.md)). The official protocol ignores detections
inside annotated ignored regions; it raises AP by 0.002–0.007 and changes no ranking.

---

## Limitations and Future Work

- **One training seed per configuration.** The seed-noise control measured 0.001–0.002 AP on one model; larger
  models were not re-seeded.
- **Hardware differences.** The 960 px and `m` runs trained on a Tesla T4 at batch 4 (BatchNorm statistics over 4
  images instead of 8). The effect is expected to be small next to their +0.04–0.07 AP gains, but it was not
  measured.
- **Optimizer coverage.** MuSGD was tested only on YOLO26n, so "each generation with its best optimizer" is half
  tested.
- **Large objects under tiling.** Fragments of objects wider than the tile overlap can survive the merge; keeping
  only full-frame boxes above a size threshold is an untested fix.
- **Not explored:** 1,280 px training, a COCO-pretrained P2 model, longer schedules, and test-time augmentation on
  top of tiling.
- **Latency** was measured on a laptop GPU at batch 1, where it is bound by kernel launches; a server GPU or
  TensorRT export would rank the models differently.
- **The local training queue is Windows-only.** `scripts/run_queue.py` reads free memory through the Windows API
  and stops jobs with `taskkill`; on Linux or macOS these calls would need `psutil`. Training a single run
  (`scripts/train.py`) and the Colab notebook are unaffected.

---

## Repository Layout

```text
.
├── configs/
│   ├── visdrone.yaml           # Ultralytics dataset configuration
│   ├── experiments.yaml        # Every experiment: shared defaults and per-run overrides
│   └── queue.yaml              # Training order (local queue and Colab runs)
├── colab/train_on_colab.ipynb  # Crash-safe Colab training with checkpoints on Google Drive
├── docs/                       # Project brief, pipeline and architecture notes, experiment plan
├── scripts/
│   ├── download_resources.py   # VisDrone splits (YOLO labels + raw annotations) and pretrained weights
│   ├── audit_dataset.py        # Label integrity, class balance, object scale and density
│   ├── train.py                # Train one named experiment
│   ├── run_queue.py            # Unattended, resumable training queue
│   ├── postprocess_run.py      # Every evaluation step for a finished run
│   ├── analyze_runs.py         # Loss and metric curves, fitting diagnosis, results table
│   ├── evaluate.py             # Ultralytics metrics, per-class AP, confusion matrix
│   ├── predict_eval.py         # Full-frame, tiled, NMS-free and TTA inference; COCO scoring; export
│   ├── ensemble_eval.py        # Multi-model WBF fusion, scoring, export and consensus audit
│   ├── benchmark_speed.py      # Single-session latency benchmark (models, or the full ensemble pipeline)
│   ├── bootstrap_ci.py         # Paired image- and sequence-level bootstrap confidence intervals
│   ├── qualitative.py          # Comparison panels; recall by size, density, occlusion and class
│   ├── plot_summary.py         # Accuracy-latency and val-vs-test-dev plots
│   ├── plot_box_sizes.py       # Object size at the network input vs. detection stride
│   └── plot_error_analysis.py  # TP/FP/FN progression and baseline-vs-ensemble confusion matrices
├── src/visdrone_yolo/          # Paths, experiment resolution, COCO evaluation, tiled inference
├── tests/                      # Regression tests for WBF, ignored regions, bootstrap p-values, consensus
├── results/
│   ├── <run>/                  # Curves, fitting diagnosis, metrics, COCO evaluations, latency
│   ├── bootstrap/              # Every confidence interval quoted in this README
│   ├── qualitative/            # Error breakdowns and side-by-side panels
│   ├── ensemble/               # Ensemble COCO evaluations and measured pipeline latency (speed.json)
│   ├── challenge_audit/        # test-challenge submission audit
│   ├── experiments_table.md    # One row per training run
│   ├── speed_benchmark.md      # Latency for every model and mode
│   ├── dataset_audit.json      # Dataset statistics
│   ├── box_sizes.json          # Object sizes at 640 and 960 px input, per split and class
│   └── error_analysis.json     # Milestone TP/FP/FN counts and normalized confusion matrices
├── pyproject.toml, uv.lock     # Pinned environment (Python 3.12, PyTorch CUDA 12.8, Ultralytics)
└── README.md
```

Further notes: [`docs/project_brief.md`](docs/project_brief.md) (course requirements),
[`docs/architecture_and_pipeline.md`](docs/architecture_and_pipeline.md) (pipeline, compute budget, YOLO26 vs. YOLO11
vs. YOLOv8 architecture), [`docs/experiment_plan.md`](docs/experiment_plan.md) (experiment matrix and protocol).

---

## References

- Ultralytics, [YOLO26](https://docs.ultralytics.com/models/yolo26/), [YOLO11](https://docs.ultralytics.com/models/yolo11/)
  and [YOLOv8](https://docs.ultralytics.com/models/yolov8/) documentation; [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics).
- P. Zhu et al., "Detection and Tracking Meet Drones Challenge," *IEEE TPAMI*, 2021.
  [VisDrone dataset](https://github.com/VisDrone/VisDrone-Dataset).
- F. C. Akyon, S. O. Altinuc, A. Temizel, "Slicing Aided Hyper Inference and Fine-tuning for Small Object
  Detection" (SAHI), *IEEE ICIP*, 2022.
- R. Solovyev, W. Wang, T. Gabruseva, "Weighted Boxes Fusion: Ensembling Boxes from Different Object Detection
  Models," *Image and Vision Computing*, 2021.
- T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," *ECCV*, 2014.
- D. Bolya, S. Foley, J. Hays, J. Hoffman, "TIDE: A General Toolbox for Identifying Object Detection Errors,"
  *ECCV*, 2020.
- B. Phipson, G. K. Smyth, "Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations
  Are Randomly Drawn," *Statistical Applications in Genetics and Molecular Biology*, 2010.

---

## AI Disclosure

AI tools were used to verify results and analysis, to help develop some of the code, and to proofread and edit
this README and the documentation in `docs/`.
