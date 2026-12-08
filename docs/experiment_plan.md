# Experimental Plan & Verification Protocol

All experiments use a fixed random seed (`seed=42`), deterministic dataset splits, and strict separation between `val` (model selection and loss analysis) and `test-dev` (final unbiased holdout evaluation).

## 1. Part I — Baseline Models

- **Primary Baseline:** `yolo26n.pt` @ `imgsz=640`, `epochs=50`, `batch=16`, default Ultralytics recipe.
- **Secondary Reference Baseline:** `yolo11n.pt` @ `imgsz=640`, `epochs=50`, `batch=16` (establishes a direct baseline across the two assignment-recommended families).
- **Recorded Metrics:** Per-epoch `train/box_loss`, `train/cls_loss`, `train/dfl_loss` (where applicable), `val/box_loss`, `val/cls_loss`, `mAP@0.50`, `mAP@0.50:0.95`, Precision, Recall, F1, per-class AP, and GPU training time.

## 2. Part II — Loss Curve & Fitting Diagnostic Rubric

For each baseline and major experiment, plot `train` vs. `val` loss components side by side and diagnose:

1. **Convergence behavior:** Smoothness and rate of decay (e.g., comparing YOLO26's MuSGD vs. YOLO11's SGD/AdamW), plus step-change effects when mosaic augmentation turns off (`close_mosaic`).
2. **Overfitting signals:** Widening gap `val_loss - train_loss` or rising `val_loss` while `train_loss` continues dropping, analyzed in relation to **dataset size** (`6,471` training images across `10` imbalanced classes, where rare classes like `awning-tricycle` and `tricycle` have far fewer examples) and **model capacity** (`n` vs. `s` vs. `m` parameter counts).
3. **Underfitting signals:** High plateau in both `train_loss` and `val_loss`, analyzed in relation to insufficient spatial resolution (`640` vs. `960/1280` for tiny targets), limited model capacity (`n` under-representing dense scenes), or excessive regularization/augmentation.

## 3. Part III — Structured Controlled Experiments

Each round holds all other variables fixed and modifies one axis (defined in [configs/experiments.yaml](../configs/experiments.yaml)). Axes 1, 2 (640 vs. 960) and 4 were trained, together with a seed-noise control (`seed1_yolo26n_640`); axis 3, axis 5 and 1280 px were pruned because Part II located the bottleneck in resolution and capacity rather than optimisation (see the README, Part III).

1. **Model Capacity:** `yolo26n` vs. `yolo26s` vs. `yolo26m` at `imgsz=640`.
2. **Input Resolution:** `640` vs. `960` using `yolo26s` (quantifying small-object gain vs. VRAM/throughput cost). `1280` is defined but not trained (13–14 GPU-hours).
3. **Data Augmentation Strategy (pruned):** Default mosaic vs. mosaic + MixUp (`0.15`) vs. reduced mosaic (`0.5`).
   - *Design note:* Ultralytics `copy_paste` only pastes instance segments and returns early when an image has none, so on box-only VisDrone labels it is a silent no-op. MixUp works on box labels and replaces it as the "stronger" strategy.
4. **Optimizer:** SGD (`lr0=0.01`, used for every other run) vs. MuSGD on `yolo26n` at `640`.
   - *Design note:* runs pin `optimizer: SGD`. Ultralytics' `optimizer=auto` ignores `lr0` and switches between AdamW (`lr=0.000714`, under 10k iterations, i.e. our 50-epoch runs) and MuSGD (`lr=0.01`, the 100-epoch run), which would confound the LR, epoch, and cross-family comparisons.
5. **Learning Rate Schedule & Horizon (pruned):** Cosine LR vs. linear LR, `50` vs. `100` epochs with early-stopping patience.

## 4. Part IV — Iterative Model Improvement Cycle

Every cycle follows the required causal structure:

> **Baseline -> Experimental Settings -> Controlled Modification -> Evaluation -> Analysis -> Conclusion**

Cycles, numbered as in the README:

1. **Cycle 1 (adopted) — Tiled Inference & WBF:** Apply overlapping patch slicing (`640×640` or `960×960`, 25% overlap) + NMS or Weighted Boxes Fusion and verify recall/precision trade-offs on `val` and `test-dev`.
   - *Implementation (`scripts/predict_eval.py --tiled`):* tiles are predicted in one GPU batch at native pixel scale, plus one full-image pass for large objects. Tile boxes touching an interior tile border are dropped (for objects smaller than `overlap * slice_size`, i.e., `160 px` at `640 px` / 25% overlap, the overlap guarantees the whole object appears in a neighbouring tile; larger objects rely on the full-frame pass). Boxes are merged per class with NMS or WBF (`score_mode="max"` for single-model tiled merging), and `--merge nms|wbf` is itself a controlled variable.
2. **Cycle 2 (not adopted) — Architectural Small-Object Enhancement (P2 Stride-4 Head):** `yolo26s-p2.yaml` vs. a matched control `yolo26s.yaml` at 640 px, both transferring exactly layers 0–16 (backbone + shared top-down path) from `yolo26s.pt` and training the rest from scratch (`scripts/train.py: partial_transfer_model`). Ultralytics' index-based `.load()` is avoided: for the P2 model it copies 12 tensors into semantically different layers.
3. **Cycle 3 (adopted) — Multi-Model WBF Ensemble:** Fuse the two complementary top detectors (`yolo26m@640` tiled-640 WBF + `yolo26s@960` tiled-960 WBF) using `wbf_ensemble` (`scripts/ensemble_eval.py`, `iou_thr=0.60`), validated on `val`, verified on held-out `test-dev`, and exported for `test-challenge`.

A regularization / overfitting-control cycle (`iter_1_regularization_control`) is defined but was not run: Part II found no overfitting in any of the 11 runs (validation loss at its minimum in epoch 49 or 50), so it would target a problem the models do not have.

## 5. Part V — Multi-Version YOLO Comparison

Benchmark matched capacities (`n` and `s`) across **YOLOv8**, **YOLO11**, and **YOLO26** on identical splits and epochs, reporting:

- `mAP@0.50`, `mAP@0.50:0.95`, Precision, Recall, per-class AP
- Parameter count, checkpoint size (MB), GFLOPs
- Training wall-clock time on RTX 4060
- **End-to-end inference latency (ms/img and FPS) in FP32 and FP16 (full-frame and tiled):** single-session CUDA-synchronised medians on the local RTX 4060 Laptop GPU (`scripts/benchmark_speed.py`)
- Normalized confusion matrices highlighting inter-class confusions (e.g., `pedestrian` vs. `people`, `car` vs. `van`, `tricycle` vs. `awning-tricycle`)

## 6. Advanced Verification & Extra-Credit Track

1. **COCO Size-Stratified Metrics (`AP_s`, `AP_m`, `AP_l`) & Error Decomposition:** Evaluate with `faster-coco-eval` to prove improvements actually come from `< 32×32` px small targets and quantify localization vs. classification vs. missed-object errors. *(Implemented: `predict_eval.py` for AP by size under both protocols; `qualitative.py` for recall by size, occlusion and class and false-positive causes.)*
2. **Crowd-Density & Occlusion Stratification:** Group `val` / `test-dev` images by ground-truth object density (sparse / medium / dense) and VisDrone raw occlusion level (`no`, `partial`, `heavy`) to empirically test whether YOLO26's NMS-free head outperforms NMS-based models in crowded frames. *(Implemented in `qualitative.py`: recall by density bucket, sparse <30 / medium 30-100 / dense >100 objects per image, and by occlusion level.)*
3. **Statistical Rigor (Holdout + Bootstrap CIs):** Keep `test-dev` completely untouched during tuning and compute 1,000× image-level (plus video-sequence cluster) paired bootstrap 95% confidence intervals and two-sided p-values for AP differences (`scripts/bootstrap_ci.py`, reproducing `faster-coco-eval` to 4 decimals).
4. **Unlabeled `testset-challenge` Self-Verification:** Audit `test-challenge` ensemble predictions (`scripts/ensemble_eval.py --audit-dir`) via cross-model IoU ≥ 0.50 consensus (`yolo26m@640` vs. `yolo26s@960`), per-image detection distributions, class-frequency alignment against `val`/`test-dev` ground truth, and visual overlays of highest-agreement and highest-disagreement frames.
