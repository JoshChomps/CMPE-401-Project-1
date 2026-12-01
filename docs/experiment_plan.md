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

Each round holds all other variables fixed and modifies one axis (defined in [configs/experiments.yaml](../configs/experiments.yaml)):

1. **Model Capacity:** `yolo26n` vs. `yolo26s` vs. `yolo26m` at `imgsz=640`.
2. **Input Resolution:** `640` vs. `960` vs. `1280` using `yolo26s` (quantifying small-object gain vs. VRAM/throughput cost).
3. **Data Augmentation Strategy:** Default mosaic vs. copy-paste small-object oversampling vs. reduced mosaic.
4. **Learning Rate Schedule & Horizon:** Cosine LR vs. linear LR, `50` vs. `100` epochs with early-stopping patience.

## 4. Part IV — Iterative Model Improvement Cycle

Every cycle follows the required causal structure:

> **Baseline -> Experimental Settings -> Controlled Modification -> Evaluation -> Analysis -> Conclusion**

Planned cycles:

1. **Iteration 1 — Regularization & Overfitting Control:** Tune `weight_decay`, `warmup_epochs`, `close_mosaic`, and `copy_paste` based on Part II fitting diagnostics to narrow the train/val gap and boost rare-class recall.
2. **Iteration 2 — Architectural Small-Object Enhancement (P2 Stride-4 Head):** Introduce a custom YOLO YAML adding a P2 (`stride=4`) detection layer so `< 32×32` px objects retain high-resolution feature maps.
3. **Iteration 3 — High-Resolution Tiled Inference (SAHI) & WBF:** Apply overlapping patch slicing (`640×640`, 25% overlap) + Weighted Boxes Fusion at inference time and verify recall/precision trade-offs on `val` and `test-dev`.

## 5. Part V — Multi-Version YOLO Comparison

Benchmark matched capacities (`n` and `s`) across **YOLOv8**, **YOLO11**, and **YOLO26** on identical splits and epochs, reporting:

- `mAP@0.50`, `mAP@0.50:0.95`, Precision, Recall, per-class AP
- Parameter count, checkpoint size (MB), GFLOPs
- Training wall-clock time on RTX 4060
- End-to-end inference latency (ms/img and FPS) in FP32, FP16, and ONNX
- Normalized confusion matrices highlighting inter-class confusions (e.g., `pedestrian` vs. `people`, `car` vs. `van`, `tricycle` vs. `awning-tricycle`)

## 6. Advanced Verification & Extra-Credit Track

1. **COCO Size-Stratified Metrics (`AP_s`, `AP_m`, `AP_l`) & Error Decomposition:** Evaluate with `faster-coco-eval` to prove improvements actually come from `< 32×32` px small targets and quantify localization vs. classification vs. missed-object errors.
2. **Crowd-Density & Occlusion Stratification:** Group `val` / `test-dev` images by ground-truth object density (sparse / medium / dense) and VisDrone raw occlusion level (`no`, `partial`, `heavy`) to empirically test whether YOLO26's NMS-free head outperforms NMS-based models in crowded frames.
3. **Statistical Rigor (Holdout + Bootstrap CIs):** Keep `test-dev` completely untouched during tuning and compute 1,000× image-level bootstrap 95% confidence intervals for mAP differences between iterations.
4. **Unlabeled `testset-challenge` Self-Verification:** Because `test-challenge` has no public ground truth, audit predictions using cross-model consensus (IoU agreement between top diverse models), confidence calibration distributions, and visual overlays of high-disagreement frames.
