# Project Brief: CMPE 401 Instructor-Defined Project 1

**Title:** Design, Optimization, and Comparative Evaluation of Modern YOLO Models for Real-World Object Detection

## 1. Objectives

This project builds a reproducible experimental pipeline for real-time aerial object detection using **YOLO26** and **YOLO11** on **VisDrone2019-DET**:

1. Understand the modern YOLO object detection pipeline (backbone, neck, detection head, loss formulation, and label assignment).
2. Fine-tune modern YOLO models on a dense, small-object aerial benchmark.
3. Design and execute controlled experiments isolating single variables.
4. Analyze training vs. validation loss dynamics and convergence behavior.
5. Diagnose overfitting and underfitting with explicit reference to dataset size and model capacity.
6. Perform theory-driven iterative model improvements (`Baseline -> Experimental Settings -> Controlled Modification -> Evaluation -> Analysis -> Conclusion`).
7. Compare multiple YOLO generations quantitatively (Optional Part V, included in our full protocol).
8. Publish reproducible code, configurations, and results via GitHub.

## 2. Dataset: VisDrone2019-DET (Task 1: Object Detection in Images)

Collected by the AISKYEYE team at Tianjin University from drone-mounted cameras across diverse urban and suburban scenes.

- **Key challenges:** Very high object density, extreme dominance of small and ultra-small targets (`< 32×32` px), heavy occlusion, motion blur, and strong class imbalance.
- **10 evaluated categories:** `pedestrian` (0), `people` (1), `bicycle` (2), `car` (3), `van` (4), `truck` (5), `tricycle` (6), `awning-tricycle` (7), `bus` (8), `motor` (9).
- **Ignored labels:** VisDrone raw class `0` (`ignored regions`) and class `11` (`others`), as well as `score == 0` entries, are excluded during YOLO label conversion.
- **Splits:**
  - `train`: 6,471 labeled images
  - `val`: 548 labeled images (used for validation loss curves & hyperparameter selection)
  - `test-dev` (`test`): 1,610 labeled images (untouched holdout for final unbiased evaluation)
  - `test-challenge`: 1,580 unlabeled images (competition evaluation set; strong performance backed by rigorous justification qualifies for exceeding expectations)

## 3. Required Deliverables Mapping

| Section | Requirement | Primary Artifacts |
| --- | --- | --- |
| **Part I — Baseline Model** | Train YOLOv11 or YOLO26 baseline; record train/val loss, mAP, Precision, Recall | `runs/`, `results/` baseline metrics & plots |
| **Part II — Loss Curve & Fitting Analysis** | Plot train vs. val loss; diagnose convergence, overfitting, underfitting referencing dataset size & model capacity | Loss curve plots & fitting diagnosis report |
| **Part III — Structured Experimental Design** | At least one round of controlled experiments (scale, resolution, augmentation, LR schedule, batch size, epochs) | `configs/experiments.yaml` + quantitative ablation tables |
| **Part IV — Iterative Model Improvement** | At least one deep-learning improvement cycle with comparison table, discussion, and justification | Iteration logs & ablation deltas |
| **Part V — Multi-Version Comparison (Optional)** | Compare YOLO26 / YOLO11 against YOLOv8 (or YOLOv5/v9/v10) across accuracy, size, speed, confusion matrix | Unified benchmark table & Pareto plot |
| **Competition (`testset-challenge`)** | Generate and verify predictions on the unannotated `test-challenge` split | Prediction export, visual overlays & consensus checks |
