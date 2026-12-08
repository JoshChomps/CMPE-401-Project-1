# Unlabeled Self-Verification Audit (`test-challenge`, 1580 images)

Cross-model consensus between `scale_yolo26m_640:tiled640_o25_wbf` and `res_yolo26s_960:tiled960_o25_wbf` at `conf >= 0.25` (one-to-one same-class pairs at IoU >= 0.50):

- `scale_yolo26m_640:tiled640_o25_wbf` boxes: 93,835 (69.8% matched by B)
- `res_yolo26s_960:tiled960_o25_wbf` boxes: 87,324 (75.1% matched by A)
- Combined IoU >= 0.50 consensus rate: **72.4%**
- Fused detections/image at `conf >= 0.25`: mean **53.3**, median **39.0**, p90 **112.1**, max **386**, images with none **1**

## Class Distribution Check (Preds vs. Reference Ground Truth)

| Class | Pred Count | Pred % | val GT % | test-dev GT % |
|---|---:|---:|---:|---:|
| pedestrian | 27,817 | 33.03% | 22.82% | 27.97% |
| people | 3,745 | 4.45% | 13.22% | 8.49% |
| bicycle | 2,128 | 2.53% | 3.32% | 1.73% |
| car | 25,663 | 30.47% | 36.29% | 37.38% |
| van | 4,963 | 5.89% | 5.10% | 7.68% |
| truck | 5,253 | 6.24% | 1.94% | 3.54% |
| tricycle | 3,367 | 4.00% | 2.70% | 0.71% |
| awning-tricycle | 1,389 | 1.65% | 1.37% | 0.80% |
| bus | 907 | 1.08% | 0.65% | 3.91% |
| motor | 8,980 | 10.66% | 12.61% | 7.78% |
