Single-session RTX 4060 batch-1 medians (deployment single-label NMS, `conf=0.25`, `max_det=1000`, CUDA-synchronised).

| Run | imgsz | FP32 model (ms) | FP32 e2e (ms) | FP16 model (ms) | FP16 e2e (ms) | Tiled-640 FP16 e2e (ms) | Extra |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline_yolo26n_640 (nms) | 640 | 33.75 | 43.09 | 36.52 | 44.96 | 111.7 |  |
| baseline_yolo26n_640 (nmsfree) | 640 | 31.78 | 41.81 | 36.05 | 45.34 | 98.63 |  |
| baseline_yolo11n_640 | 640 | 34.05 | 44.5 | 32.85 | 41.36 | 106.67 | |
| cmp_yolov8n_640 | 640 | 25.63 | 34.52 | 27.34 | 36.3 | 90.23 | |
| scale_yolo26s_640 (nms) | 640 | 34.47 | 43.72 | 34.4 | 42.54 | 114.02 |  |
| scale_yolo26s_640 (nmsfree) | 640 | 34.93 | 43.99 | 35.09 | 43.91 | 97.19 |  |
| cmp_yolo11s_640 | 640 | 30.74 | 39.46 | 31.71 | 40.06 | 100.51 | |
| iter_2_p2_control (nms) | 640 | 34.72 | 43.68 | 35.74 | 44.96 | 108.88 |  |
| iter_2_p2_control (nmsfree) | 640 | 33.28 | 42.05 | 34.09 | 42.58 | 99.3 |  |
| iter_2_p2_small_object_head (nms) | 640 | 40.71 | 49.16 | 42.72 | 51.2 | 124.49 |  |
| iter_2_p2_small_object_head (nmsfree) | 640 | 40.7 | 49.95 | 43.7 | 51.93 | 119.08 |  |
| res_yolo26s_960 (nms) | 960 | 37.82 | 47.53 | 38.27 | 47.24 | 112.15 | tiled960=93.25ms |
| res_yolo26s_960 (nmsfree) | 960 | 34.53 | 43.35 | 39.68 | 49.56 | 100.8 |  |
| scale_yolo26m_640 (nms) | 640 | 38.84 | 47.75 | 38.42 | 47.54 | 126.81 |  |
| scale_yolo26m_640 (nmsfree) | 640 | 36.95 | 46.34 | 38.97 | 48.23 | 114.02 |  |
