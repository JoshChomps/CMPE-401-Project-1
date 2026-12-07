| Run | Model | imgsz | epochs | batch | mAP50 | mAP50-95 | P | R | best ep | hours | diagnosis |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_yolo11n_640 | yolo11n.pt | 640 | 50 | 16 | 0.323 | 0.181 | 0.440 | 0.334 | 50 | 3.059 (*) | not converged |
| baseline_yolo26n_640 | yolo26n.pt | 640 | 50 | 16 | 0.320 | 0.175 | 0.428 | 0.335 | 48 | 3.664 (*) | converging normally |
| cmp_yolo11s_640 | yolo11s.pt | 640 | 50 | 8 | 0.390 | 0.227 | 0.502 | 0.388 | 46 | 1.521 | mild generalization plateau |
| cmp_yolov8n_640 | yolov8n.pt | 640 | 50 | 16 | 0.324 | 0.181 | 0.443 | 0.331 | 50 | 3.174 (*) | not converged |
| iter_2_p2_control | yolo26s (partial) | 640 | 50 | 8 | 0.388 | 0.222 | 0.512 | 0.387 | 49 | 2.022 | mild generalization plateau |
| iter_2_p2_small_object_head | yolo26s-p2 | 640 | 50 | 8 | 0.400 | 0.232 | 0.512 | 0.395 | 42 | 14.188 (*) | converging normally |
| opt_musgd_yolo26n_640 | yolo26n.pt | 640 | 50 | 16 | 0.329 | 0.180 | 0.441 | 0.342 | 45 | 1.975 (*) | mild generalization plateau |
| res_yolo26s_960 | yolo26s.pt | 960 | 50 | 4 | 0.502 | 0.306 | 0.591 | 0.482 | 49 | 4.996 (T4,*) | mild generalization plateau |
| scale_yolo26m_640 | yolo26m.pt | 640 | 50 | 4 | 0.465 | 0.279 | 0.587 | 0.444 | 50 | 4.453 (T4,*) | mild generalization plateau |
| scale_yolo26s_640 | yolo26s.pt | 640 | 50 | 8 | 0.403 | 0.235 | 0.527 | 0.394 | 45 | 4.59 (*) | mild generalization plateau |
| seed1_yolo26n_640 | yolo26n.pt | 640 | 50 | 16 | 0.318 | 0.174 | 0.430 | 0.330 | 48 | 1.269 | converging normally |

*`T4`: trained on Google Colab Tesla T4 (all others on local RTX 4060). `*`: wall-clock hours include watchdog pauses/resumes or system sleep spikes.*
