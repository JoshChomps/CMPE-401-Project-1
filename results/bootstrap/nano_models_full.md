Paired image-level bootstrap: 1000 replicates over 548 val images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| baseline_yolo26n_640:full_nmsfree | 0.1742 [0.1666, 0.1831] | 0.3205 [0.3093, 0.3330] | 0.0942 [0.0900, 0.1013] |
| baseline_yolo11n_640:full | 0.1683 [0.1594, 0.1781] | 0.2989 [0.2855, 0.3131] | 0.0829 [0.0778, 0.0903] |
| cmp_yolov8n_640:full | 0.1681 [0.1597, 0.1779] | 0.3002 [0.2873, 0.3148] | 0.0850 [0.0797, 0.0918] |

**Differences vs baseline_yolo26n_640:full_nmsfree** (share of replicates with delta <= 0 in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| baseline_yolo11n_640:full | -0.0059 [-0.0102, -0.0020] (p=0.998) | -0.0216 [-0.0285, -0.0147] (p=1.000) | -0.0113 [-0.0152, -0.0074] (p=1.000) |
| cmp_yolov8n_640:full | -0.0061 [-0.0111, -0.0015] (p=0.995) | -0.0203 [-0.0273, -0.0132] (p=1.000) | -0.0092 [-0.0145, -0.0051] (p=1.000) |
