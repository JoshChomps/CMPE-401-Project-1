Paired sequence-cluster bootstrap: 1000 replicates over 61 video sequences (cluster bootstrap), official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| baseline_yolo26n_640:full | 0.1472 [0.1290, 0.1811] | 0.2739 [0.2442, 0.3299] | 0.0652 [0.0526, 0.0861] |
| baseline_yolo26n_640:tiled640_o25_nms | 0.1959 [0.1732, 0.2328] | 0.3517 [0.3167, 0.4102] | 0.1163 [0.1005, 0.1485] |
| baseline_yolo26n_640:tiled640_o25_wbf | 0.1992 [0.1761, 0.2357] | 0.3542 [0.3190, 0.4136] | 0.1184 [0.1025, 0.1517] |

**Differences vs baseline_yolo26n_640:full** (two-sided bootstrap p-value in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| baseline_yolo26n_640:tiled640_o25_nms | +0.0487 [+0.0386, +0.0634] (p=0.002) | +0.0777 [+0.0600, +0.0982] (p=0.002) | +0.0511 [+0.0435, +0.0704] (p=0.002) |
| baseline_yolo26n_640:tiled640_o25_wbf | +0.0520 [+0.0418, +0.0658] (p=0.002) | +0.0803 [+0.0624, +0.1011] (p=0.002) | +0.0532 [+0.0455, +0.0731] (p=0.002) |
