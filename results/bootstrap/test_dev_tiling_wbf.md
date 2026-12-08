Paired image-level bootstrap: 1000 replicates over 1610 test images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| baseline_yolo26n_640:full | 0.1472 [0.1421, 0.1536] | 0.2739 [0.2652, 0.2858] | 0.0652 [0.0618, 0.0705] |
| baseline_yolo26n_640:tiled640_o25_nms | 0.1959 [0.1903, 0.2030] | 0.3517 [0.3425, 0.3632] | 0.1163 [0.1118, 0.1234] |
| baseline_yolo26n_640:tiled640_o25_wbf | 0.1992 [0.1935, 0.2064] | 0.3542 [0.3451, 0.3662] | 0.1184 [0.1139, 0.1258] |

**Differences vs baseline_yolo26n_640:full** (two-sided bootstrap p-value in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| baseline_yolo26n_640:tiled640_o25_nms | +0.0487 [+0.0457, +0.0524] (p=0.002) | +0.0777 [+0.0721, +0.0829] (p=0.002) | +0.0511 [+0.0474, +0.0552] (p=0.002) |
| baseline_yolo26n_640:tiled640_o25_wbf | +0.0520 [+0.0490, +0.0556] (p=0.002) | +0.0803 [+0.0744, +0.0855] (p=0.002) | +0.0532 [+0.0496, +0.0575] (p=0.002) |
