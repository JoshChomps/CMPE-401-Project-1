Paired image-level bootstrap: 1000 replicates over 548 val images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| baseline_yolo26n_640:full | 0.1777 [0.1699, 0.1868] | 0.3341 [0.3222, 0.3469] | 0.0943 [0.0900, 0.1014] |
| baseline_yolo26n_640:full_nmsfree | 0.1742 [0.1666, 0.1831] | 0.3205 [0.3093, 0.3330] | 0.0942 [0.0900, 0.1013] |
| baseline_yolo26n_640:full_nmsfree_nms70 | 0.1762 [0.1688, 0.1852] | 0.3294 [0.3182, 0.3421] | 0.0951 [0.0908, 0.1022] |
| baseline_yolo26n_640:full_single | 0.1605 [0.1529, 0.1693] | 0.2939 [0.2814, 0.3072] | 0.0825 [0.0783, 0.0893] |

**Differences vs baseline_yolo26n_640:full** (two-sided bootstrap p-value in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| baseline_yolo26n_640:full_nmsfree | -0.0036 [-0.0054, -0.0012] (p=0.004) | -0.0136 [-0.0168, -0.0098] (p=0.002) | -0.0000 [-0.0017, +0.0017] (p=0.893) |
| baseline_yolo26n_640:full_nmsfree_nms70 | -0.0015 [-0.0035, +0.0008] (p=0.194) | -0.0048 [-0.0079, -0.0006] (p=0.022) | +0.0008 [-0.0009, +0.0026] (p=0.440) |
| baseline_yolo26n_640:full_single | -0.0172 [-0.0189, -0.0157] (p=0.002) | -0.0402 [-0.0433, -0.0373] (p=0.002) | -0.0117 [-0.0140, -0.0103] (p=0.002) |
