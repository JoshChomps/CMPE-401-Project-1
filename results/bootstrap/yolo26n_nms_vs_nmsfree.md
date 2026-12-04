Paired image-level bootstrap: 1000 replicates over 548 val images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| baseline_yolo26n_640:full | 0.1777 [0.1699, 0.1868] | 0.3341 [0.3222, 0.3469] | 0.0943 [0.0900, 0.1014] |
| baseline_yolo26n_640:full_nmsfree | 0.1742 [0.1666, 0.1831] | 0.3205 [0.3093, 0.3330] | 0.0942 [0.0900, 0.1013] |
| baseline_yolo26n_640:full_nmsfree_nms70 | 0.1762 [0.1688, 0.1852] | 0.3294 [0.3182, 0.3421] | 0.0951 [0.0908, 0.1022] |
| baseline_yolo26n_640:full_single | 0.1605 [0.1529, 0.1693] | 0.2939 [0.2814, 0.3072] | 0.0825 [0.0783, 0.0893] |

**Differences vs baseline_yolo26n_640:full** (share of replicates with delta <= 0 in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| baseline_yolo26n_640:full_nmsfree | -0.0036 [-0.0054, -0.0012] (p=0.999) | -0.0136 [-0.0168, -0.0098] (p=1.000) | -0.0000 [-0.0017, +0.0017] (p=0.554) |
| baseline_yolo26n_640:full_nmsfree_nms70 | -0.0015 [-0.0035, +0.0008] (p=0.904) | -0.0048 [-0.0079, -0.0006] (p=0.990) | +0.0008 [-0.0009, +0.0026] (p=0.219) |
| baseline_yolo26n_640:full_single | -0.0172 [-0.0189, -0.0157] (p=1.000) | -0.0402 [-0.0433, -0.0373] (p=1.000) | -0.0117 [-0.0140, -0.0103] (p=1.000) |
