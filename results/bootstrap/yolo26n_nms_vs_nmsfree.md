Paired image-level bootstrap: 1000 replicates over 548 val images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| baseline_yolo26n_640:full | 0.1605 [0.1529, 0.1693] | 0.2939 [0.2814, 0.3072] | 0.0825 [0.0783, 0.0893] |
| baseline_yolo26n_640:full_nmsfree | 0.1742 [0.1666, 0.1831] | 0.3205 [0.3093, 0.3330] | 0.0942 [0.0900, 0.1013] |
| baseline_yolo26n_640:full_nmsfree_nms70 | 0.1762 [0.1688, 0.1852] | 0.3294 [0.3182, 0.3421] | 0.0951 [0.0908, 0.1022] |

**Differences vs baseline_yolo26n_640:full** (share of replicates with delta <= 0 in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| baseline_yolo26n_640:full_nmsfree | +0.0137 [+0.0112, +0.0166] (p=0.000) | +0.0266 [+0.0224, +0.0316] (p=0.000) | +0.0117 [+0.0093, +0.0147] (p=0.000) |
| baseline_yolo26n_640:full_nmsfree_nms70 | +0.0157 [+0.0132, +0.0187] (p=0.000) | +0.0355 [+0.0311, +0.0405] (p=0.000) | +0.0126 [+0.0102, +0.0156] (p=0.000) |
