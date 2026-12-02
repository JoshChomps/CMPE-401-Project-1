Paired image-level bootstrap: 1000 replicates over 548 val images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| baseline_yolo26n_640:full_nmsfree_nms70 | 0.1762 [0.1688, 0.1852] | 0.3294 [0.3182, 0.3421] | 0.0951 [0.0908, 0.1022] |
| baseline_yolo26n_640:tiled640_o25_nms_nmsfree | 0.2312 [0.2229, 0.2415] | 0.4132 [0.4008, 0.4275] | 0.1549 [0.1484, 0.1653] |

**Differences vs baseline_yolo26n_640:full_nmsfree_nms70** (share of replicates with delta <= 0 in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| baseline_yolo26n_640:tiled640_o25_nms_nmsfree | +0.0550 [+0.0502, +0.0596] (p=0.000) | +0.0838 [+0.0761, +0.0908] (p=0.000) | +0.0598 [+0.0545, +0.0677] (p=0.000) |
