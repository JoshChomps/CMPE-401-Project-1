Paired image-level bootstrap: 1000 replicates over 548 val images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| baseline_yolo26n_640:tiled640_o25_nms | 0.2365 [0.2277, 0.2469] | 0.4209 [0.4093, 0.4342] | 0.1612 [0.1542, 0.1719] |
| baseline_yolo26n_640:tiled640_o25_wbf | 0.2413 [0.2325, 0.2517] | 0.4239 [0.4121, 0.4373] | 0.1641 [0.1572, 0.1746] |

**Differences vs baseline_yolo26n_640:tiled640_o25_nms** (two-sided bootstrap p-value in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| baseline_yolo26n_640:tiled640_o25_wbf | +0.0048 [+0.0037, +0.0059] (p=0.000) | +0.0030 [+0.0019, +0.0040] (p=0.000) | +0.0030 [+0.0020, +0.0040] (p=0.000) |
