Paired image-level bootstrap: 1000 replicates over 548 val images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| baseline_yolo26n_640:full | 0.1777 [0.1699, 0.1868] | 0.3341 [0.3222, 0.3469] | 0.0943 [0.0900, 0.1014] |
| baseline_yolo26n_640:tiled640_o25_nms | 0.2365 [0.2277, 0.2469] | 0.4209 [0.4093, 0.4342] | 0.1612 [0.1542, 0.1719] |

**Differences vs baseline_yolo26n_640:full** (share of replicates with delta <= 0 in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| baseline_yolo26n_640:tiled640_o25_nms | +0.0588 [+0.0544, +0.0636] (p=0.000) | +0.0868 [+0.0804, +0.0946] (p=0.000) | +0.0669 [+0.0603, +0.0740] (p=0.000) |
