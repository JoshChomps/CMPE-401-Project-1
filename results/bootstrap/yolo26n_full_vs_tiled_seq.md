Paired sequence-cluster bootstrap: 1000 replicates over 76 video sequences (cluster bootstrap), official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| baseline_yolo26n_640:full | 0.1777 [0.1640, 0.1934] | 0.3341 [0.3115, 0.3560] | 0.0943 [0.0861, 0.1064] |
| baseline_yolo26n_640:tiled640_o25_nms | 0.2365 [0.2191, 0.2530] | 0.4209 [0.3965, 0.4435] | 0.1612 [0.1533, 0.1752] |

**Differences vs baseline_yolo26n_640:full** (two-sided bootstrap p-value in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| baseline_yolo26n_640:tiled640_o25_nms | +0.0588 [+0.0495, +0.0669] (p=0.000) | +0.0868 [+0.0738, +0.0980] (p=0.000) | +0.0669 [+0.0582, +0.0757] (p=0.000) |
