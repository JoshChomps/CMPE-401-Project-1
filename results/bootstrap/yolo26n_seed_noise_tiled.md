Paired image-level bootstrap: 1000 replicates over 548 val images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| baseline_yolo26n_640:tiled640_o25_nms | 0.2365 [0.2277, 0.2469] | 0.4209 [0.4093, 0.4342] | 0.1612 [0.1542, 0.1719] |
| seed1_yolo26n_640:tiled640_o25_nms | 0.2345 [0.2257, 0.2449] | 0.4165 [0.4043, 0.4306] | 0.1604 [0.1530, 0.1711] |

**Differences vs baseline_yolo26n_640:tiled640_o25_nms** (share of replicates with delta <= 0 in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| seed1_yolo26n_640:tiled640_o25_nms | -0.0021 [-0.0046, +0.0010] (p=0.887) | -0.0045 [-0.0079, -0.0001] (p=0.979) | -0.0008 [-0.0051, +0.0038] (p=0.624) |
