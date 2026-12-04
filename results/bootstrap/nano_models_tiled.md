Paired image-level bootstrap: 1000 replicates over 548 val images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| baseline_yolo26n_640:tiled640_o25_nms | 0.2365 [0.2277, 0.2469] | 0.4209 [0.4093, 0.4342] | 0.1612 [0.1542, 0.1719] |
| opt_musgd_yolo26n_640:tiled640_o25_nms | 0.2420 [0.2332, 0.2525] | 0.4281 [0.4160, 0.4421] | 0.1678 [0.1602, 0.1788] |
| baseline_yolo11n_640:tiled640_o25_nms | 0.2419 [0.2330, 0.2531] | 0.4256 [0.4131, 0.4413] | 0.1663 [0.1587, 0.1772] |
| cmp_yolov8n_640:tiled640_o25_nms | 0.2424 [0.2330, 0.2538] | 0.4290 [0.4161, 0.4439] | 0.1647 [0.1577, 0.1753] |

**Differences vs baseline_yolo26n_640:tiled640_o25_nms** (share of replicates with delta <= 0 in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| opt_musgd_yolo26n_640:tiled640_o25_nms | +0.0055 [+0.0022, +0.0086] (p=0.000) | +0.0072 [+0.0025, +0.0121] (p=0.001) | +0.0067 [+0.0024, +0.0106] (p=0.001) |
| baseline_yolo11n_640:tiled640_o25_nms | +0.0054 [+0.0017, +0.0096] (p=0.004) | +0.0047 [-0.0010, +0.0109] (p=0.053) | +0.0052 [+0.0006, +0.0097] (p=0.015) |
| cmp_yolov8n_640:tiled640_o25_nms | +0.0059 [+0.0019, +0.0100] (p=0.001) | +0.0081 [+0.0014, +0.0148] (p=0.005) | +0.0035 [-0.0014, +0.0087] (p=0.077) |
