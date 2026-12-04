Paired image-level bootstrap: 1000 replicates over 548 val images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| baseline_yolo26n_640:tiled640_o25_nms_nmsfree | 0.2312 [0.2229, 0.2415] | 0.4132 [0.4008, 0.4275] | 0.1549 [0.1484, 0.1653] |
| baseline_yolo11n_640:tiled640_o25_nms | 0.2320 [0.2229, 0.2433] | 0.4059 [0.3930, 0.4220] | 0.1555 [0.1481, 0.1662] |
| cmp_yolov8n_640:tiled640_o25_nms | 0.2342 [0.2249, 0.2455] | 0.4120 [0.3990, 0.4275] | 0.1562 [0.1493, 0.1666] |

**Differences vs baseline_yolo26n_640:tiled640_o25_nms_nmsfree** (share of replicates with delta <= 0 in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| baseline_yolo11n_640:tiled640_o25_nms | +0.0008 [-0.0034, +0.0057] (p=0.303) | -0.0073 [-0.0135, -0.0000] (p=0.975) | +0.0006 [-0.0052, +0.0059] (p=0.465) |
| cmp_yolov8n_640:tiled640_o25_nms | +0.0030 [-0.0015, +0.0074] (p=0.090) | -0.0012 [-0.0084, +0.0065] (p=0.595) | +0.0013 [-0.0046, +0.0068] (p=0.381) |
