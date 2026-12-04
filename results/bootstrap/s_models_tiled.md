Paired image-level bootstrap: 1000 replicates over 548 val images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| scale_yolo26s_640:tiled640_o25_nms | 0.2905 [0.2813, 0.3027] | 0.4956 [0.4831, 0.5110] | 0.2132 [0.2042, 0.2252] |
| cmp_yolo11s_640:tiled640_o25_nms | 0.2798 [0.2706, 0.2919] | 0.4809 [0.4680, 0.4963] | 0.2022 [0.1936, 0.2150] |

**Differences vs scale_yolo26s_640:tiled640_o25_nms** (share of replicates with delta <= 0 in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| cmp_yolo11s_640:tiled640_o25_nms | -0.0107 [-0.0154, -0.0060] (p=1.000) | -0.0147 [-0.0206, -0.0085] (p=1.000) | -0.0110 [-0.0175, -0.0050] (p=1.000) |
