Paired image-level bootstrap: 1000 replicates over 548 val images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| iter_2_p2_control:tiled640_o25_nms | 0.2774 [0.2687, 0.2895] | 0.4833 [0.4714, 0.4982] | 0.1997 [0.1908, 0.2114] |
| iter_2_p2_small_object_head:tiled640_o25_nms | 0.2755 [0.2672, 0.2864] | 0.4813 [0.4694, 0.4959] | 0.2087 [0.1996, 0.2204] |
| scale_yolo26s_640:tiled640_o25_nms | 0.2905 [0.2813, 0.3027] | 0.4956 [0.4831, 0.5110] | 0.2132 [0.2042, 0.2252] |

**Differences vs iter_2_p2_control:tiled640_o25_nms** (share of replicates with delta <= 0 in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| iter_2_p2_small_object_head:tiled640_o25_nms | -0.0019 [-0.0062, +0.0018] (p=0.857) | -0.0021 [-0.0079, +0.0030] (p=0.756) | +0.0090 [+0.0042, +0.0142] (p=0.000) |
| scale_yolo26s_640:tiled640_o25_nms | +0.0131 [+0.0091, +0.0167] (p=0.000) | +0.0122 [+0.0067, +0.0175] (p=0.000) | +0.0135 [+0.0089, +0.0184] (p=0.000) |
