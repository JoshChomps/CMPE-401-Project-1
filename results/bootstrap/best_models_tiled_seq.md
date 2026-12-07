Paired sequence-cluster bootstrap: 1000 replicates over 76 video sequences (cluster bootstrap), official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| scale_yolo26m_640:tiled640_o25_nms | 0.3342 [0.3151, 0.3528] | 0.5559 [0.5335, 0.5785] | 0.2507 [0.2378, 0.2681] |
| res_yolo26s_960:tiled960_o25_nms | 0.3301 [0.3095, 0.3493] | 0.5467 [0.5206, 0.5699] | 0.2405 [0.2279, 0.2579] |

**Differences vs scale_yolo26m_640:tiled640_o25_nms** (two-sided bootstrap p-value in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| res_yolo26s_960:tiled960_o25_nms | -0.0042 [-0.0099, +0.0018] (p=0.154) | -0.0092 [-0.0183, -0.0003] (p=0.044) | -0.0102 [-0.0158, -0.0041] (p=0.002) |
