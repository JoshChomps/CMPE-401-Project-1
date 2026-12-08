Paired sequence-cluster bootstrap: 1000 replicates over 61 video sequences (cluster bootstrap), official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| scale_yolo26m_640:tiled640_o25_wbf | 0.2711 [0.2450, 0.3153] | 0.4638 [0.4233, 0.5286] | 0.1749 [0.1564, 0.2223] |
| res_yolo26s_960:tiled960_o25_wbf | 0.2704 [0.2416, 0.3175] | 0.4636 [0.4222, 0.5291] | 0.1686 [0.1489, 0.2082] |
| _ensemble:m640wbf_s960wbf_i60 | 0.2929 [0.2648, 0.3389] | 0.4966 [0.4546, 0.5614] | 0.1889 [0.1693, 0.2346] |

**Differences vs scale_yolo26m_640:tiled640_o25_wbf** (two-sided bootstrap p-value in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| res_yolo26s_960:tiled960_o25_wbf | -0.0006 [-0.0073, +0.0065] (p=0.895) | -0.0002 [-0.0083, +0.0083] (p=0.987) | -0.0063 [-0.0170, -0.0005] (p=0.040) |
| _ensemble:m640wbf_s960wbf_i60 | +0.0219 [+0.0172, +0.0274] (p=0.002) | +0.0328 [+0.0263, +0.0394] (p=0.002) | +0.0140 [+0.0098, +0.0186] (p=0.002) |
