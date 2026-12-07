Paired image-level bootstrap: 1000 replicates over 1610 test images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| scale_yolo26m_640:tiled640_o25_wbf | 0.2711 [0.2639, 0.2804] | 0.4638 [0.4525, 0.4777] | 0.1749 [0.1681, 0.1848] |
| res_yolo26s_960:tiled960_o25_wbf | 0.2704 [0.2635, 0.2804] | 0.4636 [0.4525, 0.4772] | 0.1686 [0.1621, 0.1785] |
| _ensemble:m640wbf_s960wbf_i60 | 0.2929 [0.2852, 0.3030] | 0.4966 [0.4851, 0.5105] | 0.1889 [0.1817, 0.1989] |

**Differences vs scale_yolo26m_640:tiled640_o25_wbf** (two-sided bootstrap p-value in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| res_yolo26s_960:tiled960_o25_wbf | -0.0006 [-0.0042, +0.0036] (p=0.850) | -0.0002 [-0.0052, +0.0059] (p=0.952) | -0.0063 [-0.0107, -0.0019] (p=0.008) |
| _ensemble:m640wbf_s960wbf_i60 | +0.0219 [+0.0196, +0.0243] (p=0.000) | +0.0328 [+0.0296, +0.0363] (p=0.000) | +0.0140 [+0.0115, +0.0167] (p=0.000) |
