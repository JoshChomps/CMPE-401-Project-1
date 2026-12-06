Paired image-level bootstrap: 1000 replicates over 548 val images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| scale_yolo26m_640:tiled640_o25_nms | 0.3342 [0.3247, 0.3461] | 0.5559 [0.5438, 0.5705] | 0.2507 [0.2411, 0.2648] |
| res_yolo26s_960:tiled960_o25_nms | 0.3301 [0.3205, 0.3426] | 0.5467 [0.5344, 0.5626] | 0.2405 [0.2307, 0.2542] |
| res_yolo26s_960:tiled640_o25_nms | 0.3296 [0.3195, 0.3419] | 0.5447 [0.5322, 0.5608] | 0.2391 [0.2290, 0.2530] |

**Differences vs scale_yolo26m_640:tiled640_o25_nms** (share of replicates with delta <= 0 in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| res_yolo26s_960:tiled960_o25_nms | -0.0042 [-0.0086, +0.0004] (p=0.961) | -0.0092 [-0.0160, -0.0026] (p=0.997) | -0.0102 [-0.0168, -0.0042] (p=1.000) |
| res_yolo26s_960:tiled640_o25_nms | -0.0047 [-0.0097, +0.0000] (p=0.973) | -0.0112 [-0.0179, -0.0046] (p=0.999) | -0.0116 [-0.0172, -0.0058] (p=1.000) |
