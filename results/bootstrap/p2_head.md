Paired image-level bootstrap: 1000 replicates over 548 val images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| iter_2_p2_control:full | 0.2246 [0.2162, 0.2355] | 0.4004 [0.3884, 0.4147] | 0.1334 [0.1266, 0.1430] |
| iter_2_p2_small_object_head:full | 0.2382 [0.2289, 0.2492] | 0.4230 [0.4099, 0.4372] | 0.1503 [0.1427, 0.1616] |
| iter_2_p2_small_object_head:full_nmsfree | 0.2288 [0.2201, 0.2393] | 0.3953 [0.3830, 0.4091] | 0.1440 [0.1360, 0.1548] |
| iter_2_p2_control:full_nmsfree | 0.2244 [0.2158, 0.2352] | 0.3935 [0.3811, 0.4073] | 0.1352 [0.1281, 0.1444] |
| scale_yolo26s_640:full | 0.2396 [0.2304, 0.2508] | 0.4180 [0.4053, 0.4319] | 0.1458 [0.1382, 0.1566] |

**Differences vs iter_2_p2_control:full** (share of replicates with delta <= 0 in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| iter_2_p2_small_object_head:full | +0.0136 [+0.0097, +0.0170] (p=0.000) | +0.0225 [+0.0172, +0.0273] (p=0.000) | +0.0168 [+0.0121, +0.0216] (p=0.000) |
| iter_2_p2_small_object_head:full_nmsfree | +0.0042 [+0.0004, +0.0081] (p=0.013) | -0.0051 [-0.0105, +0.0005] (p=0.963) | +0.0106 [+0.0057, +0.0155] (p=0.000) |
| iter_2_p2_control:full_nmsfree | -0.0001 [-0.0021, +0.0015] (p=0.639) | -0.0070 [-0.0104, -0.0040] (p=1.000) | +0.0017 [-0.0007, +0.0040] (p=0.070) |
| scale_yolo26s_640:full | +0.0150 [+0.0114, +0.0179] (p=0.000) | +0.0176 [+0.0126, +0.0221] (p=0.000) | +0.0124 [+0.0085, +0.0171] (p=0.000) |
