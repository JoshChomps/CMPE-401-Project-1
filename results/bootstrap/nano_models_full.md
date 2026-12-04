Paired image-level bootstrap: 1000 replicates over 548 val images, official ignored-region protocol, 95% percentile intervals.

| Set | AP | AP50 | AP_small |
|---|---|---|---|
| baseline_yolo26n_640:full | 0.1777 [0.1699, 0.1868] | 0.3341 [0.3222, 0.3469] | 0.0943 [0.0900, 0.1014] |
| opt_musgd_yolo26n_640:full | 0.1855 [0.1775, 0.1949] | 0.3463 [0.3337, 0.3599] | 0.1011 [0.0963, 0.1089] |
| baseline_yolo11n_640:full | 0.1852 [0.1764, 0.1950] | 0.3374 [0.3251, 0.3519] | 0.0960 [0.0910, 0.1041] |
| cmp_yolov8n_640:full | 0.1855 [0.1772, 0.1957] | 0.3395 [0.3265, 0.3544] | 0.0974 [0.0920, 0.1047] |

**Differences vs baseline_yolo26n_640:full** (share of replicates with delta <= 0 in brackets)

| Set | dAP | dAP50 | dAP_small |
|---|---|---|---|
| opt_musgd_yolo26n_640:full | +0.0077 [+0.0049, +0.0106] (p=0.000) | +0.0122 [+0.0076, +0.0176] (p=0.000) | +0.0069 [+0.0040, +0.0097] (p=0.000) |
| baseline_yolo11n_640:full | +0.0074 [+0.0034, +0.0113] (p=0.000) | +0.0033 [-0.0023, +0.0088] (p=0.115) | +0.0017 [-0.0017, +0.0057] (p=0.185) |
| cmp_yolov8n_640:full | +0.0077 [+0.0036, +0.0118] (p=0.000) | +0.0054 [-0.0007, +0.0110] (p=0.037) | +0.0032 [-0.0011, +0.0069] (p=0.081) |
