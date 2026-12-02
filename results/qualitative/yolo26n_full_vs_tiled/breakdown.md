Operating point: confidence best (best = each set's F1-optimal threshold), IoU >= 0.5, ignored regions removed.

| Metric | baseline_yolo26n_640:full_nmsfree_nms70 | baseline_yolo26n_640:tiled640_o25_nms_nmsfree_first100 |
|---|---|---|
| conf | 0.1536 | 0.2265 |
| precision | 0.589 | 0.6272 |
| recall | 0.4433 | 0.5136 |
| F1 | 0.5058 | 0.5647 |
| TP | 2402 | 2783 |
| FP | 1676 | 1654 |
| FN | 3017 | 2636 |

**Recall by group** (GT count in brackets)

| Group | baseline_yolo26n_640:full_nmsfree_nms70 | baseline_yolo26n_640:tiled640_o25_nms_nmsfree_first100 |
|---|---|---|
| class: awning-tricycle (114) | 0.167 | 0.219 |
| class: bicycle (111) | 0.126 | 0.216 |
| class: bus (9) | 0.333 | 0.333 |
| class: car (983) | 0.774 | 0.838 |
| class: motor (1026) | 0.340 | 0.437 |
| class: pedestrian (1703) | 0.479 | 0.579 |
| class: people (1174) | 0.282 | 0.293 |
| class: tricycle (125) | 0.240 | 0.272 |
| class: truck (59) | 0.237 | 0.390 |
| class: van (115) | 0.565 | 0.626 |
| occlusion: heavy (504) | 0.254 | 0.304 |
| occlusion: none (2114) | 0.570 | 0.660 |
| occlusion: partial (2801) | 0.382 | 0.441 |
| size: large >=96px (211) | 0.844 | 0.839 |
| size: medium 32-96px (1537) | 0.636 | 0.690 |
| size: small 16-32px (1924) | 0.415 | 0.507 |
| size: tiny <16px (1747) | 0.256 | 0.327 |

**False positives by cause**

| Cause | baseline_yolo26n_640:full_nmsfree_nms70 | baseline_yolo26n_640:tiled640_o25_nms_nmsfree_first100 |
|---|---|---|
| background | 231 | 316 |
| class confusion | 659 | 772 |
| duplicate | 164 | 60 |
| localisation | 622 | 506 |
