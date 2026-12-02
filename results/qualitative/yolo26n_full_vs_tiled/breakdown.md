Operating point: confidence best (best = each set's F1-optimal threshold), IoU >= 0.5, ignored regions removed.

| Metric | baseline_yolo26n_640:full_nmsfree_nms70 | baseline_yolo26n_640:tiled640_o25_nms_nmsfree |
|---|---|---|
| conf | 0.1697 | 0.2671 |
| precision | 0.6362 | 0.6756 |
| recall | 0.4521 | 0.5357 |
| F1 | 0.5286 | 0.5976 |
| TP | 17456 | 20684 |
| FP | 9983 | 9930 |
| FN | 21153 | 17925 |

**Recall by group** (GT count in brackets)

| Group | baseline_yolo26n_640:full_nmsfree_nms70 | baseline_yolo26n_640:tiled640_o25_nms_nmsfree |
|---|---|---|
| class: awning-tricycle (528) | 0.119 | 0.146 |
| class: bicycle (1278) | 0.113 | 0.167 |
| class: bus (247) | 0.389 | 0.530 |
| class: car (13984) | 0.722 | 0.813 |
| class: motor (4883) | 0.349 | 0.430 |
| class: pedestrian (8806) | 0.341 | 0.466 |
| class: people (5118) | 0.253 | 0.245 |
| class: tricycle (1044) | 0.194 | 0.233 |
| class: truck (748) | 0.238 | 0.360 |
| class: van (1973) | 0.344 | 0.469 |
| density: dense >100/img (15239) | 0.402 | 0.493 |
| density: medium 30-100/img (21911) | 0.478 | 0.559 |
| density: sparse <30/img (1459) | 0.586 | 0.628 |
| occlusion: heavy (3083) | 0.226 | 0.276 |
| occlusion: none (16749) | 0.569 | 0.666 |
| occlusion: partial (18777) | 0.386 | 0.462 |
| size: large >=96px (1068) | 0.865 | 0.870 |
| size: medium 32-96px (11103) | 0.702 | 0.748 |
| size: small 16-32px (14587) | 0.440 | 0.526 |
| size: tiny <16px (11851) | 0.196 | 0.319 |

**False positives by cause**

| Cause | baseline_yolo26n_640:full_nmsfree_nms70 | baseline_yolo26n_640:tiled640_o25_nms_nmsfree |
|---|---|---|
| background | 1614 | 2108 |
| class confusion | 4042 | 4677 |
| duplicate | 1031 | 408 |
| localisation | 3296 | 2737 |
