Operating point: confidence best (best = each set's F1-optimal threshold), IoU >= 0.5, ignored regions removed.

| Metric | baseline_yolo26n_640:full_single | baseline_yolo26n_640:full_nmsfree | baseline_yolo26n_640:full_nmsfree_nms70 |
|---|---|---|---|
| conf | 0.1953 | 0.1756 | 0.1697 |
| precision | 0.6515 | 0.6111 | 0.6362 |
| recall | 0.4585 | 0.4475 | 0.4521 |
| F1 | 0.5382 | 0.5167 | 0.5286 |
| TP | 17703 | 17279 | 17456 |
| FP | 9469 | 10998 | 9983 |
| FN | 20906 | 21330 | 21153 |

**Recall by group** (GT count in brackets)

| Group | baseline_yolo26n_640:full_single | baseline_yolo26n_640:full_nmsfree | baseline_yolo26n_640:full_nmsfree_nms70 |
|---|---|---|---|
| class: awning-tricycle (528) | 0.106 | 0.116 | 0.119 |
| class: bicycle (1278) | 0.109 | 0.109 | 0.113 |
| class: bus (247) | 0.377 | 0.389 | 0.389 |
| class: car (13984) | 0.735 | 0.719 | 0.722 |
| class: motor (4883) | 0.369 | 0.341 | 0.349 |
| class: pedestrian (8806) | 0.357 | 0.336 | 0.341 |
| class: people (5118) | 0.237 | 0.248 | 0.253 |
| class: tricycle (1044) | 0.189 | 0.191 | 0.194 |
| class: truck (748) | 0.238 | 0.231 | 0.238 |
| class: van (1973) | 0.305 | 0.340 | 0.344 |
| density: dense >100/img (15239) | 0.412 | 0.398 | 0.402 |
| density: medium 30-100/img (21911) | 0.481 | 0.473 | 0.478 |
| density: sparse <30/img (1459) | 0.608 | 0.581 | 0.586 |
| occlusion: heavy (3083) | 0.231 | 0.221 | 0.226 |
| occlusion: none (16749) | 0.575 | 0.564 | 0.569 |
| occlusion: partial (18777) | 0.392 | 0.381 | 0.386 |
| size: large >=96px (1068) | 0.864 | 0.865 | 0.865 |
| size: medium 32-96px (11103) | 0.716 | 0.699 | 0.702 |
| size: small 16-32px (14587) | 0.452 | 0.435 | 0.440 |
| size: tiny <16px (11851) | 0.189 | 0.190 | 0.196 |

**False positives by cause**

| Cause | baseline_yolo26n_640:full_single | baseline_yolo26n_640:full_nmsfree | baseline_yolo26n_640:full_nmsfree_nms70 |
|---|---|---|---|
| background | 1786 | 1568 | 1614 |
| class confusion | 3941 | 4019 | 4042 |
| duplicate | 246 | 2244 | 1031 |
| localisation | 3496 | 3167 | 3296 |
