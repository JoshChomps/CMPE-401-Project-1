Operating point: confidence best (best = each set's F1-optimal threshold), IoU >= 0.5, ignored regions removed.

| Metric | baseline_yolo26n_640:full | baseline_yolo26n_640:tiled640_o25_nms |
|---|---|---|
| conf | 0.1951 | 0.3242 |
| precision | 0.6397 | 0.6781 |
| recall | 0.4653 | 0.5435 |
| F1 | 0.5388 | 0.6034 |
| TP | 17966 | 20984 |
| FP | 10119 | 9962 |
| FN | 20643 | 17625 |

**Recall by group** (GT count in brackets)

| Group | baseline_yolo26n_640:full | baseline_yolo26n_640:tiled640_o25_nms |
|---|---|---|
| class: awning-tricycle (528) | 0.133 | 0.131 |
| class: bicycle (1278) | 0.116 | 0.214 |
| class: bus (247) | 0.389 | 0.555 |
| class: car (13984) | 0.737 | 0.821 |
| class: motor (4883) | 0.374 | 0.441 |
| class: pedestrian (8806) | 0.360 | 0.466 |
| class: people (5118) | 0.245 | 0.258 |
| class: tricycle (1044) | 0.202 | 0.225 |
| class: truck (748) | 0.247 | 0.364 |
| class: van (1973) | 0.352 | 0.482 |
| density: dense >100/img (15239) | 0.417 | 0.503 |
| density: medium 30-100/img (21911) | 0.489 | 0.565 |
| density: sparse <30/img (1459) | 0.616 | 0.650 |
| occlusion: heavy (3083) | 0.234 | 0.281 |
| occlusion: none (16749) | 0.583 | 0.670 |
| occlusion: partial (18777) | 0.398 | 0.474 |
| size: large >=96px (1068) | 0.875 | 0.884 |
| size: medium 32-96px (11103) | 0.727 | 0.760 |
| size: small 16-32px (14587) | 0.459 | 0.544 |
| size: tiny <16px (11851) | 0.192 | 0.308 |

**False positives by cause**

| Cause | baseline_yolo26n_640:full | baseline_yolo26n_640:tiled640_o25_nms |
|---|---|---|
| background | 1814 | 1954 |
| class confusion | 4516 | 4860 |
| duplicate | 249 | 439 |
| localisation | 3540 | 2709 |
