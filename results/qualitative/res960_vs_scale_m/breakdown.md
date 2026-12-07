Operating point: confidence best (best = each set's F1-optimal threshold), IoU >= 0.5, ignored regions removed.

| Metric | res_yolo26s_960:full | scale_yolo26m_640:full |
|---|---|---|
| conf | 0.2325 | 0.2482 |
| precision | 0.7429 | 0.7454 |
| recall | 0.62 | 0.5754 |
| F1 | 0.6759 | 0.6494 |
| TP | 23938 | 22215 |
| FP | 8286 | 7589 |
| FN | 14671 | 16394 |

**Recall by group** (GT count in brackets)

| Group | res_yolo26s_960:full | scale_yolo26m_640:full |
|---|---|---|
| class: awning-tricycle (528) | 0.199 | 0.210 |
| class: bicycle (1278) | 0.261 | 0.217 |
| class: bus (247) | 0.599 | 0.595 |
| class: car (13984) | 0.836 | 0.814 |
| class: motor (4883) | 0.586 | 0.540 |
| class: pedestrian (8806) | 0.557 | 0.473 |
| class: people (5118) | 0.416 | 0.365 |
| class: tricycle (1044) | 0.419 | 0.315 |
| class: truck (748) | 0.430 | 0.433 |
| class: van (1973) | 0.509 | 0.492 |
| density: dense >100/img (15239) | 0.571 | 0.520 |
| density: medium 30-100/img (21911) | 0.647 | 0.605 |
| density: sparse <30/img (1459) | 0.717 | 0.703 |
| occlusion: heavy (3083) | 0.384 | 0.346 |
| occlusion: none (16749) | 0.730 | 0.682 |
| occlusion: partial (18777) | 0.561 | 0.518 |
| size: large >=96px (1068) | 0.907 | 0.910 |
| size: medium 32-96px (11103) | 0.834 | 0.812 |
| size: small 16-32px (14587) | 0.637 | 0.588 |
| size: tiny <16px (11851) | 0.373 | 0.307 |

**False positives by cause**

| Cause | res_yolo26s_960:full | scale_yolo26m_640:full |
|---|---|---|
| background | 1879 | 1552 |
| class confusion | 4278 | 3899 |
| duplicate | 100 | 104 |
| localisation | 2029 | 2034 |
