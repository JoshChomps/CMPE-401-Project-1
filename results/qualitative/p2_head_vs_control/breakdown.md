Operating point: confidence best (best = each set's F1-optimal threshold), IoU >= 0.5, ignored regions removed.

| Metric | iter_2_p2_control:full | iter_2_p2_small_object_head:full |
|---|---|---|
| conf | 0.2427 | 0.228 |
| precision | 0.7097 | 0.7141 |
| recall | 0.5075 | 0.5273 |
| F1 | 0.5918 | 0.6066 |
| TP | 19594 | 20359 |
| FP | 8013 | 8153 |
| FN | 19015 | 18250 |

**Recall by group** (GT count in brackets)

| Group | iter_2_p2_control:full | iter_2_p2_small_object_head:full |
|---|---|---|
| class: awning-tricycle (528) | 0.178 | 0.176 |
| class: bicycle (1278) | 0.142 | 0.150 |
| class: bus (247) | 0.478 | 0.506 |
| class: car (13984) | 0.772 | 0.789 |
| class: motor (4883) | 0.442 | 0.466 |
| class: pedestrian (8806) | 0.395 | 0.410 |
| class: people (5118) | 0.291 | 0.326 |
| class: tricycle (1044) | 0.225 | 0.276 |
| class: truck (748) | 0.338 | 0.341 |
| class: van (1973) | 0.396 | 0.419 |
| density: dense >100/img (15239) | 0.452 | 0.474 |
| density: medium 30-100/img (21911) | 0.537 | 0.556 |
| density: sparse <30/img (1459) | 0.646 | 0.650 |
| occlusion: heavy (3083) | 0.276 | 0.298 |
| occlusion: none (16749) | 0.620 | 0.636 |
| occlusion: partial (18777) | 0.445 | 0.468 |
| size: large >=96px (1068) | 0.892 | 0.891 |
| size: medium 32-96px (11103) | 0.768 | 0.774 |
| size: small 16-32px (14587) | 0.508 | 0.530 |
| size: tiny <16px (11851) | 0.228 | 0.259 |

**False positives by cause**

| Cause | iter_2_p2_control:full | iter_2_p2_small_object_head:full |
|---|---|---|
| background | 1476 | 1471 |
| class confusion | 3992 | 4092 |
| duplicate | 162 | 197 |
| localisation | 2383 | 2393 |
