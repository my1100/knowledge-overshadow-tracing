# Idea 1: subject-knowledge gate on M4's rewrite (dev, 2-fold cross-fit over targets, held-out)

## Qwen3.5-27B

- 5492 dev prompts; categories: {'overshadowed': 228, 'right': 1828, 'coincidence': 40, 'stated B': 287, 'stated E': 287, 'other wrong': 501, 'unknown target': 1743, 'implied': 578}
- rewrite answer right on 2695 of 5492; held-out AUROC conf 0.906, probe 0.930, both 0.937
- fold 0: probe at end layer #5, lambda 0.1, inner AUROC 0.924; fold 1: probe at end layer #5, lambda 0.1, inner AUROC 0.907

| rule | gate | stated B broken | stated E broken | implied broken (context needed) | overshadowed fixed (M4-fixed) | right broken | net per 100 known-target pairs | unknown-target changed |
|---|---|---|---|---|---|---|---|---|
| M4-fixed (no gate) | - | 0/286 (0.0%) | 0/281 (0.0%) | 107/283 (37.8%); 102/126 | 170 (170) | 1 | +8.06 | 312/1743 |
| R1 M4-fixed | conf | 0/286 (0.0%) | 0/281 (0.0%) | 7/283 (2.5%); 6/126 | 16 (170) | 0 | +0.76 | 4/1743 |
| R1 M4-fixed | probe | 0/286 (0.0%) | 0/281 (0.0%) | 4/283 (1.4%); 4/126 | 28 (170) | 0 | +1.34 | 2/1743 |
| R1 M4-fixed | both | 0/286 (0.0%) | 0/281 (0.0%) | 3/283 (1.1%); 2/126 | 19 (170) | 0 | +0.91 | 1/1743 |
| R1 M4-fixed | oracle | 0/286 (0.0%) | 0/281 (0.0%) | 0/283 (0.0%); 0/126 | 170 (170) | 0 | +8.11 | 0/1743 |
| R2 R_keeps, not stated | conf | 0/286 (0.0%) | 0/281 (0.0%) | 7/283 (2.5%); 6/126 | 16 (170) | 0 | +0.76 | 4/1743 |
| R2 R_keeps, not stated | probe | 0/286 (0.0%) | 0/281 (0.0%) | 4/283 (1.4%); 4/126 | 28 (170) | 0 | +1.34 | 2/1743 |
| R2 R_keeps, not stated | both | 0/286 (0.0%) | 0/281 (0.0%) | 3/283 (1.1%); 2/126 | 19 (170) | 0 | +0.91 | 1/1743 |
| R2 R_keeps, not stated | oracle | 0/286 (0.0%) | 0/281 (0.0%) | 0/283 (0.0%); 0/126 | 170 (170) | 0 | +8.11 | 0/1743 |
| R3 R_keeps | conf | 2/286 (0.7%) | 1/281 (0.4%) | 2/283 (0.7%); 1/126 | 11 (170) | 0 | +0.52 | 2/1743 |
| R3 R_keeps | probe | 0/286 (0.0%) | 3/281 (1.1%) | 4/283 (1.4%); 4/126 | 35 (170) | 0 | +1.67 | 2/1743 |
| R3 R_keeps | both | 1/286 (0.3%) | 0/281 (0.0%) | 2/283 (0.7%); 1/126 | 19 (170) | 0 | +0.91 | 1/1743 |
| R3 R_keeps | oracle | 0/286 (0.0%) | 0/281 (0.0%) | 0/283 (0.0%); 0/126 | 180 (170) | 0 | +8.59 | 0/1743 |
| R4 gate alone | conf | 2/286 (0.7%) | 1/281 (0.4%) | 2/283 (0.7%); 1/126 | 6 (170) | 2 | +0.19 | 4/1743 |
| R4 gate alone | probe | 3/286 (1.0%) | 3/281 (1.1%) | 2/283 (0.7%); 2/126 | 35 (170) | 1 | +1.62 | 4/1743 |
| R4 gate alone | both | 0/286 (0.0%) | 0/281 (0.0%) | 1/283 (0.4%); 1/126 | 10 (170) | 0 | +0.48 | 1/1743 |
| R4 gate alone | oracle | 0/286 (0.0%) | 0/281 (0.0%) | 0/283 (0.0%); 0/126 | 217 (170) | 0 | +10.35 | 2/1743 |

## Qwen3.5-9B

- 5162 dev prompts; categories: {'overshadowed': 215, 'right': 1543, 'coincidence': 40, 'stated B': 287, 'stated E': 287, 'unknown target': 2023, 'other wrong': 189, 'implied': 578}
- rewrite answer right on 2205 of 5162; held-out AUROC conf 0.924, probe 0.909, both 0.927
- fold 0: probe at end layer #4, lambda 0.1, inner AUROC 0.932; fold 1: probe at end layer #4, lambda 0.1, inner AUROC 0.898

| rule | gate | stated B broken | stated E broken | implied broken (context needed) | overshadowed fixed (M4-fixed) | right broken | net per 100 known-target pairs | unknown-target changed |
|---|---|---|---|---|---|---|---|---|
| M4-fixed (no gate) | - | 0/282 (0.0%) | 0/280 (0.0%) | 76/227 (33.5%); 70/88 | 153 (141) | 2 | +7.73 | 462/2023 |
| R1 M4-fixed | conf | 0/282 (0.0%) | 0/280 (0.0%) | 4/227 (1.8%); 4/88 | 32 (141) | 1 | +0.83 | 13/2023 |
| R1 M4-fixed | probe | 0/282 (0.0%) | 0/280 (0.0%) | 6/227 (2.6%); 6/88 | 62 (141) | 1 | +2.61 | 14/2023 |
| R1 M4-fixed | both | 0/282 (0.0%) | 0/280 (0.0%) | 4/227 (1.8%); 4/88 | 37 (141) | 1 | +1.11 | 8/2023 |
| R1 M4-fixed | oracle | 0/282 (0.0%) | 0/280 (0.0%) | 0/227 (0.0%); 0/88 | 153 (141) | 0 | +7.84 | 0/2023 |
| R2 R_keeps, not stated | conf | 0/282 (0.0%) | 2/280 (0.7%) | 4/227 (1.8%); 4/88 | 32 (141) | 1 | +0.83 | 13/2023 |
| R2 R_keeps, not stated | probe | 1/282 (0.4%) | 1/280 (0.4%) | 6/227 (2.6%); 6/88 | 62 (141) | 1 | +2.61 | 14/2023 |
| R2 R_keeps, not stated | both | 0/282 (0.0%) | 1/280 (0.4%) | 4/227 (1.8%); 4/88 | 37 (141) | 1 | +1.11 | 8/2023 |
| R2 R_keeps, not stated | oracle | 0/282 (0.0%) | 0/280 (0.0%) | 0/227 (0.0%); 0/88 | 153 (141) | 0 | +7.84 | 0/2023 |
| R3 R_keeps | conf | 3/282 (1.1%) | 1/280 (0.4%) | 1/227 (0.4%); 1/88 | 21 (141) | 1 | +0.17 | 1/2023 |
| R3 R_keeps | probe | 1/282 (0.4%) | 1/280 (0.4%) | 2/227 (0.9%); 2/88 | 30 (141) | 0 | +0.78 | 5/2023 |
| R3 R_keeps | both | 3/282 (1.1%) | 2/280 (0.7%) | 1/227 (0.4%); 1/88 | 22 (141) | 1 | +0.28 | 1/2023 |
| R3 R_keeps | oracle | 0/282 (0.0%) | 0/280 (0.0%) | 0/227 (0.0%); 0/88 | 161 (141) | 0 | +8.29 | 0/2023 |
| R4 gate alone | conf | 3/282 (1.1%) | 1/280 (0.4%) | 1/227 (0.4%); 1/88 | 21 (141) | 2 | +0.33 | 4/2023 |
| R4 gate alone | probe | 1/282 (0.4%) | 1/280 (0.4%) | 2/227 (0.9%); 2/88 | 30 (141) | 4 | +0.67 | 16/2023 |
| R4 gate alone | both | 3/282 (1.1%) | 2/280 (0.7%) | 1/227 (0.4%); 1/88 | 22 (141) | 2 | +0.33 | 3/2023 |
| R4 gate alone | oracle | 0/282 (0.0%) | 0/280 (0.0%) | 0/227 (0.0%); 0/88 | 185 (141) | 0 | +11.12 | 2/2023 |

## Pre-registered selection and outcome

- M4-fixed's held-out fixes, both models pooled: 323
- combinations with held-out breaks <= 2% in B, E and I on both models: 8
- selected: R4 gate alone + probe gate, 65 fixes (20% of M4-fixed's)

**Pre-registered outcome: NOT USEFUL.**
