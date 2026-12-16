# Direction 7, does OLMo know it is being distracted? test (HELMET parts 2-4, scored once; frozen on dev)

- prompts 1480 (740 questions); teacher-forcing check: argmax = draft first token 1480/1480
- contrast A (gold-only right): distracted 256 vs right 654
- accuracy: bare 0.368, gold only 0.615, full 8K 0.524, full 32K 0.514
- baselines AUROC A: CONF 0.714, META 0.563, BARE (layer 60) 0.669

## BEFORE: site last, layer 44, C 0.001 -> **IN BETWEEN**

| bar | value (95% CI) | met |
|---|---|---|
| 1 AUROC A, distracted vs right (>= 0.80) | 0.729 (0.685 to 0.771) | False |
| 2 probe - CONF (>= 0.05, lo > 0) | +0.015 (-0.036 to +0.060) | False |
| 2 CONF+P - CONF (lo > 0) | +0.036 (+0.001 to +0.067) | |
| 3 probe - META (>= 0.05, lo > 0) | +0.166 (+0.108 to +0.225) | |
| 3 probe - BARE (>= 0.05, lo > 0) | +0.060 (+0.018 to +0.108) | True |
| 4 distracted vs cannot answer even with gold (>= 0.70) | 0.446 (0.389 to 0.507) | False |
- nq: AUROC A 0.697 (n 730)
- popqa: AUROC A 0.861 (n 180)
- 8k: AUROC A 0.749 (n 455)
- 32k: AUROC A 0.709 (n 455)

## AFTER: site ans_first, layer 64, C 0.001 -> **IN BETWEEN**

| bar | value (95% CI) | met |
|---|---|---|
| 1 AUROC A, distracted vs right (>= 0.80) | 0.725 (0.679 to 0.764) | False |
| 2 probe - CONF (>= 0.05, lo > 0) | +0.011 (-0.041 to +0.056) | False |
| 2 CONF+P - CONF (lo > 0) | +0.033 (-0.000 to +0.062) | |
| 3 probe - META (>= 0.05, lo > 0) | +0.161 (+0.103 to +0.224) | |
| 3 probe - BARE (>= 0.05, lo > 0) | +0.056 (+0.015 to +0.101) | True |
| 4 distracted vs cannot answer even with gold (>= 0.70) | 0.447 (0.390 to 0.503) | False |
- nq: AUROC A 0.701 (n 730)
- popqa: AUROC A 0.829 (n 180)
- 8k: AUROC A 0.747 (n 455)
- 32k: AUROC A 0.703 (n 455)

**Overall: BEFORE IN BETWEEN; AFTER IN BETWEEN**

## Per-layer AUROC A at the chosen sites (fit on dev, C frozen)

| layer | BEFORE | AFTER |
|---|---|---|
| 0 | 0.500 | 0.500 |
| 4 | 0.628 | 0.624 |
| 8 | 0.638 | 0.620 |
| 12 | 0.647 | 0.627 |
| 16 | 0.675 | 0.649 |
| 20 | 0.684 | 0.681 |
| 24 | 0.735 | 0.735 |
| 28 | 0.727 | 0.738 |
| 32 | 0.730 | 0.738 |
| 36 | 0.729 | 0.735 |
| 40 | 0.731 | 0.738 |
| 44 | 0.729 | 0.735 |
| 48 | 0.728 | 0.736 |
| 52 | 0.727 | 0.730 |
| 56 | 0.729 | 0.732 |
| 60 | 0.721 | 0.734 |
| 64 | 0.710 | 0.725 |

## Exploratory: same question, 8K vs 32K, one distracted and one right

- BEFORE: distracted prompt scores higher in 27/52 pairs (0.519)
- AFTER: distracted prompt scores higher in 26/52 pairs (0.500)
- META: distracted prompt scores higher in 29/52 pairs (0.558)

## Use: oracle deletion only when triggered (all test prompts; deletion = gold passages only)

Oracle deletion is an upper bound on any real editor: it keeps exactly the gold passages.

| policy | accuracy | edits |
|---|---|---|
| full context | 0.519 | 0.000 |
| always delete | 0.615 | 1.000 |
| triggered, BEFORE (tau -2.015) | 0.623 | 0.743 |
| triggered, AFTER (tau -2.790) | 0.628 | 0.893 |
- triggered BEFORE: vs always delete +0.81/100 (-0.61 to +2.16); vs full context +10.41/100 (+7.57 to +13.24) -> **NOT WORSE**
- triggered AFTER: vs always delete +1.28/100 (+0.47 to +2.16); vs full context +10.88/100 (+7.84 to +13.99) -> **BETTER THAN ALWAYS**
