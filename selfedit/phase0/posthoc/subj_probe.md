# Counterfactual subject span (dev only)

3084 prompts with probe records (0 missing); first answer token differs from the M3 records on 0.

Regression: rule 'M2' reproduces M3's edit decision on 3084/3084 prompts.

## Subject span vs gold

| rule | dev overshadowed exact / no overlap | dev right exact / no overlap | dev coincidence exact / no overlap | dev B exact / no overlap | dev E exact / no overlap | dev2 overshadowed exact | dev2 right exact |
|---|---|---|---|---|---|---|---|
| M2 | 44% / 14% | 31% / 10% | 40% / 5% | 75% / 3% | 80% / 2% | 55% | 38% |
| b×ret | 30% / 8% | 8% / 36% | 5% / 45% | 0% / 14% | 0% / 10% | 40% | 5% |
| b×ret units | 24% / 12% | 4% / 40% | 2% / 42% | 0% / 10% | 0% / 9% | 31% | 3% |
| keep-type | 24% / 12% | 4% / 40% | 2% / 35% | 0% / 9% | 0% / 10% | 30% | 4% |
| M2 unless | 45% / 7% | 9% / 32% | 8% / 38% | 74% / 2% | 79% / 3% | 55% | 11% |

## M3 decision with each subject rule: dev fixed / broken (edited)

| rule | overshadowed | right | coincidence | B | E |
|---|---|---|---|---|---|
| M2 | 35 / 0 (45) | 0 / 0 (0) | 0 / 0 (0) | 0 / 0 (0) | 0 / 0 (1) |
| b×ret | 39 / 0 (45) | 0 / 4 (4) | 0 / 5 (5) | 0 / 0 (0) | 1 / 1 (3) |
| b×ret units | 45 / 0 (57) | 0 / 3 (3) | 0 / 3 (3) | 0 / 0 (0) | 1 / 1 (2) |
| keep-type | 44 / 0 (53) | 0 / 1 (1) | 0 / 4 (4) | 0 / 0 (0) | 1 / 1 (2) |
| M2 unless | 43 / 0 (53) | 0 / 1 (1) | 0 / 4 (4) | 0 / 0 (0) | 1 / 0 (2) |

Gold subject (ceiling): dev overshadowed fixed 39.


## dev2 half A: known-target n = 709

| rule | net per 100 (95% CI) | fixed / broken | unknown-target edited / fixed / broken |
|---|---|---|---|
| M2 | +1.41 (+0.30 to +2.71) | 10 / 0 | 21 / 3 / 0 |
| b×ret | +1.27 (+0.33 to +2.43) | 9 / 0 | 31 / 3 / 1 |
| b×ret units | +1.27 (+0.14 to +2.69) | 10 / 1 | 39 / 4 / 1 |
| keep-type | +1.41 (+0.39 to +2.75) | 10 / 0 | 35 / 4 / 1 |
| M2 unless | +1.55 (+0.49 to +2.97) | 11 / 0 | 32 / 3 / 1 |

## dev2 half B: known-target n = 592

| rule | net per 100 (95% CI) | fixed / broken | unknown-target edited / fixed / broken |
|---|---|---|---|
| M2 | +2.03 (+0.19 to +4.20) | 13 / 1 | 15 / 3 / 0 |
| b×ret | +0.51 (-1.44 to +2.34) | 9 / 6 | 22 / 1 / 4 |
| b×ret units | +1.01 (-1.72 to +3.49) | 13 / 7 | 31 / 3 / 5 |
| keep-type | +1.52 (-1.11 to +4.10) | 14 / 5 | 30 / 3 / 4 |
| M2 unless | +1.18 (-1.29 to +3.75) | 13 / 6 | 23 / 3 / 3 |

## dev2 half A+B: known-target n = 1301

| rule | net per 100 (95% CI) | fixed / broken | unknown-target edited / fixed / broken |
|---|---|---|---|
| M2 | +1.69 (+0.71 to +3.00) | 23 / 1 | 36 / 6 / 0 |
| b×ret | +0.92 (-0.08 to +2.00) | 18 / 6 | 53 / 4 / 5 |
| b×ret units | +1.15 (-0.29 to +2.39) | 23 / 8 | 70 / 7 / 6 |
| keep-type | +1.46 (+0.00 to +2.86) | 24 / 5 | 65 / 7 / 5 |
| M2 unless | +1.38 (+0.14 to +2.85) | 24 / 6 | 55 / 6 / 4 |

Probed spans per prompt (each one removal pass): 9.8.
