# M3: Phase 1 rule × Phase 2 edit (dev only, graded edit decoded)

797 graded decodes; first token differs from the recorded graded top token for 40 (should be 0).

## dev (labelled groups): edited / fixed / broken

| rule | edit | overshadowed (100) | right (400) | coincidence (40) | B (287) | E (287) |
|---|---|---|---|---|---|---|
| M2 | removal | 51 / 41 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 |
| M2 | graded | 44 / 34 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 |
| M2 + joint | removal | 52 / 42 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 0 / 1 |
| M2 + joint | graded | 45 / 35 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 0 / 1 |
| indep = top token | removal | 53 / 45 / 0 | 5 / 0 / 4 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 |
| indep = top token | graded | 45 / 35 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 |
| no indep | removal | 68 / 54 / 0 | 9 / 0 / 7 | 5 / 0 / 5 | 2 / 0 / 2 | 4 / 2 / 0 |
| no indep | graded | 58 / 43 / 0 | 3 / 0 / 3 | 5 / 0 / 5 | 0 / 0 / 0 | 3 / 1 / 0 |

## dev2 half A: known-target n = 709 (27 overshadowed), unknown-target n = 294

| rule | edit | net per 100 known-target (95% CI) | overshadowed edited / fixed | right edited / broken | other wrong edited / fixed / broken | unknown target edited / fixed / broken |
|---|---|---|---|---|---|---|
| M2 | removal | +0.99 (-0.29 to +2.33) | 16 / 12 | 6 / 5 | 6 / 5 / 0 | 32 / 5 / 0 |
| M2 | graded | +1.13 (+0.27 to +2.27) | 12 / 8 | 0 / 0 | 4 / 2 / 0 | 20 / 3 / 0 |
| M2 + joint | removal | +0.99 (-0.27 to +2.38) | 17 / 12 | 6 / 5 | 6 / 5 / 0 | 35 / 6 / 0 |
| M2 + joint | graded | +1.13 (+0.27 to +2.25) | 13 / 8 | 0 / 0 | 4 / 2 / 0 | 23 / 4 / 0 |
| indep = top token | removal | +0.28 (-1.40 to +2.10) | 19 / 15 | 18 / 13 | 5 / 4 / 0 | 42 / 6 / 0 |
| indep = top token | graded | +1.41 (+0.34 to +2.76) | 14 / 10 | 0 / 0 | 3 / 2 / 0 | 21 / 3 / 0 |
| no indep | removal | -0.99 (-3.16 to +1.31) | 23 / 18 | 31 / 25 | 17 / 15 / 0 | 64 / 12 / 1 |
| no indep | graded | +1.83 (+0.58 to +3.39) | 17 / 13 | 1 / 0 | 14 / 9 / 0 | 32 / 5 / 0 |

## dev2 half B: known-target n = 592 (40 overshadowed), unknown-target n = 223

| rule | edit | net per 100 known-target (95% CI) | overshadowed edited / fixed | right edited / broken | other wrong edited / fixed / broken | unknown target edited / fixed / broken |
|---|---|---|---|---|---|---|
| M2 | removal | +2.03 (+0.00 to +4.52) | 18 / 14 | 3 / 2 | 3 / 2 / 0 | 27 / 5 / 1 |
| M2 | graded | +1.69 (+0.00 to +3.89) | 15 / 11 | 1 / 1 | 3 / 2 / 0 | 14 / 3 / 0 |
| M2 + joint | removal | +2.20 (+0.16 to +5.13) | 20 / 15 | 3 / 2 | 3 / 2 / 0 | 31 / 6 / 1 |
| M2 + joint | graded | +1.86 (+0.00 to +4.32) | 17 / 12 | 1 / 1 | 3 / 2 / 0 | 18 / 4 / 0 |
| indep = top token | removal | +1.86 (-0.67 to +4.62) | 23 / 18 | 9 / 7 | 4 / 3 / 0 | 34 / 5 / 2 |
| indep = top token | graded | +2.03 (+0.17 to +4.36) | 18 / 13 | 2 / 1 | 3 / 2 / 0 | 15 / 3 / 0 |
| no indep | removal | +1.69 (-1.10 to +4.74) | 27 / 21 | 18 / 11 | 17 / 14 / 0 | 70 / 11 / 8 |
| no indep | graded | +2.20 (+0.33 to +4.46) | 21 / 15 | 3 / 2 | 12 / 9 / 0 | 36 / 5 / 5 |

## dev2 half A+B: known-target n = 1301 (67 overshadowed), unknown-target n = 517

| rule | edit | net per 100 known-target (95% CI) | overshadowed edited / fixed | right edited / broken | other wrong edited / fixed / broken | unknown target edited / fixed / broken |
|---|---|---|---|---|---|---|
| M2 | removal | +1.46 (+0.31 to +2.74) | 34 / 26 | 9 / 7 | 9 / 7 / 0 | 59 / 10 / 1 |
| M2 | graded | +1.38 (+0.44 to +2.61) | 27 / 19 | 1 / 1 | 7 / 4 / 0 | 34 / 6 / 0 |
| M2 + joint | removal | +1.54 (+0.32 to +2.93) | 37 / 27 | 9 / 7 | 9 / 7 / 0 | 66 / 12 / 1 |
| M2 + joint | graded | +1.46 (+0.47 to +2.68) | 30 / 20 | 1 / 1 | 7 / 4 / 0 | 41 / 8 / 0 |
| indep = top token | removal | +1.00 (-0.38 to +2.55) | 42 / 33 | 27 / 20 | 9 / 7 / 0 | 76 / 11 / 2 |
| indep = top token | graded | +1.69 (+0.63 to +2.93) | 32 / 23 | 2 / 1 | 6 / 4 / 0 | 36 / 6 / 0 |
| no indep | removal | +0.23 (-1.53 to +2.16) | 50 / 39 | 49 / 36 | 34 / 29 / 0 | 134 / 23 / 9 |
| no indep | graded | +2.00 (+0.91 to +3.27) | 38 / 28 | 4 / 2 | 26 / 18 / 0 | 68 / 10 / 5 |

## Ceiling (gold partner, dev overshadowed 100): removal fixes 76, graded (α_att) fixes 55.

