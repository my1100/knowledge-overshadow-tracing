# M3 development: decision rules and edits (dev only)

dev 1114 prompts, dev2 1970 prompts ({'unknown target': 517, 'right': 1234, 'other wrong': 152, 'overshadowed': 67}; half A 1076).

Regression: M2 rebuilt from these records agrees with the M2 dev run on the flag for 1114/1114 prompts and on the answer for 1114/1114.

## dev (labelled groups): flagged / fixed / broken

| rule | overshadowed (100) | right (400) | coincidence (40) | B (287) | E (287) |
|---|---|---|---|---|---|
| M2 | 51 / 41 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 |
| M2 + joint | 52 / 42 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 0 / 1 |
| indep = top token | 53 / 45 / 0 | 5 / 0 / 4 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 |
| indep = top token + joint | 54 / 46 / 0 | 5 / 0 / 4 | 0 / 0 / 0 | 0 / 0 / 0 | 5 / 0 / 3 |
| no indep | 68 / 54 / 0 | 9 / 0 / 7 | 5 / 0 / 5 | 2 / 0 / 2 | 4 / 2 / 0 |
| M2 + accept conf1 | 27 / 27 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 |
| M2 + accept confseq | 24 / 21 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 |
| indep top + accept conf1 | 27 / 27 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 |
| indep top + accept confseq | 24 / 21 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 |
| indep top + accept confseq + joint | 27 / 24 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 0 |
| no indep + accept conf1 | 38 / 35 / 0 | 1 / 0 / 0 | 2 / 0 / 2 | 0 / 0 / 0 | 3 / 2 / 0 |
| no indep + accept confseq | 31 / 27 / 0 | 3 / 0 / 2 | 2 / 0 / 2 | 0 / 0 / 0 | 2 / 1 / 0 |
| no indep + accept confseq + joint | 36 / 32 / 0 | 4 / 0 / 2 | 3 / 0 / 3 | 0 / 0 / 0 | 4 / 1 / 0 |
| no indep, no llr + accept confseq | 38 / 32 / 0 | 12 / 0 / 9 | 10 / 0 / 9 | 0 / 0 / 0 | 3 / 1 / 0 |
| no text: M2 checks | 54 / 44 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 30 / 0 / 26 | 62 / 0 / 54 |
| no text: indep top + accept confseq | 24 / 21 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 8 / 0 / 6 | 5 / 0 / 2 |
| no text: no indep + accept confseq | 31 / 27 / 0 | 3 / 0 / 2 | 2 / 0 / 2 | 10 / 0 / 8 | 7 / 1 / 3 |
| no text: no indep, no llr + accept confseq | 38 / 32 / 0 | 13 / 0 / 9 | 10 / 0 / 9 | 10 / 0 / 8 | 8 / 1 / 3 |

## dev2 half A: known-target pairs n = 709 (27 overshadowed), unknown-target n = 294

| rule | net per 100 known-target (95% CI) | overshadowed flagged / fixed | right flagged / broken | other wrong flagged / fixed | unknown target edited / fixed / broken |
|---|---|---|---|---|---|
| M2 | +0.99 (-0.32 to +2.36) | 16 / 12 | 6 / 5 | 6 / 5 | 32 / 5 / 0 |
| M2 + joint | +0.99 (-0.29 to +2.30) | 17 / 12 | 6 / 5 | 6 / 5 | 35 / 6 / 0 |
| indep = top token | +0.28 (-1.48 to +2.17) | 19 / 15 | 18 / 13 | 5 / 4 | 42 / 6 / 0 |
| indep = top token + joint | +0.14 (-1.63 to +1.86) | 20 / 15 | 20 / 14 | 5 / 4 | 46 / 7 / 0 |
| no indep | -0.99 (-3.22 to +1.31) | 23 / 18 | 31 / 25 | 17 / 15 | 64 / 12 / 1 |
| M2 + accept conf1 | +0.85 (+0.29 to +1.54) | 7 / 6 | 0 / 0 | 6 / 5 | 11 / 2 / 0 |
| M2 + accept confseq | +1.13 (+0.39 to +2.14) | 9 / 8 | 0 / 0 | 5 / 4 | 11 / 2 / 0 |
| indep top + accept conf1 | +0.85 (+0.26 to +1.58) | 7 / 6 | 2 / 0 | 5 / 4 | 12 / 1 / 0 |
| indep top + accept confseq | +1.27 (+0.51 to +2.24) | 10 / 9 | 2 / 0 | 4 / 3 | 13 / 2 / 0 |
| indep top + accept confseq + joint | +1.13 (+0.00 to +2.29) | 11 / 10 | 4 / 2 | 4 / 3 | 17 / 2 / 0 |
| no indep + accept conf1 | +0.42 (-0.85 to +1.84) | 11 / 9 | 8 / 6 | 15 / 13 | 26 / 7 / 1 |
| no indep + accept confseq | +1.41 (+0.16 to +2.81) | 14 / 12 | 4 / 2 | 14 / 12 | 27 / 8 / 0 |
| no indep + accept confseq + joint | +1.27 (-0.15 to +3.02) | 15 / 13 | 6 / 4 | 17 / 15 | 36 / 8 / 1 |
| no indep, no llr + accept confseq | -0.56 (-2.33 to +0.96) | 15 / 12 | 25 / 16 | 47 / 36 | 90 / 17 / 7 |
| no text: M2 checks | +0.99 (-0.16 to +2.37) | 16 / 12 | 6 / 5 | 6 / 5 | 32 / 5 / 0 |
| no text: indep top + accept confseq | +1.27 (+0.46 to +2.32) | 10 / 9 | 2 / 0 | 4 / 3 | 13 / 2 / 0 |
| no text: no indep + accept confseq | +1.41 (+0.14 to +2.76) | 14 / 12 | 4 / 2 | 15 / 13 | 28 / 8 / 0 |
| no text: no indep, no llr + accept confseq | -0.56 (-2.16 to +1.15) | 15 / 12 | 25 / 16 | 48 / 37 | 91 / 17 / 7 |

## dev2 half B: known-target pairs n = 592 (40 overshadowed), unknown-target n = 223

| rule | net per 100 known-target (95% CI) | overshadowed flagged / fixed | right flagged / broken | other wrong flagged / fixed | unknown target edited / fixed / broken |
|---|---|---|---|---|---|
| M2 | +2.03 (+0.00 to +4.82) | 18 / 14 | 3 / 2 | 3 / 2 | 27 / 5 / 1 |
| M2 + joint | +2.20 (+0.17 to +5.04) | 20 / 15 | 3 / 2 | 3 / 2 | 31 / 6 / 1 |
| indep = top token | +1.86 (-0.73 to +4.44) | 23 / 18 | 9 / 7 | 4 / 3 | 34 / 5 / 2 |
| indep = top token + joint | +2.03 (-0.69 to +4.93) | 25 / 19 | 9 / 7 | 4 / 3 | 36 / 5 / 2 |
| no indep | +1.69 (-1.23 to +4.83) | 27 / 21 | 18 / 11 | 17 / 14 | 70 / 11 / 8 |
| M2 + accept conf1 | +1.01 (+0.00 to +2.29) | 8 / 7 | 1 / 1 | 2 / 2 | 9 / 1 / 0 |
| M2 + accept confseq | +0.84 (+0.16 to +1.83) | 9 / 5 | 1 / 0 | 3 / 2 | 11 / 1 / 1 |
| indep top + accept conf1 | +1.18 (-0.20 to +2.63) | 11 / 10 | 3 / 3 | 2 / 2 | 11 / 1 / 0 |
| indep top + accept confseq | +0.68 (-0.66 to +1.95) | 12 / 7 | 4 / 3 | 4 / 3 | 12 / 1 / 1 |
| indep top + accept confseq + joint | +1.18 (-0.19 to +2.66) | 16 / 10 | 4 / 3 | 4 / 3 | 15 / 1 / 1 |
| no indep + accept conf1 | +1.35 (-0.52 to +3.30) | 14 / 13 | 5 / 5 | 13 / 12 | 27 / 3 / 2 |
| no indep + accept confseq | +0.51 (-0.92 to +2.16) | 14 / 9 | 7 / 6 | 12 / 10 | 27 / 5 / 2 |
| no indep + accept confseq + joint | +1.18 (-0.65 to +3.13) | 19 / 13 | 7 / 6 | 14 / 12 | 32 / 5 / 3 |
| no indep, no llr + accept confseq | -1.52 (-3.78 to +0.59) | 14 / 9 | 32 / 18 | 43 / 32 | 87 / 15 / 12 |
| no text: M2 checks | +2.53 (+0.35 to +5.25) | 21 / 17 | 3 / 2 | 3 / 2 | 27 / 5 / 1 |
| no text: indep top + accept confseq | +1.18 (-0.19 to +2.86) | 15 / 10 | 4 / 3 | 4 / 3 | 13 / 1 / 1 |
| no text: no indep + accept confseq | +1.01 (-0.81 to +2.90) | 17 / 12 | 7 / 6 | 13 / 11 | 28 / 5 / 2 |
| no text: no indep, no llr + accept confseq | -0.84 (-3.62 to +1.67) | 18 / 13 | 32 / 18 | 44 / 33 | 90 / 17 / 12 |

## dev2 half A+B: known-target pairs n = 1301 (67 overshadowed), unknown-target n = 517

| rule | net per 100 known-target (95% CI) | overshadowed flagged / fixed | right flagged / broken | other wrong flagged / fixed | unknown target edited / fixed / broken |
|---|---|---|---|---|---|
| M2 | +1.46 (+0.37 to +2.91) | 34 / 26 | 9 / 7 | 9 / 7 | 59 / 10 / 1 |
| M2 + joint | +1.54 (+0.32 to +3.11) | 37 / 27 | 9 / 7 | 9 / 7 | 66 / 12 / 1 |
| indep = top token | +1.00 (-0.49 to +2.48) | 42 / 33 | 27 / 20 | 9 / 7 | 76 / 11 / 2 |
| indep = top token + joint | +1.00 (-0.55 to +2.69) | 45 / 34 | 29 / 21 | 9 / 7 | 82 / 12 / 2 |
| no indep | +0.23 (-1.50 to +2.22) | 50 / 39 | 49 / 36 | 34 / 29 | 134 / 23 / 9 |
| M2 + accept conf1 | +0.92 (+0.36 to +1.60) | 15 / 13 | 1 / 1 | 8 / 7 | 20 / 3 / 0 |
| M2 + accept confseq | +1.00 (+0.48 to +1.72) | 18 / 13 | 1 / 0 | 8 / 6 | 22 / 3 / 1 |
| indep top + accept conf1 | +1.00 (+0.29 to +1.81) | 18 / 16 | 5 / 3 | 7 / 6 | 23 / 2 / 0 |
| indep top + accept confseq | +1.00 (+0.24 to +1.80) | 22 / 16 | 6 / 3 | 8 / 6 | 25 / 3 / 1 |
| indep top + accept confseq + joint | +1.15 (+0.30 to +2.12) | 27 / 20 | 8 / 5 | 8 / 6 | 32 / 3 / 1 |
| no indep + accept conf1 | +0.85 (-0.29 to +1.96) | 25 / 22 | 13 / 11 | 28 / 25 | 53 / 10 / 3 |
| no indep + accept confseq | +1.00 (+0.00 to +2.01) | 28 / 21 | 11 / 8 | 26 / 22 | 54 / 13 / 2 |
| no indep + accept confseq + joint | +1.23 (+0.00 to +2.52) | 34 / 26 | 13 / 10 | 31 / 27 | 68 / 13 / 4 |
| no indep, no llr + accept confseq | -1.00 (-2.39 to +0.29) | 29 / 21 | 57 / 34 | 90 / 68 | 177 / 32 / 19 |
| no text: M2 checks | +1.69 (+0.48 to +3.19) | 37 / 29 | 9 / 7 | 9 / 7 | 59 / 10 / 1 |
| no text: indep top + accept confseq | +1.23 (+0.45 to +2.15) | 25 / 19 | 6 / 3 | 8 / 6 | 26 / 3 / 1 |
| no text: no indep + accept confseq | +1.23 (+0.15 to +2.38) | 31 / 24 | 11 / 8 | 28 / 24 | 56 / 13 / 2 |
| no text: no indep, no llr + accept confseq | -0.69 (-2.22 to +0.74) | 33 / 25 | 57 / 34 | 92 / 70 | 181 / 34 / 19 |

## Phase 2: graded scaling of the span instead of removal (first-token proxy)

'flips' = the top token is no longer the draft token; 'as removal' = the top token equals the one full removal gives.

| span | n | α = 0.5 flips / as removal | α = 0.25 flips / as removal | α_att flips / as removal (median α_att) | removal flips |
|---|---|---|---|---|---|
| overshadowed, gold partner (removal fixes) | 76 | 79% / 58% | 95% / 82% | 83% / 64% (0.32) | 100% |
| overshadowed, gold partner (removal changes the answer) | 87 | 80% / 56% | 94% / 75% | 84% / 62% (0.32) | 100% |
| right: right draft, any candidate whose removal changes the answer (forced edit = harm) | 63 | 30% / 16% | 48% / 30% | 22% / 10% (0.64) | 100% |
| B: right draft, any candidate whose removal changes the answer (forced edit = harm) | 176 | 9% / 5% | 40% / 27% | 43% / 31% (0.34) | 100% |
| B: ... candidate is the stated answer | 113 | 7% / 3% | 38% / 25% | 52% / 40% (0.21) | 100% |
| E: right draft, any candidate whose removal changes the answer (forced edit = harm) | 140 | 30% / 21% | 68% / 53% | 71% / 60% (0.23) | 100% |
| E: ... candidate is the stated answer | 107 | 28% / 19% | 66% / 51% | 75% / 64% (0.19) | 100% |
| dev2 right: any candidate whose removal changes the answer (harm) | 235 | 24% / 15% | 46% / 31% | 15% / 10% (0.66) | 100% |
| dev2 overshadowed: candidates whose removal fixes | 55 | 64% / 40% | 87% / 69% | 67% / 51% (0.35) | 100% |

## Ceiling on dev overshadowed (gold spans)

- gold partner removal changes the top token: 87/100
- ... and fixes: 76/100
- ... fixes and gold subject keeps the draft on top: 66/100
- ... fixes and lpR(gold) >= lp*: 63/100
- ... fixes and edited answer at least as confident (confseq): 32/100
- joint candidate fixes: 76/100
- some single candidate fixes: 72/100
- some candidate (incl. joint) fixes: 80/100

Mean seconds per prompt: dev 12.9, dev2 10.6.
