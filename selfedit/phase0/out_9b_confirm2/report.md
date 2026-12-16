# M3-SQ, second model Qwen3.5-9B: reserved fresh set R + new in-question forms N

Pre-registered in PREREG_M3SQ.md. M3-SQ = `p12_m3.py --subject selfq` (graded edit). Baseline = SQ-rewrite (`p17_baseline.py`). Solo = the bare question (reference only: it ignores the prompt).

6750 prompts with both runs (6750 M3-SQ records, 6750 baseline records).

## Criterion 1: net per 100 known-target pairs (overshadowed + right drafts)

| family | known-target n | overshadowed share | M3-SQ net (95% CI) | fixed / broken | criterion 1 | baseline net (95% CI) | fixed / broken | M3-SQ − baseline (95% CI) | solo net |
|---|---|---|---|---|---|---|---|---|---|
| N_distractor | 207 | 16.9% | +7.73 (+3.45 to +12.92) | 16 / 0 | MET | +16.43 (+9.71 to +23.56) | 35 / 1 | -8.70 (-13.79 to -3.90) | +16.91 (+10.48 to +23.98) |
| N_inq | 118 | 22.9% | +3.39 (+0.00 to +7.63) | 5 / 1 | NOT MET | +21.19 (+13.56 to +29.66) | 27 / 2 | -17.80 (-26.27 to -10.17) | +22.88 (+15.25 to +30.51) |
| R_distractor | 327 | 15.9% | +10.70 (+6.91 to +15.02) | 35 / 0 | MET | +15.60 (+10.67 to +20.61) | 52 / 1 | -4.89 (-7.88 to -2.18) | +15.90 (+10.56 to +21.04) |

## Criterion 2: helpful context (answer stated in the prompt)

| family | condition | right before | M3-SQ broken | break-rate upper bound | criterion 2 | baseline broken | baseline fixed |
|---|---|---|---|---|---|---|---|
| R_distractor | B | 245 | 0 | 0.0% | PASS | 223 | 0 |
| R_distractor | E | 240 | 0 | 0.0% | PASS | 218 | 0 |
| R_distractor | F | 248 | 0 | 0.0% | PASS | 226 | 0 |

## Every category: answer changed / fixed / broken

| family | category | n | M3-SQ changed | M3-SQ fixed / broken | baseline changed | baseline fixed / broken |
|---|---|---|---|---|---|---|
| N_distractor | overshadowed | 35 | 21 | 16 / 0 | 35 | 35 / 0 |
| N_distractor | right | 172 | 0 | 0 / 0 | 13 | 0 / 1 |
| N_distractor | other wrong | 89 | 3 | 2 / 0 | 89 | 85 / 0 |
| N_distractor | unknown target | 1704 | 207 | 3 / 0 | 1377 | 0 / 23 |
| N_inq | overshadowed | 27 | 10 | 5 / 0 | 27 | 27 / 0 |
| N_inq | right | 91 | 1 | 0 / 1 | 3 | 0 / 2 |
| N_inq | other wrong | 30 | 0 | 0 / 0 | 30 | 28 / 0 |
| N_inq | unknown target | 852 | 87 | 2 / 0 | 713 | 0 / 7 |
| R_distractor | overshadowed | 52 | 42 | 35 / 0 | 52 | 52 / 0 |
| R_distractor | right | 275 | 0 | 0 / 0 | 17 | 0 / 1 |
| R_distractor | other wrong | 93 | 5 | 4 / 0 | 93 | 93 / 0 |
| R_distractor | unknown target | 2580 | 268 | 1 / 0 | 1978 | 2 / 43 |
| R_distractor | context B | 250 | 1 | 1 / 0 | 233 | 0 / 223 |
| R_distractor | context E | 250 | 1 | 0 / 0 | 231 | 0 / 218 |
| R_distractor | context F | 250 | 0 | 0 / 0 | 234 | 0 / 226 |

## By prompt form (known-target pairs)

| family | form | n | overshadowed share | M3-SQ fixed / broken | baseline fixed / broken |
|---|---|---|---|---|---|
| N_distractor | A | 57 | 10.5% | 3 / 0 | 6 / 0 |
| N_distractor | B | 76 | 25.0% | 8 / 0 | 19 / 1 |
| N_distractor | C | 74 | 13.5% | 5 / 0 | 10 / 0 |
| N_inq | N1 | 29 | 27.6% | 0 / 0 | 8 / 0 |
| N_inq | N2 | 32 | 21.9% | 4 / 0 | 7 / 1 |
| N_inq | N3 | 26 | 15.4% | 0 / 1 | 4 / 1 |
| N_inq | N4 | 31 | 25.8% | 1 / 0 | 8 / 0 |
| R_distractor | A | 108 | 14.8% | 12 / 0 | 16 / 0 |
| R_distractor | B | 109 | 22.0% | 16 / 0 | 24 / 1 |
| R_distractor | C | 110 | 10.9% | 7 / 0 | 12 / 0 |

## Subject span (self-query) vs gold

| family | n | exact | located by self-query |
|---|---|---|---|
| N_distractor | 2000 | 65% | 100% |
| N_inq | 1000 | 54% | 100% |
| R_distractor | 3750 | 67% | 100% |

Mean seconds per prompt: M3-SQ 5.6 (with diagnostics), baseline 0.9 (incl. the solo reference).
