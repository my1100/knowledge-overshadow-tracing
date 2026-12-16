# M3-SQ confirmation, Qwen3.5-27B: reserved fresh set R + new in-question forms N

Pre-registered in PREREG_M3SQ.md. M3-SQ = `p12_m3.py --subject selfq` (graded edit). Baseline = SQ-rewrite (`p17_baseline.py`). Solo = the bare question (reference only: it ignores the prompt).

6750 prompts with both runs (6750 M3-SQ records, 6750 baseline records).

## Criterion 1: net per 100 known-target pairs (overshadowed + right drafts)

| family | known-target n | overshadowed share | M3-SQ net (95% CI) | fixed / broken | criterion 1 | baseline net (95% CI) | fixed / broken | M3-SQ − baseline (95% CI) | solo net |
|---|---|---|---|---|---|---|---|---|---|
| N_distractor | 289 | 10.4% | +4.50 (+1.73 to +7.67) | 13 / 0 | MET | +10.38 (+6.12 to +15.33) | 30 / 0 | -5.88 (-9.54 to -2.83) | +10.38 (+6.27 to +15.20) |
| N_inq | 143 | 16.8% | +0.70 (+0.00 to +2.10) | 1 / 0 | NOT MET | +16.78 (+11.19 to +23.08) | 24 / 0 | -16.08 (-22.38 to -10.49) | +16.78 (+11.19 to +23.08) |
| R_distractor | 448 | 9.8% | +4.69 (+2.65 to +6.90) | 21 / 0 | MET | +9.38 (+5.84 to +13.33) | 44 / 2 | -4.69 (-7.28 to -2.39) | +9.82 (+6.44 to +13.54) |

## Criterion 2: helpful context (answer stated in the prompt)

| family | condition | right before | M3-SQ broken | break-rate upper bound | criterion 2 | baseline broken | baseline fixed |
|---|---|---|---|---|---|---|---|
| R_distractor | B | 241 | 0 | 0.0% | PASS | 211 | 0 |
| R_distractor | E | 229 | 0 | 0.0% | PASS | 199 | 0 |
| R_distractor | F | 247 | 0 | 0.0% | PASS | 217 | 0 |

## Every category: answer changed / fixed / broken

| family | category | n | M3-SQ changed | M3-SQ fixed / broken | baseline changed | baseline fixed / broken |
|---|---|---|---|---|---|---|
| N_distractor | overshadowed | 30 | 17 | 13 / 0 | 30 | 30 / 0 |
| N_distractor | right | 259 | 0 | 0 / 0 | 32 | 0 / 0 |
| N_distractor | other wrong | 69 | 5 | 1 / 0 | 69 | 69 / 0 |
| N_distractor | unknown target | 1642 | 141 | 3 / 1 | 1297 | 3 / 36 |
| N_inq | overshadowed | 24 | 2 | 1 / 0 | 24 | 24 / 0 |
| N_inq | right | 119 | 0 | 0 / 0 | 16 | 0 / 0 |
| N_inq | other wrong | 36 | 1 | 0 / 0 | 35 | 34 / 0 |
| N_inq | unknown target | 821 | 64 | 0 / 1 | 688 | 5 / 9 |
| R_distractor | overshadowed | 44 | 29 | 21 / 0 | 44 | 44 / 0 |
| R_distractor | right | 404 | 0 | 0 / 0 | 59 | 0 / 2 |
| R_distractor | other wrong | 100 | 0 | 0 / 0 | 100 | 99 / 0 |
| R_distractor | unknown target | 2452 | 164 | 7 / 0 | 1972 | 0 / 47 |
| R_distractor | context B | 250 | 3 | 1 / 0 | 225 | 0 / 211 |
| R_distractor | context E | 250 | 0 | 0 / 0 | 217 | 0 / 199 |
| R_distractor | context F | 250 | 0 | 0 / 0 | 226 | 0 / 217 |

## By prompt form (known-target pairs)

| family | form | n | overshadowed share | M3-SQ fixed / broken | baseline fixed / broken |
|---|---|---|---|---|---|
| N_distractor | A | 84 | 6.0% | 3 / 0 | 5 / 0 |
| N_distractor | B | 102 | 15.7% | 6 / 0 | 16 / 0 |
| N_distractor | C | 103 | 8.7% | 4 / 0 | 9 / 0 |
| N_inq | N1 | 37 | 18.9% | 0 / 0 | 7 / 0 |
| N_inq | N2 | 35 | 14.3% | 1 / 0 | 5 / 0 |
| N_inq | N3 | 30 | 16.7% | 0 / 0 | 5 / 0 |
| N_inq | N4 | 41 | 17.1% | 0 / 0 | 7 / 0 |
| R_distractor | A | 151 | 10.6% | 10 / 0 | 16 / 1 |
| R_distractor | B | 155 | 12.3% | 7 / 0 | 19 / 1 |
| R_distractor | C | 142 | 6.3% | 4 / 0 | 9 / 0 |

## Subject span (self-query) vs gold

| family | n | exact | located by self-query |
|---|---|---|---|
| N_distractor | 2000 | 65% | 100% |
| N_inq | 1000 | 50% | 100% |
| R_distractor | 3750 | 72% | 100% |

Mean seconds per prompt: M3-SQ 13.6 (with diagnostics), baseline 2.4 (incl. the solo reference).
