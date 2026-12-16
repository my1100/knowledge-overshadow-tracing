# M3-SQ, second model Qwen3.5-9B: EntityQuestions + new distractor wordings

Pre-registered in PREREG_M3SQ.md. M3-SQ = `p12_m3.py --subject selfq` (graded edit). Baseline = SQ-rewrite (`p17_baseline.py`). Solo = the bare question (reference only: it ignores the prompt).

5256 prompts with both runs (5256 M3-SQ records, 5256 baseline records).

## Criterion 1: net per 100 known-target pairs (overshadowed + right drafts)

| family | known-target n | overshadowed share | M3-SQ net (95% CI) | fixed / broken | criterion 1 | baseline net (95% CI) | fixed / broken | M3-SQ − baseline (95% CI) | solo net |
|---|---|---|---|---|---|---|---|---|---|
| EQ_distractor | 717 | 4.9% | +1.95 (+0.96 to +3.12) | 14 / 0 | MET | -1.67 (-4.07 to +0.84) | 23 / 35 | +3.63 (+1.39 to +6.20) | +4.88 (+3.06 to +6.99) |
| EQ_inq | 356 | 7.3% | +1.40 (-0.28 to +3.09) | 7 / 2 | NOT MET | +2.25 (-0.84 to +5.34) | 19 / 11 | -0.84 (-3.93 to +2.25) | +7.30 (+4.78 to +10.11) |
| FORMS | 169 | 19.5% | +11.24 (+6.51 to +15.98) | 19 / 0 | MET | +18.34 (+13.02 to +24.26) | 31 / 0 | -7.10 (-11.83 to -2.96) | +19.53 (+13.61 to +25.44) |

## Criterion 2: helpful context (answer stated in the prompt)

| family | condition | right before | M3-SQ broken | break-rate upper bound | criterion 2 | baseline broken | baseline fixed |
|---|---|---|---|---|---|---|---|
| EQ_distractor | B | 249 | 0 | 0.0% | PASS | 136 | 0 |
| EQ_distractor | E | 247 | 0 | 0.0% | PASS | 134 | 0 |
| EQ_distractor | F | 250 | 0 | 0.0% | PASS | 148 | 0 |

## Every category: answer changed / fixed / broken

| family | category | n | M3-SQ changed | M3-SQ fixed / broken | baseline changed | baseline fixed / broken |
|---|---|---|---|---|---|---|
| EQ_distractor | overshadowed | 35 | 20 | 14 / 0 | 35 | 23 / 0 |
| EQ_distractor | right | 682 | 0 | 0 / 0 | 186 | 0 / 35 |
| EQ_distractor | other wrong | 93 | 0 | 0 / 0 | 90 | 82 / 0 |
| EQ_distractor | unknown target | 1190 | 82 | 4 / 0 | 891 | 4 / 76 |
| EQ_distractor | context B | 252 | 0 | 0 / 0 | 156 | 0 / 136 |
| EQ_distractor | context E | 252 | 1 | 1 / 0 | 152 | 0 / 134 |
| EQ_distractor | context F | 252 | 0 | 0 / 0 | 165 | 0 / 148 |
| EQ_inq | overshadowed | 26 | 9 | 7 / 0 | 26 | 19 / 0 |
| EQ_inq | right | 330 | 4 | 0 / 2 | 51 | 0 / 11 |
| EQ_inq | other wrong | 49 | 1 | 0 / 0 | 48 | 47 / 0 |
| EQ_inq | unknown target | 595 | 28 | 0 / 0 | 423 | 1 / 25 |
| FORMS | overshadowed | 33 | 21 | 19 / 0 | 32 | 31 / 0 |
| FORMS | right | 136 | 0 | 0 / 0 | 8 | 0 / 0 |
| FORMS | other wrong | 34 | 5 | 3 / 0 | 33 | 33 / 0 |
| FORMS | unknown target | 1297 | 172 | 4 / 1 | 1016 | 0 / 18 |

## By prompt form (known-target pairs)

| family | form | n | overshadowed share | M3-SQ fixed / broken | baseline fixed / broken |
|---|---|---|---|---|---|
| EQ_distractor | A | 246 | 4.5% | 2 / 0 | 6 / 13 |
| EQ_distractor | B | 238 | 7.1% | 9 / 0 | 12 / 11 |
| EQ_distractor | C | 233 | 3.0% | 3 / 0 | 5 / 11 |
| EQ_inq | N1 | 60 | 11.7% | 1 / 0 | 7 / 0 |
| EQ_inq | N2 | 64 | 10.9% | 3 / 0 | 1 / 5 |
| EQ_inq | N3 | 63 | 1.6% | 0 / 2 | 1 / 2 |
| EQ_inq | N4 | 53 | 3.8% | 1 / 0 | 2 / 3 |
| EQ_inq | QA | 52 | 13.5% | 0 / 0 | 6 / 0 |
| EQ_inq | QB | 64 | 3.1% | 2 / 0 | 2 / 1 |
| FORMS | D1 | 28 | 17.9% | 3 / 0 | 5 / 0 |
| FORMS | D2 | 21 | 19.0% | 3 / 0 | 3 / 0 |
| FORMS | D3 | 34 | 23.5% | 4 / 0 | 8 / 0 |
| FORMS | D4 | 27 | 25.9% | 4 / 0 | 7 / 0 |
| FORMS | D5 | 35 | 22.9% | 4 / 0 | 7 / 0 |
| FORMS | D6 | 24 | 4.2% | 1 / 0 | 1 / 0 |

## Subject span (self-query) vs gold

| family | n | exact | located by self-query |
|---|---|---|---|
| EQ_distractor | 2756 | 69% | 100% |
| EQ_inq | 1000 | 76% | 100% |
| FORMS | 1500 | 61% | 100% |

Mean seconds per prompt: M3-SQ 6.0 (with diagnostics), baseline 1.0 (incl. the solo reference).
