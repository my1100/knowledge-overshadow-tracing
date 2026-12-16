# M3-SQ generality, Qwen3.5-27B: EntityQuestions + new distractor wordings

Pre-registered in PREREG_M3SQ.md. M3-SQ = `p12_m3.py --subject selfq` (graded edit). Baseline = SQ-rewrite (`p17_baseline.py`). Solo = the bare question (reference only: it ignores the prompt).

5256 prompts with both runs (5256 M3-SQ records, 5256 baseline records).

## Criterion 1: net per 100 known-target pairs (overshadowed + right drafts)

| family | known-target n | overshadowed share | M3-SQ net (95% CI) | fixed / broken | criterion 1 | baseline net (95% CI) | fixed / broken | M3-SQ − baseline (95% CI) | solo net |
|---|---|---|---|---|---|---|---|---|---|
| EQ_distractor | 868 | 3.2% | +1.15 (+0.45 to +2.08) | 10 / 0 | MET | +3.23 (+1.94 to +4.63) | 28 / 0 | -2.07 (-3.27 to -1.03) | +3.23 (+1.86 to +4.69) |
| EQ_inq | 415 | 6.5% | -0.24 (-1.45 to +0.96) | 3 / 4 | NOT MET | +6.02 (+3.61 to +8.43) | 26 / 1 | -6.27 (-8.92 to -3.86) | +6.51 (+4.33 to +8.92) |
| FORMS | 232 | 8.6% | +2.16 (+0.43 to +4.31) | 5 / 0 | MET | +8.19 (+4.31 to +12.07) | 20 / 1 | -6.03 (-9.48 to -3.02) | +8.62 (+5.17 to +12.50) |

## Criterion 2: helpful context (answer stated in the prompt)

| family | condition | right before | M3-SQ broken | break-rate upper bound | criterion 2 | baseline broken | baseline fixed |
|---|---|---|---|---|---|---|---|
| EQ_distractor | B | 250 | 0 | 0.0% | PASS | 115 | 0 |
| EQ_distractor | E | 248 | 0 | 0.0% | PASS | 114 | 0 |
| EQ_distractor | F | 250 | 0 | 0.0% | PASS | 115 | 0 |

## Every category: answer changed / fixed / broken

| family | category | n | M3-SQ changed | M3-SQ fixed / broken | baseline changed | baseline fixed / broken |
|---|---|---|---|---|---|---|
| EQ_distractor | overshadowed | 28 | 15 | 10 / 0 | 28 | 28 / 0 |
| EQ_distractor | right | 840 | 0 | 0 / 0 | 128 | 0 / 0 |
| EQ_distractor | other wrong | 108 | 0 | 0 / 0 | 108 | 108 / 0 |
| EQ_distractor | unknown target | 1024 | 60 | 0 / 0 | 742 | 0 / 87 |
| EQ_distractor | context B | 252 | 0 | 0 / 0 | 147 | 0 / 115 |
| EQ_distractor | context E | 252 | 1 | 0 / 0 | 143 | 0 / 114 |
| EQ_distractor | context F | 252 | 0 | 0 / 0 | 146 | 0 / 115 |
| EQ_inq | overshadowed | 27 | 3 | 3 / 0 | 27 | 26 / 0 |
| EQ_inq | right | 388 | 5 | 0 / 4 | 62 | 0 / 1 |
| EQ_inq | other wrong | 73 | 0 | 0 / 0 | 73 | 72 / 0 |
| EQ_inq | unknown target | 512 | 30 | 0 / 1 | 397 | 2 / 33 |
| FORMS | overshadowed | 20 | 10 | 5 / 0 | 20 | 20 / 0 |
| FORMS | right | 212 | 0 | 0 / 0 | 15 | 0 / 1 |
| FORMS | other wrong | 46 | 0 | 0 / 0 | 46 | 46 / 0 |
| FORMS | unknown target | 1222 | 111 | 4 / 1 | 985 | 1 / 31 |

## By prompt form (known-target pairs)

| family | form | n | overshadowed share | M3-SQ fixed / broken | baseline fixed / broken |
|---|---|---|---|---|---|
| EQ_distractor | A | 287 | 5.2% | 5 / 0 | 15 / 0 |
| EQ_distractor | B | 281 | 3.9% | 5 / 0 | 11 / 0 |
| EQ_distractor | C | 300 | 0.7% | 0 / 0 | 2 / 0 |
| EQ_inq | N1 | 77 | 9.1% | 0 / 0 | 7 / 0 |
| EQ_inq | N2 | 70 | 7.1% | 2 / 0 | 4 / 0 |
| EQ_inq | N3 | 72 | 6.9% | 0 / 2 | 5 / 1 |
| EQ_inq | N4 | 59 | 6.8% | 1 / 0 | 4 / 0 |
| EQ_inq | QA | 61 | 8.2% | 0 / 2 | 5 / 0 |
| EQ_inq | QB | 76 | 1.3% | 0 / 0 | 1 / 0 |
| FORMS | D1 | 37 | 2.7% | 0 / 0 | 1 / 0 |
| FORMS | D2 | 38 | 5.3% | 0 / 0 | 2 / 0 |
| FORMS | D3 | 46 | 15.2% | 3 / 0 | 7 / 0 |
| FORMS | D4 | 39 | 10.3% | 0 / 0 | 4 / 0 |
| FORMS | D5 | 42 | 14.3% | 2 / 0 | 6 / 1 |
| FORMS | D6 | 30 | 0.0% | 0 / 0 | 0 / 0 |

## Subject span (self-query) vs gold

| family | n | exact | located by self-query |
|---|---|---|---|
| EQ_distractor | 2756 | 74% | 100% |
| EQ_inq | 1000 | 75% | 100% |
| FORMS | 1500 | 61% | 100% |

Mean seconds per prompt: M3-SQ 14.0 (with diagnostics), baseline 2.6 (incl. the solo reference).
