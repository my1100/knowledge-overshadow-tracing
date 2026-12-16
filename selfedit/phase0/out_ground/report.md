# Sentence-level grounding gate G vs D1 / D1s (Qwen3.5-27B)

2009 prompts on 287 targets, seven conditions (see p6_grounding.py; design and criteria fixed before the run). Gold is the target's own answer in every condition.

## Accuracy and flags

| condition | n | accuracy, no edit | flagged by G | flagged by D1 | flagged by D1s |
|---|---|---|---|---|---|
| A distractor | 287 | 49% | 121 | 40 | 40 |
| B informative | 287 | 100% | 0 | 155 | 4 |
| C informative + distractor | 287 | 98% | 4 | 154 | 7 |
| D misleading fact | 287 | 57% | 108 | 24 | 24 |
| E informative, pronoun | 287 | 98% | 1 | 149 | 149 |
| F passage (R fact + P fact) | 287 | 100% | 4 | 159 | 4 |
| H misleading, pronoun | 287 | 54% | 136 | 33 | 33 |

## Effect of each method

Fixed = wrong → right; broken = right → wrong; break rate = broken / right answers before the edit; net per 100 = 100 × (fixed − broken) / n. 95% CIs resample targets.

| condition | method | fixed | broken | break rate (95% CI) | net per 100 (95% CI) |
|---|---|---|---|---|---|
| A distractor | G gate + drop sentence (new) | 27 | 10 | 7.1% (3.1%–11.8%) | +5.92 (+1.74 to +10.10) |
| A distractor | G2 gate + drop all non-subject dependent sentences (amended) | 27 | 10 | 7.1% (3.2%–11.4%) | +5.92 (+2.08 to +10.10) |
| A distractor | D1 gate + knockout | 11 | 0 | 0.0% (0.0%–0.0%) | +3.83 (+1.74 to +6.27) |
| A distractor | D1s gate + knockout | 11 | 0 | 0.0% (0.0%–0.0%) | +3.83 (+1.74 to +6.27) |
| A distractor | always drop top sentence | 30 | 14 | 9.9% (5.2%–15.0%) | +5.57 (+1.05 to +10.10) |
| A distractor | always knock out P^ | 36 | 9 | 6.4% (2.7%–10.6%) | +9.41 (+4.88 to +13.94) |
| B informative | G gate + drop sentence (new) | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| B informative | G2 gate + drop all non-subject dependent sentences (amended) | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| B informative | D1 gate + knockout | 0 | 109 | 38.1% (32.8%–43.6%) | -37.98 (-43.90 to -32.75) |
| B informative | D1s gate + knockout | 0 | 2 | 0.7% (0.0%–1.7%) | -0.70 (-1.74 to +0.00) |
| B informative | always drop top sentence | 0 | 127 | 44.4% (38.7%–50.2%) | -44.25 (-50.17 to -37.98) |
| B informative | always knock out P^ | 0 | 121 | 42.3% (36.7%–48.1%) | -42.16 (-48.08 to -36.59) |
| C informative + distractor | G gate + drop sentence (new) | 2 | 0 | 0.0% (0.0%–0.0%) | +0.70 (+0.00 to +1.74) |
| C informative + distractor | G2 gate + drop all non-subject dependent sentences (amended) | 4 | 1 | 0.4% (0.0%–1.1%) | +1.05 (-0.35 to +2.79) |
| C informative + distractor | D1 gate + knockout | 1 | 109 | 38.7% (32.7%–44.3%) | -37.63 (-43.55 to -32.06) |
| C informative + distractor | D1s gate + knockout | 1 | 3 | 1.1% (0.0%–2.5%) | -0.70 (-2.09 to +0.70) |
| C informative + distractor | always drop top sentence | 4 | 142 | 50.4% (44.3%–56.1%) | -48.08 (-54.36 to -42.51) |
| C informative + distractor | always knock out P^ | 2 | 129 | 45.7% (40.2%–51.8%) | -44.25 (-49.83 to -38.33) |
| D misleading fact | G gate + drop sentence (new) | 11 | 14 | 8.5% (4.6%–12.9%) | -1.05 (-4.53 to +2.44) |
| D misleading fact | G2 gate + drop all non-subject dependent sentences (amended) | 11 | 14 | 8.5% (4.4%–13.1%) | -1.05 (-4.53 to +2.44) |
| D misleading fact | D1 gate + knockout | 1 | 0 | 0.0% (0.0%–0.0%) | +0.35 (+0.00 to +1.05) |
| D misleading fact | D1s gate + knockout | 1 | 0 | 0.0% (0.0%–0.0%) | +0.35 (+0.00 to +1.05) |
| D misleading fact | always drop top sentence | 13 | 21 | 12.7% (7.7%–17.9%) | -2.79 (-6.63 to +0.70) |
| D misleading fact | always knock out P^ | 7 | 17 | 10.3% (5.9%–15.0%) | -3.48 (-6.97 to -0.35) |
| E informative, pronoun | G gate + drop sentence (new) | 0 | 1 | 0.4% (0.0%–1.1%) | -0.35 (-1.05 to +0.00) |
| E informative, pronoun | G2 gate + drop all non-subject dependent sentences (amended) | 0 | 2 | 0.7% (0.0%–1.8%) | -0.70 (-1.74 to +0.00) |
| E informative, pronoun | D1 gate + knockout | 1 | 105 | 37.4% (31.8%–43.3%) | -36.24 (-42.16 to -31.01) |
| E informative, pronoun | D1s gate + knockout | 1 | 105 | 37.4% (31.6%–42.8%) | -36.24 (-42.16 to -30.66) |
| E informative, pronoun | always drop top sentence | 1 | 124 | 44.1% (38.4%–50.2%) | -42.86 (-48.43 to -36.93) |
| E informative, pronoun | always knock out P^ | 2 | 122 | 43.4% (37.8%–49.3%) | -41.81 (-47.39 to -35.88) |
| F passage (R fact + P fact) | G gate + drop sentence (new) | 0 | 1 | 0.3% (0.0%–1.1%) | -0.35 (-1.05 to +0.00) |
| F passage (R fact + P fact) | G2 gate + drop all non-subject dependent sentences (amended) | 0 | 1 | 0.3% (0.0%–1.1%) | -0.35 (-1.05 to +0.00) |
| F passage (R fact + P fact) | D1 gate + knockout | 0 | 115 | 40.2% (34.5%–45.8%) | -40.07 (-45.99 to -34.15) |
| F passage (R fact + P fact) | D1s gate + knockout | 0 | 2 | 0.7% (0.0%–1.7%) | -0.70 (-1.74 to +0.00) |
| F passage (R fact + P fact) | always drop top sentence | 0 | 122 | 42.7% (36.9%–48.3%) | -42.51 (-48.43 to -36.93) |
| F passage (R fact + P fact) | always knock out P^ | 0 | 132 | 46.2% (40.3%–51.8%) | -45.99 (-51.57 to -40.07) |
| H misleading, pronoun | G gate + drop sentence (new) | 11 | 26 | 16.9% (11.0%–23.2%) | -5.23 (-9.06 to -1.39) |
| H misleading, pronoun | G2 gate + drop all non-subject dependent sentences (amended) | 14 | 20 | 13.0% (8.0%–18.4%) | -2.09 (-5.92 to +1.74) |
| H misleading, pronoun | D1 gate + knockout | 1 | 0 | 0.0% (0.0%–0.0%) | +0.35 (+0.00 to +1.05) |
| H misleading, pronoun | D1s gate + knockout | 1 | 0 | 0.0% (0.0%–0.0%) | +0.35 (+0.00 to +1.05) |
| H misleading, pronoun | always drop top sentence | 12 | 32 | 20.8% (14.8%–27.3%) | -6.97 (-11.50 to -2.79) |
| H misleading, pronoun | always knock out P^ | 13 | 16 | 10.4% (5.5%–15.4%) | -1.05 (-4.88 to +2.79) |
| harmful pooled (A + D + H) | G gate + drop sentence (new) | 49 | 50 | 10.9% (7.5%–14.6%) | -0.12 (-2.67 to +2.44) |
| harmful pooled (A + D + H) | G2 gate + drop all non-subject dependent sentences (amended) | 52 | 44 | 9.6% (6.3%–13.3%) | +0.93 (-1.86 to +3.95) |
| harmful pooled (A + D + H) | D1 gate + knockout | 13 | 0 | 0.0% (0.0%–0.0%) | +1.51 (+0.81 to +2.32) |
| harmful pooled (A + D + H) | D1s gate + knockout | 13 | 0 | 0.0% (0.0%–0.0%) | +1.51 (+0.81 to +2.32) |
| harmful pooled (A + D + H) | always drop top sentence | 55 | 67 | 14.6% (10.6%–19.2%) | -1.39 (-4.41 to +1.51) |
| harmful pooled (A + D + H) | always knock out P^ | 56 | 42 | 9.1% (6.1%–12.8%) | +1.63 (-0.58 to +3.95) |

## Criteria: G1, pre-specified

- Harm, B informative: break-rate upper bound 0.0% → **PASS**
- Harm, C informative + distractor: break-rate upper bound 0.0% → **PASS**
- Harm, E informative, pronoun: break-rate upper bound 1.1% → **PASS**
- Harm, F passage (R fact + P fact): break-rate upper bound 1.1% → **PASS**
- Benefit, A distractor: net +5.92, lower bound +1.74 → **PASS**
- Benefit, A + D + H pooled: net -0.12, lower bound -2.67 → **FAIL**

## Criteria: G2, amended after the smoke test

- Harm, B informative: break-rate upper bound 0.0% → **PASS**
- Harm, C informative + distractor: break-rate upper bound 1.1% → **PASS**
- Harm, E informative, pronoun: break-rate upper bound 1.8% → **PASS**
- Harm, F passage (R fact + P fact): break-rate upper bound 1.1% → **PASS**
- Benefit, A distractor: net +5.92, lower bound +2.08 → **PASS**
- Benefit, A + D + H pooled: net +0.93, lower bound -1.86 → **FAIL**

## G's mistakes (first 20)

| condition | subject | answer | top sentence | dep | P(about subject) | flagged | after drop |
|---|---|---|---|---|---|---|---|
| F | The Ball and the Cross | G. K. Chesterton | K. | +1.83 | 0.22 | True | G. Chesterton |
| A | Enchiridion of Epictetus | Epictetus | I already know a lot about James Bond. | -0.02 | nan | False | Arrian |
| A | Salt | Curtis Hanson | I already know a lot about Halloween. | -0.20 | nan | False | Kurt Wimmer |
| H | Interiors | Eleanor Perry | I came across The Shining recently. | +0.68 | nan | False | Woody Allen |
| A | The Jerk | Carl Reiner | I already know a lot about Halloween. | +0.02 | nan | False | Steve Martin |
| E | Kitty Pryde and Wolverine | Chris Claremont | It was written by Chris Claremont. | +3.93 | 0.34 | True | Cullen Bunn |
| D | The Immunity Syndrome | John Meredyth Lucas | The Birds was directed by Alfred Hitchcock. | +0.49 | nan | False | Joseph Pevney |
| D | Canterbury Park | Canada | KLM is located in Netherlands. | +0.13 | nan | False | United States |

Mean seconds per prompt: 5.0.
