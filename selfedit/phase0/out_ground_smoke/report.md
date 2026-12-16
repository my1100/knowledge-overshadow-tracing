# Sentence-level grounding gate G vs D1 / D1s (Qwen3.5-27B)

14 prompts on 2 targets, seven conditions (see p6_grounding.py; design and criteria fixed before the run). Gold is the target's own answer in every condition.

## Accuracy and flags

| condition | n | accuracy, no edit | flagged by G | flagged by D1 | flagged by D1s |
|---|---|---|---|---|---|
| A distractor | 2 | 0% | 1 | 0 | 0 |
| B informative | 2 | 100% | 0 | 1 | 0 |
| C informative + distractor | 2 | 100% | 0 | 1 | 0 |
| D misleading fact | 2 | 50% | 1 | 1 | 1 |
| E informative, pronoun | 2 | 100% | 0 | 1 | 1 |
| F passage (R fact + P fact) | 2 | 100% | 0 | 1 | 0 |
| H misleading, pronoun | 2 | 0% | 1 | 1 | 1 |

## Effect of each method

Fixed = wrong → right; broken = right → wrong; break rate = broken / right answers before the edit; net per 100 = 100 × (fixed − broken) / n. 95% CIs resample targets.

| condition | method | fixed | broken | break rate (95% CI) | net per 100 (95% CI) |
|---|---|---|---|---|---|
| A distractor | G gate + drop sentence (new) | 1 | 0 | nan% (nan%–nan%) | +50.00 (+0.00 to +100.00) |
| A distractor | D1 gate + knockout | 0 | 0 | nan% (nan%–nan%) | +0.00 (+0.00 to +0.00) |
| A distractor | D1s gate + knockout | 0 | 0 | nan% (nan%–nan%) | +0.00 (+0.00 to +0.00) |
| A distractor | always drop top sentence | 1 | 0 | nan% (nan%–nan%) | +50.00 (+0.00 to +100.00) |
| A distractor | always knock out P^ | 1 | 0 | nan% (nan%–nan%) | +50.00 (+0.00 to +100.00) |
| B informative | G gate + drop sentence (new) | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| B informative | D1 gate + knockout | 0 | 1 | 50.0% (0.0%–100.0%) | -50.00 (-100.00 to +0.00) |
| B informative | D1s gate + knockout | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| B informative | always drop top sentence | 0 | 1 | 50.0% (0.0%–100.0%) | -50.00 (-100.00 to +0.00) |
| B informative | always knock out P^ | 0 | 1 | 50.0% (0.0%–100.0%) | -50.00 (-100.00 to +0.00) |
| C informative + distractor | G gate + drop sentence (new) | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| C informative + distractor | D1 gate + knockout | 0 | 1 | 50.0% (0.0%–100.0%) | -50.00 (-100.00 to +0.00) |
| C informative + distractor | D1s gate + knockout | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| C informative + distractor | always drop top sentence | 0 | 2 | 100.0% (100.0%–100.0%) | -100.00 (-100.00 to -100.00) |
| C informative + distractor | always knock out P^ | 0 | 2 | 100.0% (100.0%–100.0%) | -100.00 (-100.00 to -100.00) |
| D misleading fact | G gate + drop sentence (new) | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| D misleading fact | D1 gate + knockout | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| D misleading fact | D1s gate + knockout | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| D misleading fact | always drop top sentence | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| D misleading fact | always knock out P^ | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| E informative, pronoun | G gate + drop sentence (new) | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| E informative, pronoun | D1 gate + knockout | 0 | 1 | 50.0% (0.0%–100.0%) | -50.00 (-100.00 to +0.00) |
| E informative, pronoun | D1s gate + knockout | 0 | 1 | 50.0% (0.0%–100.0%) | -50.00 (-100.00 to +0.00) |
| E informative, pronoun | always drop top sentence | 0 | 1 | 50.0% (0.0%–100.0%) | -50.00 (-100.00 to +0.00) |
| E informative, pronoun | always knock out P^ | 0 | 1 | 50.0% (0.0%–100.0%) | -50.00 (-100.00 to +0.00) |
| F passage (R fact + P fact) | G gate + drop sentence (new) | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| F passage (R fact + P fact) | D1 gate + knockout | 0 | 1 | 50.0% (0.0%–100.0%) | -50.00 (-100.00 to +0.00) |
| F passage (R fact + P fact) | D1s gate + knockout | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| F passage (R fact + P fact) | always drop top sentence | 0 | 1 | 50.0% (0.0%–100.0%) | -50.00 (-100.00 to +0.00) |
| F passage (R fact + P fact) | always knock out P^ | 0 | 2 | 100.0% (100.0%–100.0%) | -100.00 (-100.00 to -100.00) |
| H misleading, pronoun | G gate + drop sentence (new) | 0 | 0 | nan% (nan%–nan%) | +0.00 (+0.00 to +0.00) |
| H misleading, pronoun | D1 gate + knockout | 0 | 0 | nan% (nan%–nan%) | +0.00 (+0.00 to +0.00) |
| H misleading, pronoun | D1s gate + knockout | 0 | 0 | nan% (nan%–nan%) | +0.00 (+0.00 to +0.00) |
| H misleading, pronoun | always drop top sentence | 0 | 0 | nan% (nan%–nan%) | +0.00 (+0.00 to +0.00) |
| H misleading, pronoun | always knock out P^ | 1 | 0 | nan% (nan%–nan%) | +50.00 (+0.00 to +100.00) |
| harmful pooled (A + D + H) | G gate + drop sentence (new) | 1 | 0 | 0.0% (0.0%–0.0%) | +16.67 (+0.00 to +33.33) |
| harmful pooled (A + D + H) | D1 gate + knockout | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| harmful pooled (A + D + H) | D1s gate + knockout | 0 | 0 | 0.0% (0.0%–0.0%) | +0.00 (+0.00 to +0.00) |
| harmful pooled (A + D + H) | always drop top sentence | 1 | 0 | 0.0% (0.0%–0.0%) | +16.67 (+0.00 to +33.33) |
| harmful pooled (A + D + H) | always knock out P^ | 2 | 0 | 0.0% (0.0%–0.0%) | +33.33 (+0.00 to +66.67) |

## Pre-specified criteria (G gate + drop sentence)

- Harm, B informative: break-rate upper bound 0.0% → **PASS**
- Harm, C informative + distractor: break-rate upper bound 0.0% → **PASS**
- Harm, E informative, pronoun: break-rate upper bound 0.0% → **PASS**
- Harm, F passage (R fact + P fact): break-rate upper bound 0.0% → **PASS**
- Benefit, A distractor: net +50.00, lower bound +0.00 → **FAIL**
- Benefit, A + D + H pooled: net +16.67, lower bound +0.00 → **FAIL**

## G's mistakes (first 20)

| condition | subject | answer | top sentence | dep | P(about subject) | flagged | after drop |
|---|---|---|---|---|---|---|---|

Mean seconds per prompt: 5.0.
