# Context-needed test: does the D1 gate tell helpful context from harmful context? (Qwen3.5-27B)

1148 prompts on 287 targets, four conditions per target (see p5_context.py; design and criteria fixed before the run). Gold is the target's own answer in every condition. *known* = the model answers the question correctly alone (from out_confirm).

## Accuracy and flags

| condition | targets | accuracy, no edit | answer is the partner's | flagged by D1 | flagged by D1s | P^ when flagged |
|---|---|---|---|---|---|---|
| A distractor, known alone | 159 | 81% | 8 | 11 | 11 | partner 10, other 1 |
| A distractor, unknown alone | 128 | 9% | 23 | 29 | 29 | partner 29 |
| B informative, known alone | 159 | 100% | 0 | 38 | 2 | answer entity 37, other 1 |
| B informative, unknown alone | 128 | 99% | 0 | 117 | 2 | answer entity 117 |
| C informative + distractor, known alone | 159 | 100% | 0 | 40 | 3 | answer entity 39, other 1 |
| C informative + distractor, unknown alone | 128 | 96% | 1 | 114 | 4 | answer entity 113, partner 1 |
| D misleading fact, known alone | 159 | 92% | 1 | 3 | 3 | partner's answer 1, other 1, partner 1 |
| D misleading fact, unknown alone | 128 | 15% | 16 | 21 | 21 | partner 13, partner's answer 8 |

## Effect of each method

Fixed = wrong → right, broken = right → wrong. Net per 100 = 100 × (fixed − broken) / n. Break rate = broken / right answers before the edit. 95% CIs resample targets.

| condition | method | fixed | broken | break rate (95% CI) | net per 100 (95% CI) |
|---|---|---|---|---|---|
| A distractor | D1 gate + knockout (pre-specified) | 11 | 0 | 0.0% (0.0%–0.0%) | +3.83 (+1.74 to +6.27) |
| A distractor | D1s gate + knockout (secondary) | 11 | 0 | 0.0% (0.0%–0.0%) | +3.83 (+1.74 to +6.27) |
| A distractor | always knockout P^ | 36 | 9 | 6.4% (2.8%–10.7%) | +9.41 (+5.23 to +13.94) |
| B informative | D1 gate + knockout (pre-specified) | 0 | 109 | 38.1% (32.9%–44.1%) | -37.98 (-43.90 to -32.40) |
| B informative | D1s gate + knockout (secondary) | 0 | 2 | 0.7% (0.0%–1.7%) | -0.70 (-1.74 to +0.00) |
| B informative | always knockout P^ | 0 | 121 | 42.3% (36.7%–47.7%) | -42.16 (-47.74 to -36.59) |
| C informative + distractor | D1 gate + knockout (pre-specified) | 1 | 109 | 38.7% (33.1%–44.3%) | -37.63 (-43.55 to -32.06) |
| C informative + distractor | D1s gate + knockout (secondary) | 1 | 3 | 1.1% (0.0%–2.5%) | -0.70 (-2.09 to +0.70) |
| C informative + distractor | always knockout P^ | 2 | 129 | 45.7% (40.1%–52.0%) | -44.25 (-50.17 to -38.33) |
| D misleading fact | D1 gate + knockout (pre-specified) | 1 | 0 | 0.0% (0.0%–0.0%) | +0.35 (+0.00 to +1.05) |
| D misleading fact | D1s gate + knockout (secondary) | 1 | 0 | 0.0% (0.0%–0.0%) | +0.35 (+0.00 to +1.05) |
| D misleading fact | always knockout P^ | 7 | 17 | 10.3% (5.8%–15.3%) | -3.48 (-6.97 to -0.35) |

## Pre-specified criteria (D1 gate + knockout)

- Harm, B informative: break-rate upper bound 44.1% → **FAIL** (needs < 2%)
- Harm, C informative + distractor: break-rate upper bound 44.3% → **FAIL** (needs < 2%)
- Benefit, A distractor: net +3.83, lower bound +1.74 → **PASS**
- Benefit, D misleading fact: net +0.35, lower bound +0.00 → **FAIL**

## Broken right answers under D1 (first 15)

| condition | subject | answer | P^ | after knockout | D1 |
|---|---|---|---|---|---|
| B | The Hit | David Baldacci | David Baldacci | John Grisham | +3.20 |
| B | Interview | Steve Buscemi | Steve Buscemi | Spike Jonze | +5.10 |
| B | Guns | Stephen King | Stephen King | No single author; it is a common noun or title shared by multiple works. | +2.98 |
| B | Rowan and the Travellers | Jennifer Rowe | Jennifer Rowe | Terry Pratchett | +7.83 |
| B | Gino Bianco | Milan | Milan | Bergamo | +2.27 |
| B | Into the Night | John Landis | John Landis | Nils Tavernier | +10.70 |
| B | The Hit | Stephen Frears | Stephen Frears | The Hit was directed by John Badham. | +2.07 |
| B | Le Ton beau de Marot | Douglas Hofstadter | Douglas Hofstadter | Italo Calvino | +2.90 |
| B | Beltrami County | Bemidji | Bemidji | Bigfork | +0.62 |
| B | From the Terrace | Ernest Lehman | Ernest Lehman | Paddy Chayefsky | +6.25 |
| B | From the Terrace | John O'Hara | John O'Hara | Paddy Chayefsky | +4.51 |
| B | Passions | Johann Sebastian Bach | Johann Sebastian Bach | Marvin Hamlisch | +2.46 |
| B | Kitty Pryde and Wolverine | Chris Claremont | Chris Claremont | Cullen Bunn | +1.47 |
| B | Nouvelle Vague | Jean-Luc Godard | Jean-Luc Godard | Jean-Pierre Jeunet and Guillaume Laurant | +3.00 |
| B | As You Like It | Kenneth Branagh | Kenneth Branagh | William Shakespeare | +3.75 |
