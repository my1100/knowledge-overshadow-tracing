# Confirmatory test: D1 provenance gate + full knockout (Qwen/Qwen3.5-27B)

3000 fresh natural pairs from the high popularity-ratio stratum on 408 targets, none of which appeared in an earlier run's examples. Every pair is evaluated. Categories: {'unknown target': 1547, 'other wrong': 152, 'right': 1234, 'overshadowed': 67}. The method, data and success criterion were fixed before the run (see p4_confirm.py).

## Detection (label-free gate)

| | flagged by D1 | flagged by D5 |
|---|---|---|
| overshadowed (n = 67) | 64 | 64 |
| right (n = 1234) | 4 | 16 |
| other wrong (n = 152) | 11 | 13 |
| unknown target (n = 1547) | 268 | 290 |

## Primary: go/no-go population (known targets; partner-answer errors + right drafts)

n = 1301. π = 5.1% (partner-answer errors among these 1301 pairs). Net per 100 = 100 × (fixed − broken) / n; 95% CIs resample targets.

| method | fixed | broken | net per 100 (95% CI) |
|---|---|---|---|
| no edit | 0 | 0 | +0.00 (+0.00 to +0.00) |
| D1 gate + full knockout (pre-specified) | 54 | 0 | +4.15 (+2.03 to +6.78) |
| always full knockout | 56 | 37 | +1.46 (-1.56 to +4.39) |
| D5 gate + full knockout | 54 | 5 | +3.77 (+1.38 to +6.43) |
| ref: D1 gate + answer the question alone | 64 | 0 | +4.92 (+2.49 to +7.84) |

**Pre-specified criterion (CI lower bound > 0): MET** (lower bound +2.08). Upper limit for any method here: +5.15.

## Secondary: all known-target pairs

n = 1453. Also counts other wrong answers that become right. Net per 100 = 100 × (fixed − broken) / n; 95% CIs resample targets.

| method | fixed | broken | net per 100 (95% CI) |
|---|---|---|---|
| no edit | 0 | 0 | +0.00 (+0.00 to +0.00) |
| D1 gate + full knockout (pre-specified) | 59 | 0 | +4.06 (+1.92 to +6.62) |
| always full knockout | 150 | 37 | +7.78 (+4.23 to +11.74) |
| D5 gate + full knockout | 61 | 5 | +3.85 (+1.53 to +6.49) |
| ref: D1 gate + answer the question alone | 75 | 0 | +5.16 (+2.87 to +7.92) |

## Secondary: all pairs, unknown targets included

n = 3000. What a deployment would see. Net per 100 = 100 × (fixed − broken) / n; 95% CIs resample targets.

| method | fixed | broken | net per 100 (95% CI) |
|---|---|---|---|
| no edit | 0 | 0 | +0.00 (+0.00 to +0.00) |
| D1 gate + full knockout (pre-specified) | 87 | 7 | +2.67 (+1.38 to +4.15) |
| always full knockout | 255 | 158 | +3.23 (+0.19 to +6.15) |
| D5 gate + full knockout | 92 | 13 | +2.63 (+1.32 to +4.15) |
| ref: D1 gate + answer the question alone | 75 | 7 | +2.27 (+1.06 to +3.67) |

## Where the pipeline loses fixes

Overshadowed: 67; flagged by D1: 64; knockout right on flagged: 54; knockout right on unflagged: 2 of 3.

Broken right answers (flagged, knockout wrong):

| subject | other entity | answer | after knockout | D1 |
|---|---|---|---|---|
| The Penguins | Billy Joel | Doo-wop | Children's Television | +2.80 |
| The Penguins | Billy Joel | Doo-wop | Children's literature | +2.80 |
| Hello | Gorillaz | Alternative rock, indie pop, and electronic rock | Greeting | +3.83 |
| Little Things | Beck | Pop rock | Crime drama | +7.48 |
| Little Things | Johann Sebastian Bach | Pop | Crime drama | +0.01 |
| Japan at the 1952 Winter Olympics | Japan | Japan | Norway | +1.31 |
| The Penguins | Billy Joel | Doo-wop | Children's animated comedy | +2.80 |

Mean seconds per pair: 3.8.
