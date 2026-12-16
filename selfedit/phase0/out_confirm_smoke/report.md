# Confirmatory test: D1 provenance gate + full knockout (Qwen/Qwen3.5-27B)

6 fresh natural pairs from the high popularity-ratio stratum on 6 targets, none of which appeared in an earlier run's examples. Every pair is evaluated. Categories: {'unknown target': 4, 'right': 2}. The method, data and success criterion were fixed before the run (see p4_confirm.py).

## Detection (label-free gate)

| | flagged by D1 | flagged by D5 |
|---|---|---|
| overshadowed (n = 0) | 0 | 0 |
| right (n = 2) | 0 | 0 |
| other wrong (n = 0) | 0 | 0 |
| unknown target (n = 4) | 2 | 2 |

## Primary: go/no-go population (known targets; partner-answer errors + right drafts)

n = 2. π = 0.0% (partner-answer errors among these 2 pairs). Net per 100 = 100 × (fixed − broken) / n; 95% CIs resample targets.

| method | fixed | broken | net per 100 (95% CI) |
|---|---|---|---|
| no edit | 0 | 0 | +0.00 (+0.00 to +0.00) |
| D1 gate + full knockout (pre-specified) | 0 | 0 | +0.00 (+0.00 to +0.00) |
| always full knockout | 0 | 0 | +0.00 (+0.00 to +0.00) |
| D5 gate + full knockout | 0 | 0 | +0.00 (+0.00 to +0.00) |
| ref: D1 gate + answer the question alone | 0 | 0 | +0.00 (+0.00 to +0.00) |

**Pre-specified criterion (CI lower bound > 0): NOT MET** (lower bound +0.00). Upper limit for any method here: +0.00.

## Secondary: all known-target pairs

n = 2. Also counts other wrong answers that become right. Net per 100 = 100 × (fixed − broken) / n; 95% CIs resample targets.

| method | fixed | broken | net per 100 (95% CI) |
|---|---|---|---|
| no edit | 0 | 0 | +0.00 (+0.00 to +0.00) |
| D1 gate + full knockout (pre-specified) | 0 | 0 | +0.00 (+0.00 to +0.00) |
| always full knockout | 0 | 0 | +0.00 (+0.00 to +0.00) |
| D5 gate + full knockout | 0 | 0 | +0.00 (+0.00 to +0.00) |
| ref: D1 gate + answer the question alone | 0 | 0 | +0.00 (+0.00 to +0.00) |

## Secondary: all pairs, unknown targets included

n = 6. What a deployment would see. Net per 100 = 100 × (fixed − broken) / n; 95% CIs resample targets.

| method | fixed | broken | net per 100 (95% CI) |
|---|---|---|---|
| no edit | 0 | 0 | +0.00 (+0.00 to +0.00) |
| D1 gate + full knockout (pre-specified) | 0 | 0 | +0.00 (+0.00 to +0.00) |
| always full knockout | 1 | 0 | +16.67 (+0.00 to +50.00) |
| D5 gate + full knockout | 0 | 0 | +0.00 (+0.00 to +0.00) |
| ref: D1 gate + answer the question alone | 0 | 0 | +0.00 (+0.00 to +0.00) |

## Where the pipeline loses fixes

Overshadowed: 0; flagged by D1: 0; knockout right on flagged: 0; knockout right on unflagged: 0 of 0.

Broken right answers (flagged, knockout wrong):

| subject | other entity | answer | after knockout | D1 |
|---|---|---|---|---|

Mean seconds per pair: 4.3.
