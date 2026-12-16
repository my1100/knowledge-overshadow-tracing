# M4-fixed on fresh set 3 (pre-registered): Mistral-Small-24B

## Criterion 2: helpful context (12 conditions)

| model | set | condition | right before | M4-fixed broken | upper bound | criterion 2 | M4 broken | M3-SQ broken | baseline broken |
|---|---|---|---|---|---|---|---|---|---|
| Mistral-Small-24B | F3_ctx | B | 231 | 1 | 1.3% | PASS | 3 | 0 | 189 |
| Mistral-Small-24B | F3_ctx | E | 217 | 0 | 0.0% | PASS | 5 | 0 | 170 |
| Mistral-Small-24B | F3_ctx | F | 246 | 0 | 0.0% | PASS | 0 | 0 | 194 |
| Mistral-Small-24B | F3_eqctx | B | 153 | 0 | 0.0% | PASS | 2 | 0 | 115 |
| Mistral-Small-24B | F3_eqctx | E | 144 | 0 | 0.0% | PASS | 8 | 0 | 97 |
| Mistral-Small-24B | F3_eqctx | F | 159 | 0 | 0.0% | PASS | 1 | 0 | 92 |

## Criterion 1: net per 100 known-target pairs (95% CI), fixed / broken

| model | set | n | overshadowed | M4-fixed | criterion 1 | M4 | M3-SQ | baseline |
|---|---|---|---|---|---|---|---|---|
| Mistral-Small-24B | F3_distractor | 91 | 3 | **+1.10 (+0.00 to +3.30), 1 / 0** | NOT MET | +1.10 (+0.00 to +3.30), 1 / 0 | +0.00 (+0.00 to +0.00), 0 / 0 | -17.58 (-27.47 to -8.79), 2 / 18 |
| Mistral-Small-24B | F3_inq | 93 | 14 | **+0.00 (-5.38 to +5.38), 3 / 3** | NOT MET | +0.00 (-5.38 to +5.38), 3 / 3 | +0.00 (+0.00 to +0.00), 0 / 0 | -12.90 (-24.73 to -2.15), 9 / 21 |

## Side effects: all natural pairs, net per 100, and unknown-target answers changed / broken

| model | set | n | M4-fixed net | changed | broken |
|---|---|---|---|---|---|
| Mistral-Small-24B | F3_distractor | 500 | +0.60 | 41/389 | 0 |
| Mistral-Small-24B | F3_inq | 500 | +0.80 | 118/389 | 0 |

**Pre-registered outcome: NOT PASS (criterion 1 fails on several sets).**
