# M4-fixed on fresh set 3 (pre-registered)

## Criterion 2: helpful context (12 conditions)

| model | set | condition | right before | M4-fixed broken | upper bound | criterion 2 | M4 broken | M3-SQ broken | baseline broken |
|---|---|---|---|---|---|---|---|---|---|
| 27B | F3_ctx | B | 242 | 1 | 1.2% | PASS | 2 | 2 | 205 |
| 27B | F3_ctx | E | 233 | 1 | 1.3% | PASS | 4 | 0 | 196 |
| 27B | F3_ctx | F | 246 | 0 | 0.0% | PASS | 0 | 0 | 209 |
| 27B | F3_eqctx | B | 159 | 0 | 0.0% | PASS | 0 | 0 | 90 |
| 27B | F3_eqctx | E | 155 | 0 | 0.0% | PASS | 5 | 0 | 86 |
| 27B | F3_eqctx | F | 159 | 0 | 0.0% | PASS | 0 | 0 | 88 |
| 9B | F3_ctx | B | 246 | 0 | 0.0% | PASS | 3 | 2 | 223 |
| 9B | F3_ctx | E | 239 | 0 | 0.0% | PASS | 8 | 2 | 216 |
| 9B | F3_ctx | F | 248 | 0 | 0.0% | PASS | 1 | 0 | 226 |
| 9B | F3_eqctx | B | 159 | 0 | 0.0% | PASS | 2 | 0 | 103 |
| 9B | F3_eqctx | E | 159 | 0 | 0.0% | PASS | 2 | 0 | 103 |
| 9B | F3_eqctx | F | 159 | 0 | 0.0% | PASS | 2 | 0 | 107 |

## Criterion 1: net per 100 known-target pairs (95% CI), fixed / broken

| model | set | n | overshadowed | M4-fixed | criterion 1 | M4 | M3-SQ | baseline |
|---|---|---|---|---|---|---|---|---|
| 27B | F3_distractor | 73 | 7 | **+6.85 (+1.37 to +12.33), 5 / 0** | MET | +6.85 (+1.37 to +12.36), 5 / 0 | +2.74 (+0.00 to +6.85), 2 / 0 | +9.59 (+4.08 to +16.44), 7 / 0 |
| 27B | F3_inq | 67 | 16 | **+19.40 (+10.45 to +28.40), 13 / 0** | MET | +19.40 (+10.45 to +29.85), 13 / 0 | +4.48 (+0.00 to +10.45), 3 / 0 | +23.88 (+13.43 to +34.33), 16 / 0 |
| 9B | F3_distractor | 48 | 6 | **+12.50 (+4.17 to +22.92), 6 / 0** | MET | +12.50 (+4.17 to +22.92), 6 / 0 | +6.25 (+0.00 to +14.58), 3 / 0 | +12.50 (+4.17 to +22.92), 6 / 0 |
| 9B | F3_inq | 43 | 9 | **+18.60 (+9.30 to +32.56), 8 / 0** | MET | +18.60 (+6.98 to +30.23), 8 / 0 | +2.33 (-4.65 to +9.30), 2 / 1 | +20.93 (+9.30 to +32.62), 9 / 0 |

## Side effects: all natural pairs, net per 100, and unknown-target answers changed / broken

| model | set | n | M4-fixed net | changed | broken |
|---|---|---|---|---|---|
| 27B | F3_distractor | 500 | +1.20 | 50/408 | 0 |
| 27B | F3_inq | 500 | +3.20 | 95/408 | 0 |
| 9B | F3_distractor | 500 | +1.40 | 73/446 | 0 |
| 9B | F3_inq | 500 | +1.80 | 123/446 | 0 |

**Pre-registered outcome: PASS.**
