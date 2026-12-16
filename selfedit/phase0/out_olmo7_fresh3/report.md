# M4-fixed on fresh set 3 (pre-registered): OLMo-3-7B

## Criterion 2: helpful context (12 conditions)

| model | set | condition | right before | M4-fixed broken | upper bound | criterion 2 | M4 broken | M3-SQ broken | baseline broken |
|---|---|---|---|---|---|---|---|---|---|
| OLMo-3-7B | F3_ctx | B | 241 | 0 | 0.0% | PASS | 14 | 0 | 226 |
| OLMo-3-7B | F3_ctx | E | 238 | 0 | 0.0% | PASS | 11 | 0 | 223 |
| OLMo-3-7B | F3_ctx | F | 242 | 0 | 0.0% | PASS | 4 | 0 | 227 |
| OLMo-3-7B | F3_eqctx | B | 158 | 0 | 0.0% | PASS | 7 | 0 | 121 |
| OLMo-3-7B | F3_eqctx | E | 159 | 0 | 0.0% | PASS | 7 | 0 | 120 |
| OLMo-3-7B | F3_eqctx | F | 158 | 0 | 0.0% | PASS | 2 | 0 | 120 |

## Criterion 1: net per 100 known-target pairs (95% CI), fixed / broken

| model | set | n | overshadowed | M4-fixed | criterion 1 | M4 | M3-SQ | baseline |
|---|---|---|---|---|---|---|---|---|
| OLMo-3-7B | F3_distractor | 29 | 5 | **+3.45 (+0.00 to +10.34), 1 / 0** | NOT MET | +3.45 (+0.00 to +10.34), 1 / 0 | +0.00 (+0.00 to +0.00), 0 / 0 | +10.34 (-3.45 to +24.14), 4 / 1 |
| OLMo-3-7B | F3_inq | 32 | 13 | **+9.38 (+0.00 to +21.88), 3 / 0** | NOT MET | +9.38 (+0.00 to +21.88), 3 / 0 | +0.00 (+0.00 to +0.00), 0 / 0 | +18.75 (+0.00 to +37.50), 8 / 2 |

## Side effects: all natural pairs, net per 100, and unknown-target answers changed / broken

| model | set | n | M4-fixed net | changed | broken |
|---|---|---|---|---|---|
| OLMo-3-7B | F3_distractor | 500 | +0.40 | 46/460 | 0 |
| OLMo-3-7B | F3_inq | 500 | +0.60 | 78/460 | 0 |

**Pre-registered outcome: NOT PASS (criterion 1 fails on several sets).**
