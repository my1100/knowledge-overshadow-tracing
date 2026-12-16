# M4 fixes: out_m3sq/results.jsonl

4914 prompts.

## Known-target pairs: net per 100 (95% CI), fixed / broken

| rule | dev | dev2 | inq_clause | inq_name |
|---|---|---|---|---|
| M4 | +15.40 (+11.49 to +19.52), 77 / 0 | +4.00 (+1.90 to +6.76), 52 / 0 | +19.81 (+14.01 to +25.12), 41 / 0 | +0.00 (+0.00 to +0.00), 0 / 0 |
| M4 + A | +15.40 (+11.32 to +20.04), 77 / 0 | +4.00 (+1.83 to +6.60), 52 / 0 | +19.81 (+14.49 to +25.60), 41 / 0 | +0.00 (+0.00 to +0.00), 0 / 0 |
| M4 + B | +15.40 (+11.41 to +19.92), 77 / 0 | +4.00 (+1.79 to +6.73), 52 / 0 | +19.81 (+14.49 to +25.60), 41 / 0 | +0.00 (+0.00 to +0.00), 0 / 0 |
| M4 + A + B | +15.40 (+11.39 to +20.08), 77 / 0 | +4.00 (+1.92 to +6.80), 52 / 0 | +19.81 (+14.49 to +25.60), 41 / 0 | +0.00 (+0.00 to +0.00), 0 / 0 |

## Fixed / broken per category

| rule | dev overshadowed (100) | dev right (400) | dev coincidence (40) | dev context B (287) | dev context E (287) | dev2 overshadowed (67) | dev2 right (1234) | dev2 unknown target (517) | inq_clause overshadowed (51) | inq_clause right (156) | inq_clause unknown target (1226) | inq_name overshadowed (10) | inq_name right (38) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M4 | 77 / 0 | 0 / 0 | 0 / 1 | 0 / 0 | 0 / 2 | 52 / 0 | 0 / 0 | 0 / 1 | 41 / 0 | 0 / 0 | 0 / 1 | 0 / 0 | 0 / 0 |
| M4 + A | 77 / 0 | 0 / 0 | 0 / 1 | 0 / 0 | 0 / 1 | 52 / 0 | 0 / 0 | 0 / 1 | 41 / 0 | 0 / 0 | 0 / 1 | 0 / 0 | 0 / 0 |
| M4 + B | 77 / 0 | 0 / 0 | 0 / 1 | 0 / 0 | 0 / 0 | 52 / 0 | 0 / 0 | 0 / 1 | 41 / 0 | 0 / 0 | 0 / 1 | 0 / 0 | 0 / 0 |
| M4 + A + B | 77 / 0 | 0 / 0 | 0 / 1 | 0 / 0 | 0 / 0 | 52 / 0 | 0 / 0 | 0 / 1 | 41 / 0 | 0 / 0 | 0 / 1 | 0 / 0 | 0 / 0 |

## Context answers still broken by M4 + A + B (0)

