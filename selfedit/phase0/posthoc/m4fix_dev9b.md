# M4 fixes: out_9b_dev/results.jsonl

1114 prompts.

## Known-target pairs: net per 100 (95% CI), fixed / broken

| rule | dev |
|---|---|
| M4 | +8.20 (+5.44 to +11.31), 42 / 1 |
| M4 + A | +8.20 (+5.38 to +11.39), 42 / 1 |
| M4 + B | +8.20 (+5.31 to +11.35), 42 / 1 |
| M4 + A + B | +8.20 (+5.30 to +11.39), 42 / 1 |

## Fixed / broken per category

| rule | dev overshadowed (100) | dev right (400) | dev coincidence (40) | dev context B (287) | dev context E (287) |
|---|---|---|---|---|---|
| M4 | 37 / 0 | 5 / 1 | 0 / 0 | 0 / 9 | 0 / 4 |
| M4 + A | 37 / 0 | 5 / 1 | 0 / 0 | 0 / 0 | 0 / 0 |
| M4 + B | 37 / 0 | 5 / 1 | 0 / 0 | 0 / 9 | 0 / 4 |
| M4 + A + B | 37 / 0 | 5 / 1 | 0 / 0 | 0 / 0 | 0 / 0 |

## Context answers still broken by M4 + A + B (0)

