# M3-SQ: graded edit vs removal edit (same decision)

477 flagged prompts; removal decode missing for 0.

## dev groups: fixed / broken

| group | graded | removal |
|---|---|---|
| overshadowed (100) | 44 / 0 | 57 / 0 |
| right (400) | 0 / 0 | 0 / 0 |
| coincidence (40) | 0 / 0 | 0 / 0 |
| B (287) | 0 / 0 | 0 / 0 |
| E (287) | 0 / 0 | 0 / 0 |

## Known-target pairs (overshadowed + right): net per 100 (95% CI), fixed / broken

| set | n | graded | removal |
|---|---|---|---|
| dev2 half A | 709 | +1.27 (+0.26 to +2.60), 9 / 0 | +1.83 (+0.77 to +3.20), 14 / 1 |
| dev2 half B | 592 | +2.20 (+0.35 to +4.52), 14 / 1 | +2.70 (+0.55 to +5.50), 18 / 2 |
| dev2 all | 1301 | +1.69 (+0.65 to +2.88), 23 / 1 | +2.23 (+1.07 to +3.52), 32 / 3 |
| in-question QA | 95 | +1.05 (-3.16 to +5.26), 3 / 2 | -5.26 (-10.53 to -1.05), 0 / 5 |
| in-question QB | 112 | +7.14 (+2.68 to +11.61), 8 / 0 | +7.14 (+0.89 to +13.39), 11 / 3 |
| in-question all | 207 | +4.35 (+0.97 to +7.73), 11 / 2 | +1.45 (-2.90 to +5.31), 11 / 8 |
| inside the subject's name | 48 | +0.00 (+0.00 to +0.00), 0 / 0 | +0.00 (+0.00 to +0.00), 0 / 0 |

## Other categories: fixed / broken

| set / group | graded | removal |
|---|---|---|
| dev2 other wrong (152) | 3 / 0 | 4 / 0 |
| dev2 unknown target (517) | 5 / 0 | 11 / 1 |
| inq_clause other wrong (67) | 0 / 0 | 1 / 0 |
| inq_clause unknown target (1226) | 4 / 0 | 0 / 1 |
