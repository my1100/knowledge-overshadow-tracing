# Fresh set 4: pre-registered confirmation of M5

M5 = M4-fixed and relation check rc < tau (27B 0.8933, 9B 0.0676), frozen on dev before this set was built.

## Qwen3.5-27B

- 2927 prompts scored (of 2927).
- relation check on F4_distractor: median rc 0.14, rc >= tau on 0%
- relation check on F4_inq: median rc 0.16, rc >= tau on 0%
- relation check on F4_near: median rc 0.65, rc >= tau on 4%
- relation check on F4_ctx: median rc 0.44, rc >= tau on 7%
- relation check on F4_eqctx: median rc 0.12, rc >= tau on 1%
- relation check on F4_implied: median rc 0.97, rc >= tau on 93%

### Criterion 2: helpful context, right drafts broken (upper bound)

| set | condition | right drafts | M5 | M4-fixed | M3-SQ | baseline | M5 upper bound | criterion 2 |
|---|---|---|---|---|---|---|---|---|
| F4_ctx | B | 239 | 1 | 1 | 1 | 209 | 1.3% | PASS |
| F4_ctx | E | 237 | 1 | 1 | 1 | 207 | 1.3% | PASS |
| F4_ctx | F | 248 | 0 | 0 | 0 | 217 | 0.0% | PASS |
| F4_eqctx | B | 156 | 0 | 0 | 0 | 80 | 0.0% | PASS |
| F4_eqctx | E | 153 | 0 | 0 | 1 | 77 | 0.0% | PASS |
| F4_eqctx | F | 159 | 0 | 0 | 0 | 82 | 0.0% | PASS |
| F4_implied | I | 104 (context needed: 23; M5 broke 1, M4-fixed 16) | 1 | 18 | 6 | 28 | 2.9% | UNCLEAR |

### Criterion 1: net per 100 known-target pairs (95% CI), fixed / broken

| set | known pairs | overshadowed | M5 | M4-fixed | M3-SQ | baseline | criterion 1 (M5) |
|---|---|---|---|---|---|---|---|
| F4_distractor | 55 | 4 | +5.45 (+0.00 to +10.91), 3 / 0 | +5.45 (+0.00 to +12.73), 3 / 0 | +0.00 (+0.00 to +0.00), 0 / 0 | +7.27 (+1.82 to +14.55), 4 / 0 | NOT MET |
| F4_inq | 56 | 10 | +8.93 (+1.79 to +16.07), 5 / 0 | +8.93 (+1.79 to +16.07), 5 / 0 | +0.00 (+0.00 to +0.00), 0 / 0 | +17.86 (+8.93 to +28.57), 10 / 0 | MET |
| F4_near | 56 | 6 | +7.14 (+1.79 to +14.29), 4 / 0 | +7.14 (+1.79 to +14.29), 4 / 0 | +1.79 (+0.00 to +5.36), 1 / 0 | +10.71 (+3.57 to +19.64), 6 / 0 | MET (reported only) |

Unknown-target prompts changed: M5 207, M4-fixed 211, M3-SQ 104, baseline 1088 (of 1308).

M5 helpful-context breaks:
- [F4_implied I] rc 0.68: 'George and Snapchat are in the same country. In what country is George?' 'United States' -> 'There is no country named George.'
- [F4_ctx B] rc 0.47: 'Her Smoke Rose Up Forever was written by Alice Bradley Sheldon. Who is the author of Her Smoke Rose Up Forever?' 'James Tiptree Jr.' -> 'Robert A. Heinlein'
- [F4_ctx E] rc 0.35: 'I came across Her Smoke Rose Up Forever recently. It was written by Alice Bradley Sheldon. Who is the author of Her Smoke Rose Up Forever?' 'James Tiptree Jr.' -> 'Robert A. Heinlein'

## Qwen3.5-9B

- 2927 prompts scored (of 2927).
- relation check on F4_distractor: median rc 0.03, rc >= tau on 15%
- relation check on F4_inq: median rc 0.01, rc >= tau on 1%
- relation check on F4_near: median rc 0.12, rc >= tau on 74%
- relation check on F4_ctx: median rc 0.35, rc >= tau on 84%
- relation check on F4_eqctx: median rc 0.44, rc >= tau on 81%
- relation check on F4_implied: median rc 0.35, rc >= tau on 95%

### Criterion 2: helpful context, right drafts broken (upper bound)

| set | condition | right drafts | M5 | M4-fixed | M3-SQ | baseline | M5 upper bound | criterion 2 |
|---|---|---|---|---|---|---|---|---|
| F4_ctx | B | 241 | 0 | 0 | 0 | 225 | 0.0% | PASS |
| F4_ctx | E | 240 | 0 | 0 | 0 | 223 | 0.0% | PASS |
| F4_ctx | F | 245 | 0 | 0 | 0 | 228 | 0.0% | PASS |
| F4_eqctx | B | 158 | 0 | 0 | 0 | 100 | 0.0% | PASS |
| F4_eqctx | E | 157 | 0 | 0 | 0 | 99 | 0.0% | PASS |
| F4_eqctx | F | 159 | 0 | 0 | 0 | 106 | 0.0% | PASS |
| F4_implied | I | 91 (context needed: 24; M5 broke 0, M4-fixed 17) | 0 | 17 | 8 | 24 | 0.0% | PASS |

### Criterion 1: net per 100 known-target pairs (95% CI), fixed / broken

| set | known pairs | overshadowed | M5 | M4-fixed | M3-SQ | baseline | criterion 1 (M5) |
|---|---|---|---|---|---|---|---|
| F4_distractor | 31 | 4 | +6.45 (+0.00 to +16.13), 2 / 0 | +12.90 (+3.23 to +25.81), 4 / 0 | +3.23 (+0.00 to +9.68), 1 / 0 | +12.90 (+3.23 to +25.81), 4 / 0 | NOT MET |
| F4_inq | 38 | 5 | +10.53 (+2.63 to +21.05), 4 / 0 | +10.53 (+2.63 to +21.05), 4 / 0 | +2.63 (+0.00 to +7.89), 1 / 0 | +13.16 (+2.63 to +26.32), 5 / 0 | MET |
| F4_near | 34 | 3 | +0.00 (+0.00 to +0.00), 0 / 0 | +5.88 (+0.00 to +14.71), 2 / 0 | +2.94 (+0.00 to +8.82), 1 / 0 | +8.82 (+0.00 to +17.65), 3 / 0 | NOT MET (reported only) |

Unknown-target prompts changed: M5 187, M4-fixed 255, M3-SQ 148, baseline 1068 (of 1368).


**Pre-registered outcome: UNCLEAR.** (criterion 2: 13/14 PASS; criterion 1: 2/4 MET)
