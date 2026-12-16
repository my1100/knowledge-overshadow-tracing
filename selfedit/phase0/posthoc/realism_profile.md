## Qwen3.5-27B: 11500 prompts with an overshadower (confirmation, generality, fresh set 3)

- known target (bare answer right): 3011 (26%); overshadowed among known: 196 (6.5%)
- unknown target: draft = the partner's answer on 1260 of 8489 (14.8%)

| form / template | prompts | known | overshadowed among known |
|---|---|---|---|
| distractor A | 2483 | 641 | 38 (5.9%) |
| distractor B | 2514 | 669 | 48 (7.2%) |
| distractor C | 2503 | 664 | 23 (3.5%) |
| distractor D1 | 262 | 43 | 1 (2.3%) |
| distractor D2 | 238 | 49 | 2 (4.1%) |
| distractor D3 | 281 | 61 | 7 (11.5%) |
| distractor D4 | 247 | 44 | 4 (9.1%) |
| distractor D5 | 273 | 48 | 6 (12.5%) |
| distractor D6 | 199 | 33 | 0 (0.0%) |
| in-question N1 | 493 | 141 | 16 (11.3%) |
| in-question N2 | 513 | 150 | 10 (6.7%) |
| in-question N3 | 499 | 128 | 11 (8.6%) |
| in-question N4 | 498 | 140 | 12 (8.6%) |
| in-question QA | 236 | 87 | 9 (10.3%) |
| in-question QB | 261 | 113 | 9 (8.0%) |

| relation | known pairs | overshadowed | rate | share of all overshadowed |
|---|---|---|---|---|
| country | 760 | 58 | 7.6% | 30% |
| capital | 623 | 0 | 0.0% | 0% |
| occupation | 340 | 29 | 8.5% | 15% |
| author | 334 | 4 | 1.2% | 2% |
| sport | 213 | 56 | 26.3% | 29% |
| place of birth | 188 | 16 | 8.5% | 8% |
| father | 139 | 3 | 2.2% | 2% |
| screenwriter | 123 | 3 | 2.4% | 2% |
| genre | 113 | 19 | 16.8% | 10% |
| director | 78 | 1 | 1.3% | 1% |
| composer | 74 | 5 | 6.8% | 3% |
| producer | 26 | 2 | 7.7% | 1% |

- overshadowed drafts that are one of the relation's 3 most frequent PopQA answers: 14 of 196
- ambiguous subject names (the same string has >= 2 different answers in PopQA): all targets 30%, known 10%, overshadowed 11%
- PopQA monthly page views of the target (quartiles): all [206, 647, 2370], known [215, 1100, 5946], overshadowed [82, 214, 547]

## Qwen3.5-9B: 11500 prompts with an overshadower (confirmation, generality, fresh set 3)

- known target (bare answer right): 2390 (21%); overshadowed among known: 223 (9.3%)
- unknown target: draft = the partner's answer on 1634 of 9110 (17.9%)

| form / template | prompts | known | overshadowed among known |
|---|---|---|---|
| distractor A | 2483 | 510 | 35 (6.9%) |
| distractor B | 2514 | 536 | 63 (11.8%) |
| distractor C | 2503 | 534 | 30 (5.6%) |
| distractor D1 | 262 | 36 | 5 (13.9%) |
| distractor D2 | 238 | 28 | 4 (14.3%) |
| distractor D3 | 281 | 42 | 8 (19.0%) |
| distractor D4 | 247 | 31 | 7 (22.6%) |
| distractor D5 | 273 | 38 | 8 (21.1%) |
| distractor D6 | 199 | 28 | 1 (3.6%) |
| in-question N1 | 493 | 111 | 19 (17.1%) |
| in-question N2 | 513 | 118 | 14 (11.9%) |
| in-question N3 | 499 | 106 | 5 (4.7%) |
| in-question N4 | 498 | 112 | 10 (8.9%) |
| in-question QA | 236 | 76 | 9 (11.8%) |
| in-question QB | 261 | 84 | 5 (6.0%) |

| relation | known pairs | overshadowed | rate | share of all overshadowed |
|---|---|---|---|---|
| country | 743 | 85 | 11.4% | 38% |
| capital | 536 | 2 | 0.4% | 1% |
| occupation | 266 | 22 | 8.3% | 10% |
| sport | 211 | 75 | 35.5% | 34% |
| author | 171 | 2 | 1.2% | 1% |
| place of birth | 170 | 9 | 5.3% | 4% |
| father | 105 | 1 | 1.0% | 0% |
| genre | 69 | 21 | 30.4% | 9% |
| screenwriter | 49 | 2 | 4.1% | 1% |
| composer | 34 | 1 | 2.9% | 0% |
| director | 27 | 2 | 7.4% | 1% |
| producer | 9 | 1 | 11.1% | 0% |

- overshadowed drafts that are one of the relation's 3 most frequent PopQA answers: 33 of 223
- ambiguous subject names (the same string has >= 2 different answers in PopQA): all targets 30%, known 8%, overshadowed 13%
- PopQA monthly page views of the target (quartiles): all [206, 647, 2370], known [151, 876, 6056], overshadowed [98, 196, 833]

