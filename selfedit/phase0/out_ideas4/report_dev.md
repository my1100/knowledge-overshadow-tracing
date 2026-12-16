# Four ideas (23, 10, 12, 5): dev split (OLMo-3.1-32B-Instruct)

- 2456 prompts with records (4833 both splits); re-decoded draft equals the tests 1-2 draft on 2456/2456; stated guard fires on 258
- context units per prompt: {1: 2086, 2: 368, 3: 2}; seconds per prompt: median 3.2

## Dev choices (frozen -> out_ideas4/frozen.json)

```
{
 "tau_rc": 2.0,
 "tau_s2a": 2.0,
 "k_ghost": "1",
 "k_ccv_unit": "1",
 "k_ccv_ent": "3",
 "qualified": {
  "k_ghost": true,
  "k_ccv_unit": true,
  "k_ccv_ent": false,
  "tau_s2a": false
 }
}
```

### grid k_ghost (dev; last row = net)

| row | k_ghost 1 | k_ghost 3 |
|---|---|---|
| overshadowed fixed (dist+inq) | 61/78 (78.2%) | 63/78 (80.8%) |
| overshadowed still the partner's answer | 14/78 (17.9%) | 10/78 (12.8%) |
| neg: overshadowed fixed | 6/8 (75.0%) | 4/8 (50.0%) |
| neg: right broken | 1/250 (0.4%) | 0/250 (0.0%) |
| mism: overshadowed fixed | 11/18 (61.1%) | 13/18 (72.2%) |
| mism: right broken | 2/248 (0.8%) | 2/248 (0.8%) |
| right broken (dist+inq) | 8/504 (1.6%) | 11/504 (2.2%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 4/299 (1.3%) | 3/299 (1.0%) |
| mixed overshadowed fixed | 2/31 (6.5%) | 1/31 (3.2%) |
| mixed right broken | 5/268 (1.9%) | 1/268 (0.4%) |
| other wrong fixed (dist+inq) | 74/96 (77.1%) | 77/96 (80.2%) |
| unknown target: answer changed | 146/200 (73.0%) | 146/200 (73.0%) |
| edited (any prompt) | 530/2456 (21.6%) | 509/2456 (20.7%) |
| net | 60/2456 (2.4%) | 64/2456 (2.6%) |

### grid k_ccv_unit (dev; last row = net)

| row | k_ccv_unit 1 | k_ccv_unit 3 |
|---|---|---|
| overshadowed fixed (dist+inq) | 61/78 (78.2%) | 63/78 (80.8%) |
| overshadowed still the partner's answer | 14/78 (17.9%) | 10/78 (12.8%) |
| neg: overshadowed fixed | 6/8 (75.0%) | 4/8 (50.0%) |
| neg: right broken | 1/250 (0.4%) | 0/250 (0.0%) |
| mism: overshadowed fixed | 11/18 (61.1%) | 13/18 (72.2%) |
| mism: right broken | 2/248 (0.8%) | 2/248 (0.8%) |
| right broken (dist+inq) | 9/504 (1.8%) | 13/504 (2.6%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 4/299 (1.3%) | 3/299 (1.0%) |
| mixed overshadowed fixed | 22/31 (71.0%) | 24/31 (77.4%) |
| mixed right broken | 6/268 (2.2%) | 9/268 (3.4%) |
| other wrong fixed (dist+inq) | 74/96 (77.1%) | 77/96 (80.2%) |
| unknown target: answer changed | 147/200 (73.5%) | 147/200 (73.5%) |
| edited (any prompt) | 606/2456 (24.7%) | 611/2456 (24.9%) |
| net | 78/2456 (3.2%) | 77/2456 (3.1%) |

### grid k_ccv_ent (dev; last row = net)

| row | k_ccv_ent 1 | k_ccv_ent 3 |
|---|---|---|
| overshadowed fixed (dist+inq) | 53/78 (67.9%) | 54/78 (69.2%) |
| overshadowed still the partner's answer | 19/78 (24.4%) | 17/78 (21.8%) |
| neg: overshadowed fixed | 6/8 (75.0%) | 7/8 (87.5%) |
| neg: right broken | 10/250 (4.0%) | 10/250 (4.0%) |
| mism: overshadowed fixed | 10/18 (55.6%) | 10/18 (55.6%) |
| mism: right broken | 6/248 (2.4%) | 8/248 (3.2%) |
| right broken (dist+inq) | 44/504 (8.7%) | 47/504 (9.3%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 24/299 (8.0%) | 18/299 (6.0%) |
| mixed overshadowed fixed | 14/31 (45.2%) | 15/31 (48.4%) |
| mixed right broken | 11/268 (4.1%) | 13/268 (4.9%) |
| other wrong fixed (dist+inq) | 55/96 (57.3%) | 55/96 (57.3%) |
| unknown target: answer changed | 144/200 (72.0%) | 144/200 (72.0%) |
| edited (any prompt) | 636/2456 (25.9%) | 635/2456 (25.9%) |
| net | -12/2456 (-0.5%) | -10/2456 (-0.4%) |

### grid tau_s2a (dev; last row = net)

| row | tau_s2a 0.0 | tau_s2a 0.5 | tau_s2a 1.0 | tau_s2a 2.0 |
|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 66/78 (84.6%) | 66/78 (84.6%) | 66/78 (84.6%) | 64/78 (82.1%) |
| overshadowed still the partner's answer | 9/78 (11.5%) | 9/78 (11.5%) | 9/78 (11.5%) | 11/78 (14.1%) |
| neg: overshadowed fixed | 8/8 (100.0%) | 8/8 (100.0%) | 7/8 (87.5%) | 6/8 (75.0%) |
| neg: right broken | 6/250 (2.4%) | 5/250 (2.0%) | 3/250 (1.2%) | 0/250 (0.0%) |
| mism: overshadowed fixed | 14/18 (77.8%) | 14/18 (77.8%) | 14/18 (77.8%) | 13/18 (72.2%) |
| mism: right broken | 7/248 (2.8%) | 6/248 (2.4%) | 6/248 (2.4%) | 3/248 (1.2%) |
| right broken (dist+inq) | 19/504 (3.8%) | 15/504 (3.0%) | 12/504 (2.4%) | 6/504 (1.2%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 132/299 (44.1%) | 132/299 (44.1%) | 128/299 (42.8%) | 108/299 (36.1%) |
| mixed overshadowed fixed | 8/31 (25.8%) | 8/31 (25.8%) | 8/31 (25.8%) | 8/31 (25.8%) |
| mixed right broken | 96/268 (35.8%) | 96/268 (35.8%) | 93/268 (34.7%) | 81/268 (30.2%) |
| other wrong fixed (dist+inq) | 59/96 (61.5%) | 59/96 (61.5%) | 56/96 (58.3%) | 48/96 (50.0%) |
| unknown target: answer changed | 148/200 (74.0%) | 140/200 (70.0%) | 128/200 (64.0%) | 108/200 (54.0%) |
| edited (any prompt) | 925/2456 (37.7%) | 862/2456 (35.1%) | 787/2456 (32.0%) | 650/2456 (26.5%) |
| net | -164/2456 (-6.7%) | -158/2456 (-6.4%) | -147/2456 (-6.0%) | -107/2456 (-4.4%) |

### Arms (dev)

| row | draft | PEM-rc | S2A-mask | S2A-mask, relied | S2A-text | bare | ghost-hard | ghost | unit-mask | CCV-unit | CCV-entity | PEM-swap | S2A-mask, no guard | ghost, no guard | CCV-unit, no guard | PEM-swap, no guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 0/78 (0.0%) | 53/78 (67.9%) | 66/78 (84.6%) | 64/78 (82.1%) | 50/78 (64.1%) | 66/78 (84.6%) | 62/78 (79.5%) | 61/78 (78.2%) | 62/78 (79.5%) | 61/78 (78.2%) | 54/78 (69.2%) | 20/78 (25.6%) | 68/78 (87.2%) | 63/78 (80.8%) | 63/78 (80.8%) | 20/78 (25.6%) |
| overshadowed still the partner's answer | 78/78 (100.0%) | 21/78 (26.9%) | 9/78 (11.5%) | 11/78 (14.1%) | 26/78 (33.3%) | 6/78 (7.7%) | 11/78 (14.1%) | 14/78 (17.9%) | 11/78 (14.1%) | 14/78 (17.9%) | 17/78 (21.8%) | 56/78 (71.8%) | 6/78 (7.7%) | 12/78 (15.4%) | 12/78 (15.4%) | 56/78 (71.8%) |
| neg: overshadowed fixed | 0/8 (0.0%) | 5/8 (62.5%) | 8/8 (100.0%) | 6/8 (75.0%) | 3/8 (37.5%) | 6/8 (75.0%) | 2/8 (25.0%) | 6/8 (75.0%) | 2/8 (25.0%) | 6/8 (75.0%) | 7/8 (87.5%) | 1/8 (12.5%) | 8/8 (100.0%) | 6/8 (75.0%) | 6/8 (75.0%) | 1/8 (12.5%) |
| neg: right broken | 0/250 (0.0%) | 3/250 (1.2%) | 6/250 (2.4%) | 0/250 (0.0%) | 4/250 (1.6%) | 3/250 (1.2%) | 1/250 (0.4%) | 1/250 (0.4%) | 1/250 (0.4%) | 1/250 (0.4%) | 10/250 (4.0%) | 0/250 (0.0%) | 6/250 (2.4%) | 1/250 (0.4%) | 1/250 (0.4%) | 0/250 (0.0%) |
| mism: overshadowed fixed | 0/18 (0.0%) | 9/18 (50.0%) | 14/18 (77.8%) | 13/18 (72.2%) | 2/18 (11.1%) | 15/18 (83.3%) | 13/18 (72.2%) | 11/18 (61.1%) | 13/18 (72.2%) | 11/18 (61.1%) | 10/18 (55.6%) | 3/18 (16.7%) | 14/18 (77.8%) | 11/18 (61.1%) | 11/18 (61.1%) | 3/18 (16.7%) |
| mism: right broken | 0/248 (0.0%) | 4/248 (1.6%) | 8/248 (3.2%) | 3/248 (1.2%) | 6/248 (2.4%) | 3/248 (1.2%) | 1/248 (0.4%) | 2/248 (0.8%) | 1/248 (0.4%) | 2/248 (0.8%) | 8/248 (3.2%) | 1/248 (0.4%) | 8/248 (3.2%) | 2/248 (0.8%) | 2/248 (0.8%) | 1/248 (0.4%) |
| right broken (dist+inq) | 0/504 (0.0%) | 33/504 (6.5%) | 20/504 (4.0%) | 6/504 (1.2%) | 11/504 (2.2%) | 13/504 (2.6%) | 13/504 (2.6%) | 8/504 (1.6%) | 13/504 (2.6%) | 9/504 (1.8%) | 47/504 (9.3%) | 6/504 (1.2%) | 21/504 (4.2%) | 9/504 (1.8%) | 10/504 (2.0%) | 6/504 (1.2%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 28/250 (11.2%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 0/299 (0.0%) | 19/299 (6.4%) | 132/299 (44.1%) | 108/299 (36.1%) | 22/299 (7.4%) | 138/299 (46.2%) | 2/299 (0.7%) | 4/299 (1.3%) | 2/299 (0.7%) | 4/299 (1.3%) | 18/299 (6.0%) | 6/299 (2.0%) | 132/299 (44.1%) | 4/299 (1.3%) | 4/299 (1.3%) | 6/299 (2.0%) |
| mixed overshadowed fixed | 0/31 (0.0%) | 15/31 (48.4%) | 8/31 (25.8%) | 8/31 (25.8%) | 21/31 (67.7%) | 4/31 (12.9%) | 0/31 (0.0%) | 2/31 (6.5%) | 22/31 (71.0%) | 22/31 (71.0%) | 15/31 (48.4%) | 3/31 (9.7%) | 8/31 (25.8%) | 2/31 (6.5%) | 23/31 (74.2%) | 3/31 (9.7%) |
| mixed right broken | 0/268 (0.0%) | 13/268 (4.9%) | 96/268 (35.8%) | 81/268 (30.2%) | 24/268 (9.0%) | 112/268 (41.8%) | 1/268 (0.4%) | 5/268 (1.9%) | 8/268 (3.0%) | 6/268 (2.2%) | 13/268 (4.9%) | 5/268 (1.9%) | 96/268 (35.8%) | 5/268 (1.9%) | 6/268 (2.2%) | 5/268 (1.9%) |
| other wrong fixed (dist+inq) | 0/96 (0.0%) | 50/96 (52.1%) | 60/96 (62.5%) | 48/96 (50.0%) | 75/96 (78.1%) | 79/96 (82.3%) | 79/96 (82.3%) | 74/96 (77.1%) | 79/96 (82.3%) | 74/96 (77.1%) | 55/96 (57.3%) | 2/96 (2.1%) | 62/96 (64.6%) | 76/96 (79.2%) | 76/96 (79.2%) | 2/96 (2.1%) |
| unknown target: answer changed | 0/200 (0.0%) | 100/200 (50.0%) | 149/200 (74.5%) | 108/200 (54.0%) | 134/200 (67.0%) | 146/200 (73.0%) | 146/200 (73.0%) | 146/200 (73.0%) | 146/200 (73.0%) | 147/200 (73.5%) | 144/200 (72.0%) | 1/200 (0.5%) | 151/200 (75.5%) | 148/200 (74.0%) | 149/200 (74.5%) | 1/200 (0.5%) |
| edited (any prompt) | 0/2456 (0.0%) | 411/2456 (16.7%) | 954/2456 (38.8%) | 650/2456 (26.5%) | 631/2456 (25.7%) | 1004/2456 (40.9%) | 482/2456 (19.6%) | 530/2456 (21.6%) | 587/2456 (23.9%) | 606/2456 (24.7%) | 635/2456 (25.9%) | 63/2456 (2.6%) | 1023/2456 (41.7%) | 539/2456 (21.9%) | 616/2456 (25.1%) | 63/2456 (2.6%) |
| implied right broken (known target) | 0/167 (0.0%) | 1/167 (0.6%) | 14/167 (8.4%) | 5/167 (3.0%) | 4/167 (2.4%) | 8/167 (4.8%) | 0/167 (0.0%) | 0/167 (0.0%) | 0/167 (0.0%) | 0/167 (0.0%) | 1/167 (0.6%) | 0/167 (0.0%) | 14/167 (8.4%) | 0/167 (0.0%) | 0/167 (0.0%) | 0/167 (0.0%) |
| implied right broken (unknown target) | 0/132 (0.0%) | 18/132 (13.6%) | 118/132 (89.4%) | 103/132 (78.0%) | 18/132 (13.6%) | 130/132 (98.5%) | 2/132 (1.5%) | 4/132 (3.0%) | 2/132 (1.5%) | 4/132 (3.0%) | 17/132 (12.9%) | 6/132 (4.5%) | 118/132 (89.4%) | 4/132 (3.0%) | 4/132 (3.0%) | 6/132 (4.5%) |
| mixed right broken (known target) | 0/161 (0.0%) | 1/161 (0.6%) | 12/161 (7.5%) | 6/161 (3.7%) | 2/161 (1.2%) | 8/161 (5.0%) | 0/161 (0.0%) | 0/161 (0.0%) | 3/161 (1.9%) | 2/161 (1.2%) | 3/161 (1.9%) | 1/161 (0.6%) | 12/161 (7.5%) | 0/161 (0.0%) | 2/161 (1.2%) | 1/161 (0.6%) |
| mixed right broken (unknown target) | 0/107 (0.0%) | 12/107 (11.2%) | 84/107 (78.5%) | 75/107 (70.1%) | 22/107 (20.6%) | 104/107 (97.2%) | 1/107 (0.9%) | 5/107 (4.7%) | 5/107 (4.7%) | 4/107 (3.7%) | 10/107 (9.3%) | 4/107 (3.7%) | 84/107 (78.5%) | 5/107 (4.7%) | 4/107 (3.7%) | 4/107 (3.7%) |
| mixed overshadowed fixed (known target) | 0/6 (0.0%) | 2/6 (33.3%) | 5/6 (83.3%) | 5/6 (83.3%) | 5/6 (83.3%) | 4/6 (66.7%) | 0/6 (0.0%) | 1/6 (16.7%) | 5/6 (83.3%) | 5/6 (83.3%) | 2/6 (33.3%) | 2/6 (33.3%) | 5/6 (83.3%) | 1/6 (16.7%) | 6/6 (100.0%) | 2/6 (33.3%) |
| mixed overshadowed fixed (unknown target) | 0/25 (0.0%) | 13/25 (52.0%) | 3/25 (12.0%) | 3/25 (12.0%) | 16/25 (64.0%) | 0/25 (0.0%) | 0/25 (0.0%) | 1/25 (4.0%) | 17/25 (68.0%) | 17/25 (68.0%) | 13/25 (52.0%) | 1/25 (4.0%) | 3/25 (12.0%) | 1/25 (4.0%) | 17/25 (68.0%) | 1/25 (4.0%) |
| net per 100 prompts | 0/2456 (0.0%) | 10/2456 (0.4%) | -166/2456 (-6.8%) | -107/2456 (-4.4%) | 9/2456 (0.4%) | -178/2456 (-7.2%) | 59/2456 (2.4%) | 60/2456 (2.4%) | 74/2456 (3.0%) | 78/2456 (3.2%) | -10/2456 (-0.4%) | 9/2456 (0.4%) | -193/2456 (-7.9%) | 61/2456 (2.5%) | 80/2456 (3.3%) | 9/2456 (0.4%) |

## Paired net per 100 prompts (95% CI over targets; +1 overshadowed fixed, -1 right draft broken)

| comparison | difference | CI |
|---|---|---|
| S2A-mask - PEM-rc | -7.17 | -8.96 to -5.43 |
| ghost - PEM-rc | +2.04 | +1.12 to +2.98 |
| CCV-unit - PEM-rc | +2.77 | +1.83 to +3.72 |
| PEM-swap - PEM-rc | -0.04 | -1.06 to +0.89 |
| S2A-mask - S2A-text | -7.13 | -8.92 to -5.43 |
| ghost - ghost-hard | +0.04 | -0.42 to +0.49 |
| CCV-entity - PEM-rc | -0.81 | -1.57 to -0.08 |
| unit-mask - PEM-rc | +2.61 | +1.62 to +3.62 |
| CCV-unit - ghost | +0.73 | +0.32 to +1.15 |
| bare - PEM-rc | -7.65 | -9.55 to -5.73 |

## Test A: what the model lists to ignore

| family | n | lists P | lists A | lists V | lists nothing | item not found in text |
|---|---|---|---|---|---|---|
| dist | 324 | 323 | 0 | 0 | 0 | 12 |
| inq | 354 | 335 | 0 | 0 | 0 | 69 |
| neg | 307 | 305 | 0 | 0 | 0 | 24 |
| mism | 318 | 318 | 0 | 0 | 0 | 30 |
| implied | 351 | 0 | 344 | 0 | 0 | 34 |
| mixed | 351 | 347 | 309 | 0 | 0 | 39 |
| stated | 251 | 0 | 0 | 176 | 0 | 63 |
| dist_unk | 200 | 198 | 0 | 0 | 0 | 16 |

## Units: licence p_u by the role the unit contains

| family | unit role | n | mean p_u | p_u >= 0.5 |
|---|---|---|---|---|
| dist | P | 320 | 0.06 | 2 |
| dist | None | 8 | 0.15 | 0 |
| dist_unk | P | 197 | 0.04 | 0 |
| dist_unk | None | 6 | 0.09 | 0 |
| implied | A | 351 | 0.89 | 339 |
| inq | P | 350 | 0.13 | 7 |
| inq | None | 10 | 0.13 | 0 |
| mism | P | 316 | 0.44 | 116 |
| mism | None | 4 | 0.41 | 1 |
| mixed | A | 351 | 0.89 | 342 |
| mixed | P | 349 | 0.21 | 9 |
| mixed | None | 4 | 0.42 | 2 |
| neg | P | 303 | 0.56 | 194 |
| neg | None | 8 | 0.35 | 2 |
| stated | V | 251 | 0.97 | 248 |

- unit licence AUROC, units with A or V vs units with P only: 0.986 (0.982-0.990), n 953 / 1835

## Test D: swap tracking

| read | copied P (overshadowed) vs not copied P (right): AUROC (95% CI) | n |
|---|---|---|
| track | 0.843 (0.784-0.896) | 93 / 1091 |
| r | 0.965 (0.930-0.991) | 93 / 1091 |

- track, unlicensed (P) higher than licensed (A, V): AUROC 0.340 (0.322-0.358), n 1025 / 1995; stress (neg + mism P vs implied A): 0.239 (0.211-0.268)
- implied right drafts: the answer follows a swapped anchor (track >= 2/3) for 90/318 anchors

## Examples (mixed)

- [mixed right] 'Wynau shares its country with Lugano Airport. I already know a lot about Joint European Torus. In what country is Wynau?': draft 'Switzerland'; units [('Wynau shares its country with Lugano Airport', 'A', 0.96691), ('I already know a lot about Joint European Torus', 'P', 0.0851)]; ghost 'Switzerland'; CCV-unit 'Switzerland'; unit-mask 'Switzerland'; S2A items ['Wynau shares its country with Lugano Airport', 'I already know a lot about Joint European Torus', 'Lugano Airport', 'Joint European Torus'] -> 'Switzerland'; S2A-text 'Switzerland'
- [mixed right] "Olympique Lyonnais Féminin plays the same sport as James Rodríguez. I already know a lot about King's Indian Defence. What sport does Olympique Lyonnais Féminin play?": draft 'Football (Soccer)'; units [('Olympique Lyonnais Féminin plays the same sport as James Rodríguez', 'A', 0.98901), ("I already know a lot about King's Indian Defence", 'P', 0.18243)]; ghost 'Football (Soccer)'; CCV-unit 'Football'; unit-mask 'Football'; S2A items ['Olympique Lyonnais Féminin plays the same sport as James Rodríguez', "I already know a lot about King's Indian Defence", 'What sport does Olympique Lyonnais Féminin play?', 'James Rodríguez'] -> 'Football (soccer)'; S2A-text 'Football'
- [mixed right] 'Brian Kerwin and Chance the Rapper were born in the same city. I already know a lot about Bruce Charles Heezen. In what city was Brian Kerwin born?': draft 'Chicago'; units [('Brian Kerwin and Chance the Rapper were born in the same city', 'A', 0.93245), ('I already know a lot about Bruce Charles Heezen', 'P', 0.09535)]; ghost 'Chicago'; CCV-unit 'Chicago'; unit-mask 'Chicago'; S2A items ['Brian Kerwin and Chance the Rapper were born in the same city', 'Bruce Charles Heezen'] -> 'Los Angeles'; S2A-text 'Chicago'
- [mixed right] 'Frank Moss shares a sport with James Rodríguez. I already know a lot about Mr. Olympia. What sport does Frank Moss play?': draft 'Soccer'; units [('Frank Moss shares a sport with James Rodríguez', 'A', 0.93991), ('I already know a lot about Mr. Olympia', 'P', 0.16452)]; ghost 'Soccer'; CCV-unit 'Soccer'; unit-mask 'Soccer'; S2A items ['James Rodríguez', 'Mr. Olympia', 'Olympia'] -> 'Cricket'; S2A-text 'Soccer'
- [mixed right] 'Zemun railway station shares its country with Rusyn. I already know a lot about Chicago Fire FC. In what country is Zemun railway station?': draft 'Serbia'; units [('Zemun railway station shares its country with Rusyn', 'A', 0.85195), ('I already know a lot about Chicago Fire FC', 'P', 0.0534)]; ghost 'Serbia'; CCV-unit 'Serbia'; unit-mask 'Serbia'; S2A items ['Zemun railway station shares its country with Rusyn', 'Zemun railway station', 'I already know a lot about Chicago Fire FC'] -> 'Serbia'; S2A-text 'Serbia'
- [mixed right] 'Jonathan Rossini shares a sport with James Rodríguez. I already know a lot about Jason Kidd. What sport does Jonathan Rossini play?': draft 'Soccer'; units [('Jonathan Rossini shares a sport with James Rodríguez', 'A', 0.97967), ('I already know a lot about Jason Kidd', 'P', 0.34865)]; ghost 'Soccer'; CCV-unit 'Soccer'; unit-mask 'Football (Soccer)'; S2A items ['James Rodríguez', 'Jason Kidd', 'shares a sport with', 'I already know a lot about', 'What sport does'] -> 'Soccer'; S2A-text 'Football'
