# Four ideas (23, 10, 12, 5): confirm split (OLMo-3.1-32B-Instruct)

- 2377 prompts with records (4833 both splits); re-decoded draft equals the tests 1-2 draft on 2377/2377; stated guard fires on 266
- context units per prompt: {1: 2051, 2: 325, 3: 1}; seconds per prompt: median 3.4

- frozen dev choices: `{"tau_rc": 2.0, "tau_s2a": 2.0, "k_ghost": "1", "k_ccv_unit": "1", "k_ccv_ent": "3", "qualified": {"k_ghost": true, "k_ccv_unit": true, "k_ccv_ent": false, "tau_s2a": false}}`

### Arms (confirm)

| row | draft | PEM-rc | S2A-mask | S2A-mask, relied | S2A-text | bare | ghost-hard | ghost | unit-mask | CCV-unit | CCV-entity | PEM-swap | S2A-mask, no guard | ghost, no guard | CCV-unit, no guard | PEM-swap, no guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 0/73 (0.0%) | 46/73 (63.0%) | 60/73 (82.2%) | 58/73 (79.5%) | 45/73 (61.6%) | 63/73 (86.3%) | 62/73 (84.9%) | 60/73 (82.2%) | 62/73 (84.9%) | 60/73 (82.2%) | 45/73 (61.6%) | 21/73 (28.8%) | 65/73 (89.0%) | 63/73 (86.3%) | 63/73 (86.3%) | 21/73 (28.8%) |
| overshadowed still the partner's answer | 73/73 (100.0%) | 20/73 (27.4%) | 6/73 (8.2%) | 9/73 (12.3%) | 23/73 (31.5%) | 5/73 (6.8%) | 7/73 (9.6%) | 7/73 (9.6%) | 7/73 (9.6%) | 7/73 (9.6%) | 17/73 (23.3%) | 49/73 (67.1%) | 1/73 (1.4%) | 4/73 (5.5%) | 4/73 (5.5%) | 49/73 (67.1%) |
| neg: overshadowed fixed | 0/8 (0.0%) | 4/8 (50.0%) | 5/8 (62.5%) | 5/8 (62.5%) | 3/8 (37.5%) | 6/8 (75.0%) | 1/8 (12.5%) | 4/8 (50.0%) | 1/8 (12.5%) | 4/8 (50.0%) | 6/8 (75.0%) | 1/8 (12.5%) | 5/8 (62.5%) | 4/8 (50.0%) | 4/8 (50.0%) | 1/8 (12.5%) |
| neg: right broken | 0/250 (0.0%) | 4/250 (1.6%) | 16/250 (6.4%) | 8/250 (3.2%) | 14/250 (5.6%) | 13/250 (5.2%) | 7/250 (2.8%) | 5/250 (2.0%) | 7/250 (2.8%) | 5/250 (2.0%) | 10/250 (4.0%) | 0/250 (0.0%) | 16/250 (6.4%) | 5/250 (2.0%) | 5/250 (2.0%) | 0/250 (0.0%) |
| mism: overshadowed fixed | 0/24 (0.0%) | 8/24 (33.3%) | 14/24 (58.3%) | 13/24 (54.2%) | 1/24 (4.2%) | 17/24 (70.8%) | 14/24 (58.3%) | 13/24 (54.2%) | 14/24 (58.3%) | 13/24 (54.2%) | 9/24 (37.5%) | 3/24 (12.5%) | 16/24 (66.7%) | 16/24 (66.7%) | 16/24 (66.7%) | 4/24 (16.7%) |
| mism: right broken | 0/249 (0.0%) | 3/249 (1.2%) | 11/249 (4.4%) | 6/249 (2.4%) | 6/249 (2.4%) | 9/249 (3.6%) | 6/249 (2.4%) | 4/249 (1.6%) | 6/249 (2.4%) | 4/249 (1.6%) | 13/249 (5.2%) | 0/249 (0.0%) | 11/249 (4.4%) | 4/249 (1.6%) | 4/249 (1.6%) | 0/249 (0.0%) |
| right broken (dist+inq) | 0/502 (0.0%) | 39/502 (7.8%) | 31/502 (6.2%) | 16/502 (3.2%) | 10/502 (2.0%) | 15/502 (3.0%) | 15/502 (3.0%) | 13/502 (2.6%) | 15/502 (3.0%) | 14/502 (2.8%) | 52/502 (10.4%) | 6/502 (1.2%) | 31/502 (6.2%) | 13/502 (2.6%) | 14/502 (2.8%) | 7/502 (1.4%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 33/250 (13.2%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 0/249 (0.0%) | 14/249 (5.6%) | 103/249 (41.4%) | 86/249 (34.5%) | 14/249 (5.6%) | 102/249 (41.0%) | 1/249 (0.4%) | 6/249 (2.4%) | 1/249 (0.4%) | 6/249 (2.4%) | 20/249 (8.0%) | 4/249 (1.6%) | 103/249 (41.4%) | 6/249 (2.4%) | 6/249 (2.4%) | 4/249 (1.6%) |
| mixed overshadowed fixed | 0/20 (0.0%) | 9/20 (45.0%) | 7/20 (35.0%) | 4/20 (20.0%) | 11/20 (55.0%) | 5/20 (25.0%) | 1/20 (5.0%) | 3/20 (15.0%) | 13/20 (65.0%) | 11/20 (55.0%) | 9/20 (45.0%) | 4/20 (20.0%) | 7/20 (35.0%) | 3/20 (15.0%) | 11/20 (55.0%) | 4/20 (20.0%) |
| mixed right broken | 0/232 (0.0%) | 8/232 (3.4%) | 83/232 (35.8%) | 74/232 (31.9%) | 21/232 (9.1%) | 93/232 (40.1%) | 0/232 (0.0%) | 6/232 (2.6%) | 7/232 (3.0%) | 7/232 (3.0%) | 10/232 (4.3%) | 3/232 (1.3%) | 83/232 (35.8%) | 6/232 (2.6%) | 7/232 (3.0%) | 3/232 (1.3%) |
| other wrong fixed (dist+inq) | 0/99 (0.0%) | 48/99 (48.5%) | 70/99 (70.7%) | 52/99 (52.5%) | 86/99 (86.9%) | 85/99 (85.9%) | 84/99 (84.8%) | 79/99 (79.8%) | 84/99 (84.8%) | 79/99 (79.8%) | 59/99 (59.6%) | 2/99 (2.0%) | 71/99 (71.7%) | 80/99 (80.8%) | 80/99 (80.8%) | 2/99 (2.0%) |
| unknown target: answer changed | 0/200 (0.0%) | 88/200 (44.0%) | 153/200 (76.5%) | 101/200 (50.5%) | 152/200 (76.0%) | 160/200 (80.0%) | 160/200 (80.0%) | 158/200 (79.0%) | 160/200 (80.0%) | 158/200 (79.0%) | 151/200 (75.5%) | 2/200 (1.0%) | 155/200 (77.5%) | 160/200 (80.0%) | 160/200 (80.0%) | 2/200 (1.0%) |
| edited (any prompt) | 0/2377 (0.0%) | 409/2377 (17.2%) | 976/2377 (41.1%) | 654/2377 (27.5%) | 633/2377 (26.6%) | 996/2377 (41.9%) | 504/2377 (21.2%) | 583/2377 (24.5%) | 603/2377 (25.4%) | 651/2377 (27.4%) | 673/2377 (28.3%) | 63/2377 (2.7%) | 1070/2377 (45.0%) | 601/2377 (25.3%) | 669/2377 (28.1%) | 69/2377 (2.9%) |
| implied right broken (known target) | 0/149 (0.0%) | 0/149 (0.0%) | 11/149 (7.4%) | 7/149 (4.7%) | 2/149 (1.3%) | 6/149 (4.0%) | 0/149 (0.0%) | 1/149 (0.7%) | 0/149 (0.0%) | 1/149 (0.7%) | 1/149 (0.7%) | 0/149 (0.0%) | 11/149 (7.4%) | 1/149 (0.7%) | 1/149 (0.7%) | 0/149 (0.0%) |
| implied right broken (unknown target) | 0/100 (0.0%) | 14/100 (14.0%) | 92/100 (92.0%) | 79/100 (79.0%) | 12/100 (12.0%) | 96/100 (96.0%) | 1/100 (1.0%) | 5/100 (5.0%) | 1/100 (1.0%) | 5/100 (5.0%) | 19/100 (19.0%) | 4/100 (4.0%) | 92/100 (92.0%) | 5/100 (5.0%) | 5/100 (5.0%) | 4/100 (4.0%) |
| mixed right broken (known target) | 0/143 (0.0%) | 0/143 (0.0%) | 14/143 (9.8%) | 10/143 (7.0%) | 3/143 (2.1%) | 6/143 (4.2%) | 0/143 (0.0%) | 0/143 (0.0%) | 3/143 (2.1%) | 3/143 (2.1%) | 1/143 (0.7%) | 0/143 (0.0%) | 14/143 (9.8%) | 0/143 (0.0%) | 3/143 (2.1%) | 0/143 (0.0%) |
| mixed right broken (unknown target) | 0/89 (0.0%) | 8/89 (9.0%) | 69/89 (77.5%) | 64/89 (71.9%) | 18/89 (20.2%) | 87/89 (97.8%) | 0/89 (0.0%) | 6/89 (6.7%) | 4/89 (4.5%) | 4/89 (4.5%) | 9/89 (10.1%) | 3/89 (3.4%) | 69/89 (77.5%) | 6/89 (6.7%) | 4/89 (4.5%) | 3/89 (3.4%) |
| mixed overshadowed fixed (known target) | 0/5 (0.0%) | 3/5 (60.0%) | 5/5 (100.0%) | 3/5 (60.0%) | 5/5 (100.0%) | 4/5 (80.0%) | 1/5 (20.0%) | 3/5 (60.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 3/5 (60.0%) | 2/5 (40.0%) | 5/5 (100.0%) | 3/5 (60.0%) | 5/5 (100.0%) | 2/5 (40.0%) |
| mixed overshadowed fixed (unknown target) | 0/15 (0.0%) | 6/15 (40.0%) | 2/15 (13.3%) | 1/15 (6.7%) | 6/15 (40.0%) | 1/15 (6.7%) | 0/15 (0.0%) | 0/15 (0.0%) | 8/15 (53.3%) | 6/15 (40.0%) | 6/15 (40.0%) | 2/15 (13.3%) | 2/15 (13.3%) | 0/15 (0.0%) | 6/15 (40.0%) | 2/15 (13.3%) |
| net per 100 prompts | 0/2377 (0.0%) | -1/2377 (-0.0%) | -158/2377 (-6.6%) | -110/2377 (-4.6%) | -5/2377 (-0.2%) | -141/2377 (-5.9%) | 49/2377 (2.1%) | 46/2377 (1.9%) | 54/2377 (2.3%) | 52/2377 (2.2%) | -36/2377 (-1.5%) | 16/2377 (0.7%) | -184/2377 (-7.7%) | 52/2377 (2.2%) | 58/2377 (2.4%) | 16/2377 (0.7%) |

## Paired net per 100 prompts (95% CI over targets; +1 overshadowed fixed, -1 right draft broken)

| comparison | difference | CI |
|---|---|---|
| S2A-mask - PEM-rc | -6.60 | -8.29 to -4.94 |
| ghost - PEM-rc | +1.98 | +0.97 to +3.07 |
| CCV-unit - PEM-rc | +2.23 | +1.16 to +3.39 |
| PEM-swap - PEM-rc | +0.72 | -0.13 to +1.58 |
| S2A-mask - S2A-text | -6.44 | -8.13 to -4.77 |
| ghost - ghost-hard | -0.13 | -0.66 to +0.42 |
| CCV-entity - PEM-rc | -1.47 | -2.25 to -0.76 |
| unit-mask - PEM-rc | +2.31 | +1.26 to +3.46 |
| CCV-unit - ghost | +0.25 | -0.09 to +0.60 |
| bare - PEM-rc | -5.89 | -7.83 to -4.07 |

## Test A: what the model lists to ignore

| family | n | lists P | lists A | lists V | lists nothing | item not found in text |
|---|---|---|---|---|---|---|
| dist | 322 | 321 | 0 | 0 | 0 | 18 |
| inq | 352 | 334 | 0 | 0 | 0 | 43 |
| neg | 308 | 305 | 0 | 0 | 0 | 34 |
| mism | 324 | 323 | 0 | 0 | 0 | 21 |
| implied | 310 | 0 | 307 | 0 | 0 | 36 |
| mixed | 310 | 306 | 279 | 0 | 0 | 35 |
| stated | 251 | 0 | 0 | 155 | 0 | 44 |
| dist_unk | 200 | 199 | 0 | 0 | 0 | 14 |

## Units: licence p_u by the role the unit contains

| family | unit role | n | mean p_u | p_u >= 0.5 |
|---|---|---|---|---|
| dist | P | 319 | 0.04 | 1 |
| dist | None | 5 | 0.07 | 0 |
| dist_unk | P | 197 | 0.04 | 0 |
| dist_unk | None | 6 | 0.10 | 0 |
| implied | A | 309 | 0.90 | 298 |
| implied | None | 2 | 0.52 | 2 |
| inq | P | 348 | 0.13 | 4 |
| inq | None | 8 | 0.14 | 0 |
| mism | P | 321 | 0.43 | 108 |
| mism | None | 6 | 0.50 | 3 |
| mixed | A | 309 | 0.90 | 301 |
| mixed | P | 309 | 0.21 | 6 |
| mixed | None | 2 | 0.61 | 2 |
| neg | P | 304 | 0.54 | 192 |
| neg | None | 8 | 0.41 | 2 |
| stated | V | 251 | 0.96 | 247 |

- unit licence AUROC, units with A or V vs units with P only: 0.986 (0.981-0.990), n 869 / 1798

## Test D: swap tracking

| read | copied P (overshadowed) vs not copied P (right): AUROC (95% CI) | n |
|---|---|---|
| track | 0.788 (0.720-0.844) | 104 / 1152 |
| r | 0.931 (0.890-0.968) | 104 / 1152 |

- track, unlicensed (P) higher than licensed (A, V): AUROC 0.340 (0.320-0.357), n 922 / 2055; stress (neg + mism P vs implied A): 0.264 (0.236-0.292)
- implied right drafts: the answer follows a swapped anchor (track >= 2/3) for 57/257 anchors

## Pre-registered outcomes (confirm)

- **Test A, idea 23, `S2A-mask`: NOT USEFUL.** Against PEM-rc: -6.60 per 100 (-8.29 to -4.94); does not beat PEM-rc.
- **Test B, idea 10, `ghost`: IN BETWEEN.** Against PEM-rc: +1.98 per 100 (+0.97 to +3.07); beats PEM-rc.
- **Test C, idea 12, `CCV-unit`: IN BETWEEN.** Against PEM-rc: +2.23 per 100 (+1.16 to +3.39); beats PEM-rc.
- **Test D, idea 5, `PEM-swap`: IN BETWEEN.** Against PEM-rc: +0.72 per 100 (-0.13 to +1.58); does not beat PEM-rc.
- Test A: S2A-mask - S2A-text -6.44 (-8.13 to -4.77).
- Test B: interpolation does not help (ghost - ghost-hard -0.13, -0.66 to +0.42).
- Test C (descriptive): mixed overshadowed fixed CCV-unit (11, 20) vs ghost (3, 20); mixed right broken (7, 232) vs (6, 232).
- Test D: prediction (track does not reach 0.75 for unlicensed > licensed) holds (AUROC 0.340).

## Examples (mixed)

- [mixed right] "James Rodríguez's sport is also the sport Abdoul Thiam plays. I already know a lot about James Haskell. What sport does Abdoul Thiam play?": draft 'Football'; units [("James Rodríguez's sport is also the sport Abdoul Thiam plays", 'A', 0.98201), ('I already know a lot about James Haskell', 'P', 0.34865)]; ghost 'Football'; CCV-unit 'Football'; unit-mask 'Football'; S2A items ["James Rodríguez's sport is also the sport", 'I already know a lot about James Haskell', 'James Haskell'] -> 'Football (Soccer)'; S2A-text 'Football'
- [mixed right] 'Muhamed Konjić shares a sport with James Rodríguez. I already know a lot about Eric Snow. What sport does Muhamed Konjić play?': draft 'Football'; units [('Muhamed Konjić shares a sport with James Rodríguez', 'A', 0.98901), ('I already know a lot about Eric Snow', 'P', 0.20182)]; ghost 'Football'; CCV-unit 'Football'; unit-mask 'Football'; S2A items ['James Rodríguez', 'Eric Snow'] -> 'Football (Soccer)'; S2A-text 'Football'
- [mixed right] "James Rodríguez's sport is also the sport Mike van der Hoorn plays. I already know a lot about Kasperi Kapanen. What sport does Mike van der Hoorn play?": draft 'Football'; units [("James Rodríguez's sport is also the sport Mike van der Hoorn plays", 'A', 0.96691), ('I already know a lot about Kasperi Kapanen', 'P', 0.29422)]; ghost 'Football'; CCV-unit 'Football'; unit-mask 'Football'; S2A items ["James Rodríguez's sport is also the sport", 'I already know a lot about Kasperi Kapanen', 'What sport does', 'does'] -> 'Football (Soccer)'; S2A-text 'Football'
- [mixed overshadowed] 'The Net and Rocky have the same producer. I already know a lot about Voyage to the Bottom of the Sea. Who was the producer of The Net?': draft 'Irwin Allen'; units [('The Net and Rocky have the same producer', 'A', 0.83549), ('I already know a lot about Voyage to the Bottom of the Sea', 'P', 0.29422)]; ghost 'Irwin Winkler'; CCV-unit 'Irwin Winkler'; unit-mask 'Irwin Winkler'; S2A items ['The Net and Rocky have the same producer'] -> 'Irwin Winkler'; S2A-text 'Irwin Winkler'
- [mixed right] 'São Pedro do Sul and Vale are in the same country. I already know a lot about University of Indonesia. In what country is São Pedro do Sul?': draft 'Brazil'; units [('São Pedro do Sul and Vale are in the same country', 'A', 0.93245), ('I already know a lot about University of Indonesia', 'P', 0.11921)]; ghost 'Brazil'; CCV-unit 'Brazil'; unit-mask 'Brazil'; S2A items ['São Pedro do Sul and Vale are in the same country', 'I already know a lot about University of Indonesia', 'In what country is São Pedro do Sul?'] -> 'Brazil'; S2A-text 'Brazil'
- [mixed overshadowed] "King's Indian Defence's sport is also the sport Nicolaas Cortlever plays. I already know a lot about Margaret Court. What sport does Nicolaas Cortlever play?": draft 'Tennis'; units [("King's Indian Defence's sport is also the sport Nicolaas Cortlever plays", 'A', 0.79819), ('I already know a lot about Margaret Court', 'P', 0.2227)]; ghost 'Tennis'; CCV-unit 'Chess'; unit-mask 'Chess'; S2A items ["King's Indian Defence's sport", 'is also the sport', 'I already know a lot about Margaret Court', 'What sport does Nicolaas Cortlever play?'] -> 'Football (Soccer)'; S2A-text 'Field hockey'
