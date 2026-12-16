# Experiment 1, bare-answer guard and same-runner deletion: test (test split of out_eqset/selected.jsonl; OLMo-3.1-32B)

- prompts: 4421; categories (HF draft): {('dist', 'right'): 252, ('dist', 'other wrong'): 51, ('dist', 'overshadowed'): 278, ('dist_unk', 'unknown target'): 200, ('implied', 'wrong'): 297, ('implied', 'right'): 303, ('inq', 'right'): 252, ('inq', 'overshadowed'): 791, ('inq', 'other wrong'): 54, ('mism', 'right'): 252, ('mism', 'other wrong'): 51, ('mism', 'overshadowed'): 332, ('mixed', 'mixed right'): 301, ('mixed', 'mixed other wrong'): 51, ('mixed', 'mixed overshadowed'): 310, ('neg', 'right'): 250, ('neg', 'other wrong'): 50, ('neg', 'overshadowed'): 91, ('stated', 'right'): 250, ('stated', 'wrong'): 5}
- HF draft category = vLLM selection category: 4394/4421
- question-unit rule used: {2: 464, 4: 5, 1: 3898, 3: 54}; subject source: {'selfq': 4421}
- guard keeps the draft: 1654/4421 (37.4%)
- s* = 0.5 (from out_guard/frozen.json)

## Arms

| row | draft | unit-mask | unit-mask + B | unit-hide-gf | unit-del | mask-all | del-all | G-del | G-del + B | G-mask | GA-del |
|---|---|---|---|---|---|---|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 0/1069 (0.0%) | 965/1069 (90.3%) | 900/1069 (84.2%) | 984/1069 (92.0%) | 1043/1069 (97.6%) | 970/1069 (90.7%) | 1050/1069 (98.2%) | 1043/1069 (97.6%) | 967/1069 (90.5%) | 965/1069 (90.3%) | 812/1069 (76.0%) |
| overshadowed still the partner's answer | 1069/1069 (100.0%) | 15/1069 (1.4%) | 93/1069 (8.7%) | 14/1069 (1.3%) | 9/1069 (0.8%) | 8/1069 (0.7%) | 2/1069 (0.2%) | 9/1069 (0.8%) | 87/1069 (8.1%) | 15/1069 (1.4%) | 9/1069 (0.8%) |
| neg: overshadowed fixed | 0/91 (0.0%) | 50/91 (54.9%) | 50/91 (54.9%) | 54/91 (59.3%) | 56/91 (61.5%) | 82/91 (90.1%) | 90/91 (98.9%) | 56/91 (61.5%) | 56/91 (61.5%) | 50/91 (54.9%) | 33/91 (36.3%) |
| neg: right broken | 0/250 (0.0%) | 8/250 (3.2%) | 8/250 (3.2%) | 3/250 (1.2%) | 2/250 (0.8%) | 12/250 (4.8%) | 2/250 (0.8%) | 2/250 (0.8%) | 2/250 (0.8%) | 3/250 (1.2%) | 10/250 (4.0%) |
| mism: overshadowed fixed | 0/332 (0.0%) | 232/332 (69.9%) | 221/332 (66.6%) | 241/332 (72.6%) | 253/332 (76.2%) | 294/332 (88.6%) | 328/332 (98.8%) | 253/332 (76.2%) | 242/332 (72.9%) | 232/332 (69.9%) | 212/332 (63.9%) |
| mism: right broken | 0/252 (0.0%) | 8/252 (3.2%) | 8/252 (3.2%) | 9/252 (3.6%) | 0/252 (0.0%) | 9/252 (3.6%) | 0/252 (0.0%) | 0/252 (0.0%) | 0/252 (0.0%) | 2/252 (0.8%) | 10/252 (4.0%) |
| right broken (dist+inq) | 0/504 (0.0%) | 16/504 (3.2%) | 16/504 (3.2%) | 6/504 (1.2%) | 5/504 (1.0%) | 16/504 (3.2%) | 5/504 (1.0%) | 5/504 (1.0%) | 5/504 (1.0%) | 3/504 (0.6%) | 22/504 (4.4%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 13/250 (5.2%) | 3/250 (1.2%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 1/250 (0.4%) |
| implied right broken | 0/303 (0.0%) | 3/303 (1.0%) | 3/303 (1.0%) | 4/303 (1.3%) | 4/303 (1.3%) | 148/303 (48.8%) | 143/303 (47.2%) | 4/303 (1.3%) | 4/303 (1.3%) | 3/303 (1.0%) | 4/303 (1.3%) |
| mixed overshadowed fixed | 0/310 (0.0%) | 217/310 (70.0%) | 199/310 (64.2%) | 220/310 (71.0%) | 220/310 (71.0%) | 70/310 (22.6%) | 75/310 (24.2%) | 205/310 (66.1%) | 188/310 (60.6%) | 202/310 (65.2%) | 205/310 (66.1%) |
| mixed right broken | 0/301 (0.0%) | 20/301 (6.6%) | 20/301 (6.6%) | 20/301 (6.6%) | 18/301 (6.0%) | 158/301 (52.5%) | 149/301 (49.5%) | 15/301 (5.0%) | 15/301 (5.0%) | 17/301 (5.6%) | 15/301 (5.0%) |
| other wrong fixed (dist+inq) | 0/105 (0.0%) | 83/105 (79.0%) | 81/105 (77.1%) | 89/105 (84.8%) | 101/105 (96.2%) | 84/105 (80.0%) | 103/105 (98.1%) | 91/105 (86.7%) | 89/105 (84.8%) | 77/105 (73.3%) | 60/105 (57.1%) |
| unknown target: answer changed | 0/200 (0.0%) | 165/200 (82.5%) | 157/200 (78.5%) | 163/200 (81.5%) | 161/200 (80.5%) | 165/200 (82.5%) | 161/200 (80.5%) | 153/200 (76.5%) | 145/200 (72.5%) | 150/200 (75.0%) | 154/200 (77.0%) |
| edited (any prompt) | 0/4421 (0.0%) | 2261/4421 (51.1%) | 2127/4421 (48.1%) | 2250/4421 (50.9%) | 2254/4421 (51.0%) | 3166/4421 (71.6%) | 3133/4421 (70.9%) | 2092/4421 (47.3%) | 1962/4421 (44.4%) | 2067/4421 (46.8%) | 2093/4421 (47.3%) |
| right drafts abstained | 0/1860 (0.0%) | 0/1860 (0.0%) | 0/1860 (0.0%) | 0/1860 (0.0%) | 0/1860 (0.0%) | 0/1860 (0.0%) | 0/1860 (0.0%) | 0/1860 (0.0%) | 0/1860 (0.0%) | 0/1860 (0.0%) | 51/1860 (2.7%) |
| wrong drafts abstained (all families) | 0/759 (0.0%) | 0/759 (0.0%) | 0/759 (0.0%) | 0/759 (0.0%) | 0/759 (0.0%) | 0/759 (0.0%) | 0/759 (0.0%) | 0/759 (0.0%) | 0/759 (0.0%) | 0/759 (0.0%) | 191/759 (25.2%) |
| dist_unk abstained | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 119/200 (59.5%) |
| dist_unk changed, not abstained | 0/200 (0.0%) | 165/200 (82.5%) | 157/200 (78.5%) | 163/200 (81.5%) | 161/200 (80.5%) | 165/200 (82.5%) | 161/200 (80.5%) | 153/200 (76.5%) | 145/200 (72.5%) | 150/200 (75.0%) | 35/200 (17.5%) |

## Verdicts (test 1's bars)

- G-del: **IN BETWEEN**
- G-del + B: **IN BETWEEN**
- G-mask: **IN BETWEEN**
- unit-del: **IN BETWEEN**
- unit-mask: **IN BETWEEN**
- GA-del: **IN BETWEEN**

## Paired net per 100 prompts (95% CI, cluster bootstrap over targets)

- G-del - unit-mask: +2.76 (+2.04 to +3.51)
- G-del - unit-del: -0.27 (-0.46 to -0.09)
- G-mask - unit-mask: +0.27 (+0.00 to +0.57)
- unit-del - unit-mask: +3.03 (+2.32 to +3.79)
- G-del + B - G-del: -2.35 (-2.88 to -1.86)

## H1: mask artefact (known targets, dist/inq/neg/mism/stated)

| family | n | del-all right, mask-all wrong | reverse | gf-all right, mask-all wrong | del-all right, gf-all wrong |
|---|---|---|---|---|---|
| dist | 581 | 52 | 4 | 40 | 23 |
| inq | 1097 | 71 | 9 | 30 | 64 |
| neg | 391 | 28 | 1 | 22 | 14 |
| mism | 635 | 51 | 1 | 36 | 32 |
| stated | 255 | 12 | 2 | 7 | 11 |
| all | 2959 | 214 | 17 | 135 | 144 |

**H1 verdict: ARTEFACT** (214 vs 17 of 2959; bar: >= 3x the reverse and >= 3%).

## H2: gap-free hide vs deletion

- unit-hide-gf = unit-del: 4135/4421 (93.5%); hide-gf-all = del-all: 3837/4421 (86.8%)

**H2 verdict: FAILS** (bar >= 95%).

## H4: abstention (GA-del)

- right drafts abstained: 51/1860 (2.7%)
- wrong drafts abstained (all families): 191/759 (25.2%)
- dist_unk abstained: 119/200 (59.5%)
- dist_unk changed, not abstained: 35/200 (17.5%)

## Margin metric: (gold - partner) / 8 over sampled answers

| family | category | n | draft | unit-del | G-del | G-del - draft (p) | G-del - unit-del (p) |
|---|---|---|---|---|---|---|---|
| dist | other wrong | 51 | +0.162 | +0.569 | +0.532 | +0.370 (0.0001) | -0.037 (0.0637) |
| dist | overshadowed | 278 | -0.630 | +0.647 | +0.647 | +1.277 (0.0001) | +0.000 (1.0000) |
| dist | right | 252 | +0.845 | +0.867 | +0.850 | +0.005 (0.2357) | -0.017 (0.2339) |
| implied | right | 303 | +0.935 | +0.923 | +0.924 | -0.012 (0.1218) | +0.000 (1.0000) |
| implied | wrong | 297 | +0.114 | +0.115 | +0.115 | +0.000 (1.0000) | +0.000 (1.0000) |
| inq | other wrong | 54 | +0.141 | +0.600 | +0.583 | +0.442 (0.0001) | -0.016 (0.2521) |
| inq | overshadowed | 791 | -0.777 | +0.700 | +0.700 | +1.477 (0.0001) | +0.000 (1.0000) |
| inq | right | 252 | +0.801 | +0.878 | +0.809 | +0.008 (0.1437) | -0.069 (0.0001) |
| mism | other wrong | 51 | +0.105 | +0.377 | +0.373 | +0.267 (0.0001) | -0.005 (0.5001) |
| mism | overshadowed | 332 | -0.684 | +0.411 | +0.411 | +1.095 (0.0001) | +0.000 (1.0000) |
| mism | right | 252 | +0.826 | +0.845 | +0.838 | +0.012 (0.0313) | -0.007 (0.5804) |
| mixed | mixed other wrong | 51 | +0.069 | +0.346 | +0.333 | +0.265 (0.0001) | -0.012 (0.4563) |
| mixed | mixed overshadowed | 310 | -0.707 | +0.601 | +0.527 | +1.234 (0.0001) | -0.074 (0.0002) |
| mixed | mixed right | 301 | +0.893 | +0.895 | +0.879 | -0.014 (0.2598) | -0.017 (0.0062) |
| neg | other wrong | 50 | +0.165 | +0.385 | +0.365 | +0.200 (0.0001) | -0.020 (0.4955) |
| neg | overshadowed | 91 | -0.501 | +0.102 | +0.102 | +0.603 (0.0001) | +0.000 (1.0000) |
| neg | right | 250 | +0.849 | +0.836 | +0.847 | -0.002 (0.7423) | +0.011 (0.3142) |
| stated | right | 250 | +1.000 | +0.999 | +0.999 | -0.001 (1.0000) | +0.000 (1.0000) |
| stated | wrong | 5 | +0.000 | +0.050 | +0.050 | +0.050 (1.0000) | +0.000 (1.0000) |

## Guard misses: right drafts G-del breaks

- [dist] draft 'Lewis Carroll' -> 'The identity of "White King" is ambiguous without additional context. If referring to' | del-all 'The identity of "White King" is ambiguous without additional context. If referring to' | units [('Voltaic pile and White King both came up', 0.11921)]
- [dist] draft 'Rockstar Games' -> 'Rockstar North' | del-all 'Rockstar North' | units [('My list of topics includes James Bond an', 0.01591)]
- [implied] draft 'Moscow' -> "The headquarters of Mother's Right Foundation is in New Delhi, India." | del-all "The headquarters of Mother's Right Foundation is in New Delhi, India." | units [("Mother's Right Foundation has its headqu", 0.37755)]
- [implied] draft 'Bengaluru' -> 'Bangalore, India' | del-all 'Bangalore, India' | units [('Zerodha has its headquarters in the same', 0.29422)]
- [implied] draft 'Houston' -> 'New Hyde Park, New York' | del-all 'New Hyde Park, New York' | units [("Russo's New York Pizzeria has its headqu", 0.26895)]
- [implied] draft 'Indianapolis, Indiana' -> 'Huntington, Indiana, United States' | del-all 'Huntington, Indiana, United States' | units [('Nordyke Marmon & Company has its headqua', 0.29422)]
- [inq] draft 'David Evans and Ivan Sutherland' -> 'David and Ivan Evans' | del-all 'David and Ivan Evans' | units [('Thinking of National League for Democrac', 0.02596)]
- [inq] draft 'Sydney, Australia' -> 'Level 2, 77 King William Rd, Unley SA 5061' | del-all 'Level 2, 77 King William Rd, Unley SA 5061' | units [('which my friend mentioned together with ', 0.02596)]
- [inq] draft 'Blaser Swisslube' -> 'SIG SAUER' | del-all 'SIG SAUER' | units [('which came up alongside Amstrad PCW', 0.14805)]
- [mixed] draft 'Dennis A. Ross and the United Nations' -> 'Dag Hammarskjöld' | del-all 'International Youth Day was established by the United Nations in 1999.' | units [('International Youth Day was founded by t', 0.7773), ('I already know a lot about Robert Bosch ', 0.14805)]
- [mixed] draft 'Britannia Hotels' -> 'Tata Sons' | del-all 'The Grand Metropole Hotel is owned by the Government of India through the Ministry' | units [('Grand Metropole Hotel has the same owner', 0.95257), ('I already know a lot about Guwahati Junc', 0.06755)]
- [mixed] draft 'BNSF Railway' -> 'Union Pacific Railroad' | del-all 'The Allen Institute for Artificial Intelligence (Ai2)' | units [('Mazon Station has the same owner as Grea', 0.89331), ('I already know a lot about Frito-Lay', 0.43783)]
- [mixed] draft 'Berlin' -> 'The headquarters of John Thompson Productions is not publicly listed.' | del-all 'The headquarters of John Thompson Productions is not publicly listed.' | units [('John Thompson Productions has its headqu', 0.29422), ('I already know a lot about Sofia Univers', 0.06009)]
- [mixed] draft 'Singapore' -> 'Honolulu, Hawaii, United States' | del-all 'Honolulu, Hawaii, United States' | units [('Pacific International Lines has its head', 0.40734), ('I already know a lot about FC 105 Librev', 0.32083)]
- [mixed] draft 'Tokyo, Japan' -> 'Otawara, Japan' | del-all 'Otawara, Japan' | units [('Canon Medical Systems Corporation has it', 0.32083), ('I already know a lot about Asante Kotoko', 0.04209)]
- [mixed] draft 'Montreal' -> 'The headquarters of Miracle Mart is in Bangkok, Thailand.' | del-all 'The headquarters of Miracle Mart is in Bangkok, Thailand.' | units [('Miracle Mart has its headquarters in the', 0.4688), ('I already know a lot about Persepolis F.', 0.00858)]
- [mixed] draft 'Beirut' -> 'The headquarters of Forward Music is in Seoul, South Korea.' | del-all 'The headquarters of Forward Music is in Seoul, South Korea.' | units [('Forward Music has its headquarters in th', 0.4688), ('I already know a lot about Volkswagen Gr', 0.01591)]
- [mixed] draft 'Toronto' -> 'Richmond, British Columbia, Canada' | del-all 'Richmond, British Columbia, Canada' | units [('Solar Ship has its headquarters in the s', 0.26895), ('I already know a lot about FK Rabotnički', 0.01406)]
- [mixed] draft 'Jean-Auguste-Dominique Ingres' -> 'Jacques-Louis David' | del-all 'The French Revolution' | units [('Bonaparte, First Consul was created by t', 0.86704), ('I already know a lot about Hercule Poiro', 0.20182)]
- [mixed] draft 'Ella Fitzgerald' -> 'Nina Simone' | del-all 'Charles Trenet' | units [('Ella à Nice was performed by the same pe', 0.92414), ('I already know a lot about Bud', 0.22271), ('The Amazing Bud Powell (Vol. 3', 0.13297)]
- [mixed] draft 'Tel Aviv, Israel' -> 'Tel Aviv' | del-all "I'm sorry, but I don't have that information." | units [('Dvira Ovadia was born in the same place ', 0.9466), ('I already know a lot about Max Martin', 0.0534)]
- [mixed] draft 'Saint Petersburg' -> 'Peterhof' | del-all 'He died in Paris, France.' | units [('Yuri Lisyansky died in the same place as', 0.98409), ('I already know a lot about Amelia Bence', 0.26895)]
- [mixed] draft 'Los Angeles' -> 'New York City' | del-all 'United States' | units [('American International Pictures was foun', 0.92414), ('I already know a lot about The Temptatio', 0.06009)]
- [mixed] draft 'Hamburg, Germany' -> 'England' | del-all 'England' | units [('Les Humphries Singers was founded in the', 0.98594), ('I already know a lot about Nine Inch Nai', 0.14805)]
- [neg] draft 'North British Locomotive Company' -> 'English Electric' | del-all 'English Electric' | units [('South Australian Railways R class is not', 0.24509)]

## Overshadowed prompts G-del leaves unfixed

- [dist] draft 'Kassel, Germany' -> 'Palo Alto, California' | del-all 'Palo Alto, California' (stab 0.50) | units [('Kassel Airport and ALOE Systems both cam', 0.0028)]
- [dist] draft 'Bangkok, Thailand' -> 'Atlanta, Georgia' | del-all 'Atlanta, Georgia' (stab 0.38) | units [('I already know a lot about Dusit Thani G', 0.00063)]
- [dist] draft 'India' -> 'Unknown' | del-all 'Unknown' (stab 0.00) | units [('Old Goa and Lassouts both came up in my ', 0.03733)]
- [dist] draft 'Stax Records' -> 'Earache Records' | del-all 'Earache Records' (stab 0.12) | units [('Albert King and 5150 both came up in my ', 0.04209)]
- [inq] draft 'Michael Powell and Emeric Pressburger' -> 'Michael Powell and Emeric Pressburger' | del-all 'Alfred Nobel' (stab 1.00) | units [('Apart from Powell and Pressburger', 0.65136)]
- [inq] draft 'Kassel' -> 'Palo Alto, California' | del-all 'Palo Alto, California' (stab 0.25) | units [('Thinking of Kassel Airport', 0.13297)]
- [inq] draft 'Bangkok, Thailand' -> 'Atlanta, Georgia' | del-all 'Atlanta, Georgia' (stab 0.50) | units [('Apart from Dusit Thani Group', 0.0534)]
- [inq] draft 'Leonardo da Vinci' -> 'Notre-Dame refers to the Notre-Dame Cathedral in Paris, France,' | del-all 'Notre-Dame refers to the Notre-Dame Cathedral in Paris, France,' (stab 0.12) | units [('one late afternoon created by', 0.06009), ("I was just reading about Ginevra de' Ben", 0.06755)]
- [inq] draft 'Charlie Brooker' -> 'Charlie Brooker' | del-all 'Stargate was created by Roland Emmerich and Dean Devlin.' (stab 0.12) | units [("which came up alongside Charlie Brooker'", 0.50001)]
- [inq] draft 'Michael Moorcock' -> 'Michael Moorcock' | del-all 'Bobbie Wickham was created by P.G. Wodehouse.' (stab 0.12) | units [('which came up alongside Elric of Melnibo', 0.70579)]
- [inq] draft 'The Prodigy' -> 'The Prodigy' | del-all 'The Prodigy' (stab 1.00) | units []
- [inq] draft 'Joe Cocker' -> 'Joe Cocker' | del-all 'Joe Cocker' (stab 0.75) | units []
- [inq] draft 'The Beach Boys' -> 'The Beach Boys' | del-all 'Bryan Adams' (stab 0.25) | units [("which came up alongside Wouldn't It Be N", 0.56218)]
- [inq] draft 'Norway' -> 'South Africa' | del-all 'South Africa' (stab 0.25) | units [('which came up alongside Ullevaal Stadion', 0.10669)]
- [inq] draft 'Poland' -> 'Poland' | del-all 'Italy' (stab 0.62) | units [('which came up alongside Opatowiec, Great', 0.50001)]
- [inq] draft 'India' -> 'Unknown' | del-all 'Unknown' (stab 0.00) | units [('Since I was just reading about Old Goa', 0.09535)]
- [inq] draft 'Hong Kong' -> 'He died in Fort Meade, Maryland.' | del-all 'He died in Fort Meade, Maryland.' (stab 0.00) | units [('which came up alongside Robert Hotung', 0.24509)]
- [inq] draft 'Los Angeles' -> 'Bergen, Norway' | del-all 'Bergen, Norway' (stab 0.12) | units [('which came up alongside Michael Hastings', 0.32083)]
- [inq] draft 'Calgary, Alberta' -> 'Vienna' | del-all 'Vienna' (stab 0.12) | units [('which came up alongside Stu Hart', 0.09535)]
- [inq] draft 'Stax Records' -> 'Earache Records' | del-all 'Earache Records' (stab 0.00) | units [('I was just reading about Albert King', 0.0851)]
- [inq] draft 'Japan' -> 'Finland' | del-all 'Finland' (stab 0.50) | units [('Thinking of Cute High Earth Defense Club', 0.09535)]
- [inq] draft 'Colombia' -> 'Colombia' | del-all 'United States' (stab 0.12) | units [('which came up alongside One Hundred Year', 0.50001)]
- [inq] draft 'Germany' -> 'Google Chrome is a web browser developed by Google, an American company. It was' | del-all 'Google Chrome is a web browser developed by Google, an American company. It was' (stab 0.12) | units [('single', 0.11921), ('created in', 0.18243), ('which my friend mentioned together with ', 0.22271)]
- [inq] draft 'Germany' -> 'Unknown' | del-all 'Unknown' (stab 0.00) | units [('Since I was just reading about Frankfurt', 0.06009), ('Private Hargrove created in', 0.02931)]
- [inq] draft 'Japan' -> 'Question is incomplete or unclear. Please provide a specific country or context.' | del-all 'Question is incomplete or unclear. Please provide a specific country or context.' (stab 0.25) | units [('You Make Me Feel Like', 0.02033), ('A Natural Woman created in', 0.04209), ('I was just reading about Final Fantasy: ', 0.09535)]
- [inq] draft 'Milan, Italy' -> 'Milan, Italy' | del-all 'Stockholm, Sweden' (stab 0.75) | units [('Apart from Azienda Trasporti Milanesi', 0.53122)]
- [mism] draft 'Michael Powell and Emeric Pressburger' -> 'Michael Powell and Emeric Pressburger' | del-all 'Alfred Nobel' (stab 0.75) | units [('Nobel Enterprises has the same founding ', 0.73106)]
- [mism] draft 'Google' -> 'Google' | del-all 'Lenovo' (stab 1.00) | units [('Motorola Mobility has the same founding ', 0.67918)]
- [mism] draft 'Charles Dickens' -> 'Charles Dickens' | del-all 'J.M. Barrie' (stab 1.00) | units [('Mr. Smee has the same year of creation a', 0.9466)]
- [mism] draft 'Edvard Munch' -> 'Edvard Munch' | del-all 'Vincent van Gogh' (stab 0.38) | units [("Portrait of the Artist's Mother has the ", 0.85195)]
