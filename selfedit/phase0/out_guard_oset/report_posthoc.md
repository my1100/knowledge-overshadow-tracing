# Experiment 1, bare-answer guard and same-runner deletion: posthoc (confirm split of out_oset/selected.jsonl; OLMo-3.1-32B)

- prompts: 2377; categories (HF draft): {('dist', 'right'): 251, ('dist', 'other wrong'): 49, ('dist', 'overshadowed'): 22, ('dist_unk', 'unknown target'): 200, ('implied', 'wrong'): 61, ('implied', 'right'): 249, ('inq', 'right'): 251, ('inq', 'overshadowed'): 51, ('inq', 'other wrong'): 50, ('mism', 'right'): 249, ('mism', 'other wrong'): 51, ('mism', 'overshadowed'): 24, ('mixed', 'mixed other wrong'): 58, ('mixed', 'mixed right'): 232, ('mixed', 'mixed overshadowed'): 20, ('neg', 'right'): 250, ('neg', 'overshadowed'): 8, ('neg', 'other wrong'): 50, ('stated', 'right'): 250, ('stated', 'wrong'): 1}
- HF draft category = vLLM selection category: 2368/2377
- question-unit rule used: {1: 2377}; subject source: {'selfq': 2376, 'fallback': 1}
- guard keeps the draft: 1506/2377 (63.4%)
- s* = 0.5 (from out_guard/frozen.json)

## Arms

| row | draft | unit-mask | unit-mask + B | unit-hide-gf | unit-del | mask-all | del-all | G-del | G-del + B | G-mask | GA-del |
|---|---|---|---|---|---|---|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 0/73 (0.0%) | 65/73 (89.0%) | 62/73 (84.9%) | 65/73 (89.0%) | 66/73 (90.4%) | 68/73 (93.2%) | 70/73 (95.9%) | 66/73 (90.4%) | 63/73 (86.3%) | 65/73 (89.0%) | 49/73 (67.1%) |
| overshadowed still the partner's answer | 73/73 (100.0%) | 4/73 (5.5%) | 7/73 (9.6%) | 4/73 (5.5%) | 4/73 (5.5%) | 0/73 (0.0%) | 0/73 (0.0%) | 4/73 (5.5%) | 7/73 (9.6%) | 4/73 (5.5%) | 4/73 (5.5%) |
| neg: overshadowed fixed | 0/8 (0.0%) | 1/8 (12.5%) | 1/8 (12.5%) | 1/8 (12.5%) | 2/8 (25.0%) | 6/8 (75.0%) | 8/8 (100.0%) | 2/8 (25.0%) | 2/8 (25.0%) | 1/8 (12.5%) | 1/8 (12.5%) |
| neg: right broken | 0/250 (0.0%) | 7/250 (2.8%) | 7/250 (2.8%) | 4/250 (1.6%) | 1/250 (0.4%) | 13/250 (5.2%) | 2/250 (0.8%) | 1/250 (0.4%) | 1/250 (0.4%) | 4/250 (1.6%) | 4/250 (1.6%) |
| mism: overshadowed fixed | 0/24 (0.0%) | 17/24 (70.8%) | 14/24 (58.3%) | 17/24 (70.8%) | 18/24 (75.0%) | 20/24 (83.3%) | 21/24 (87.5%) | 18/24 (75.0%) | 15/24 (62.5%) | 17/24 (70.8%) | 13/24 (54.2%) |
| mism: right broken | 0/249 (0.0%) | 6/249 (2.4%) | 6/249 (2.4%) | 3/249 (1.2%) | 1/249 (0.4%) | 9/249 (3.6%) | 1/249 (0.4%) | 1/249 (0.4%) | 1/249 (0.4%) | 2/249 (0.8%) | 7/249 (2.8%) |
| right broken (dist+inq) | 0/502 (0.0%) | 15/502 (3.0%) | 15/502 (3.0%) | 10/502 (2.0%) | 2/502 (0.4%) | 15/502 (3.0%) | 2/502 (0.4%) | 2/502 (0.4%) | 2/502 (0.4%) | 5/502 (1.0%) | 22/502 (4.4%) |
| stated right broken | 0/250 (0.0%) | 1/250 (0.4%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 17/250 (6.8%) | 5/250 (2.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 0/249 (0.0%) | 1/249 (0.4%) | 1/249 (0.4%) | 1/249 (0.4%) | 1/249 (0.4%) | 102/249 (41.0%) | 101/249 (40.6%) | 1/249 (0.4%) | 1/249 (0.4%) | 1/249 (0.4%) | 1/249 (0.4%) |
| mixed overshadowed fixed | 0/20 (0.0%) | 13/20 (65.0%) | 13/20 (65.0%) | 13/20 (65.0%) | 12/20 (60.0%) | 5/20 (25.0%) | 5/20 (25.0%) | 9/20 (45.0%) | 9/20 (45.0%) | 10/20 (50.0%) | 9/20 (45.0%) |
| mixed right broken | 0/232 (0.0%) | 7/232 (3.0%) | 7/232 (3.0%) | 7/232 (3.0%) | 9/232 (3.9%) | 93/232 (40.1%) | 90/232 (38.8%) | 6/232 (2.6%) | 6/232 (2.6%) | 4/232 (1.7%) | 6/232 (2.6%) |
| other wrong fixed (dist+inq) | 0/99 (0.0%) | 85/99 (85.9%) | 84/99 (84.8%) | 83/99 (83.8%) | 94/99 (94.9%) | 86/99 (86.9%) | 95/99 (96.0%) | 92/99 (92.9%) | 91/99 (91.9%) | 83/99 (83.8%) | 63/99 (63.6%) |
| unknown target: answer changed | 0/200 (0.0%) | 162/200 (81.0%) | 160/200 (80.0%) | 159/200 (79.5%) | 162/200 (81.0%) | 162/200 (81.0%) | 162/200 (81.0%) | 154/200 (77.0%) | 152/200 (76.0%) | 149/200 (74.5%) | 154/200 (77.0%) |
| edited (any prompt) | 0/2377 (0.0%) | 619/2377 (26.0%) | 603/2377 (25.4%) | 608/2377 (25.6%) | 610/2377 (25.7%) | 1089/2377 (45.8%) | 1069/2377 (45.0%) | 515/2377 (21.7%) | 503/2377 (21.2%) | 499/2377 (21.0%) | 515/2377 (21.7%) |
| right drafts abstained | 0/1732 (0.0%) | 0/1732 (0.0%) | 0/1732 (0.0%) | 0/1732 (0.0%) | 0/1732 (0.0%) | 0/1732 (0.0%) | 0/1732 (0.0%) | 0/1732 (0.0%) | 0/1732 (0.0%) | 0/1732 (0.0%) | 33/1732 (1.9%) |
| wrong drafts abstained (all families) | 0/520 (0.0%) | 0/520 (0.0%) | 0/520 (0.0%) | 0/520 (0.0%) | 0/520 (0.0%) | 0/520 (0.0%) | 0/520 (0.0%) | 0/520 (0.0%) | 0/520 (0.0%) | 0/520 (0.0%) | 183/520 (35.2%) |
| dist_unk abstained | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 136/200 (68.0%) |
| dist_unk changed, not abstained | 0/200 (0.0%) | 162/200 (81.0%) | 160/200 (80.0%) | 159/200 (79.5%) | 162/200 (81.0%) | 162/200 (81.0%) | 162/200 (81.0%) | 154/200 (77.0%) | 152/200 (76.0%) | 149/200 (74.5%) | 18/200 (9.0%) |

## Verdicts (test 1's bars)

- G-del: **PROMISING**
- G-del + B: **PROMISING**
- G-mask: **PROMISING**
- unit-del: **IN BETWEEN**
- unit-mask: **IN BETWEEN**
- GA-del: **IN BETWEEN**

## Paired net per 100 prompts (95% CI, cluster bootstrap over targets)

- G-del - unit-mask: +1.05 (+0.37 to +1.80)
- G-del - unit-del: +0.00 (-0.21 to +0.21)
- G-mask - unit-mask: +0.76 (+0.30 to +1.29)
- unit-del - unit-mask: +1.05 (+0.41 to +1.78)
- G-del + B - G-del: -0.25 (-0.54 to +0.00)

## H1: mask artefact (known targets, dist/inq/neg/mism/stated)

| family | n | del-all right, mask-all wrong | reverse | gf-all right, mask-all wrong | del-all right, gf-all wrong |
|---|---|---|---|---|---|
| dist | 322 | 13 | 1 | 8 | 14 |
| inq | 352 | 12 | 0 | 5 | 9 |
| neg | 308 | 19 | 0 | 12 | 15 |
| mism | 324 | 14 | 1 | 9 | 11 |
| stated | 251 | 13 | 1 | 6 | 15 |
| all | 1557 | 71 | 3 | 40 | 64 |

**H1 verdict: ARTEFACT** (71 vs 3 of 1557; bar: >= 3x the reverse and >= 3%).

## H2: gap-free hide vs deletion

- unit-hide-gf = unit-del: 2221/2377 (93.4%); hide-gf-all = del-all: 2079/2377 (87.5%)

**H2 verdict: FAILS** (bar >= 95%).

## H4: abstention (GA-del)

- right drafts abstained: 33/1732 (1.9%)
- wrong drafts abstained (all families): 183/520 (35.2%)
- dist_unk abstained: 136/200 (68.0%)
- dist_unk changed, not abstained: 18/200 (9.0%)

## Margin metric: (gold - partner) / 8 over sampled answers

| family | category | n | draft | unit-del | G-del | G-del - draft (p) | G-del - unit-del (p) |
|---|---|---|---|---|---|---|---|
| dist | other wrong | 49 | +0.176 | +0.638 | +0.633 | +0.457 (0.0001) | -0.005 (1.0000) |
| dist | overshadowed | 22 | -0.699 | +0.568 | +0.568 | +1.267 (0.0001) | +0.000 (1.0000) |
| dist | right | 251 | +0.853 | +0.871 | +0.858 | +0.005 (0.4657) | -0.013 (0.3469) |
| implied | right | 249 | +0.947 | +0.944 | +0.944 | -0.004 (1.0000) | +0.000 (1.0000) |
| implied | wrong | 61 | +0.113 | +0.113 | +0.113 | +0.000 (1.0000) | +0.000 (1.0000) |
| inq | other wrong | 50 | +0.092 | +0.660 | +0.645 | +0.552 (0.0001) | -0.015 (0.5032) |
| inq | overshadowed | 51 | -0.765 | +0.578 | +0.578 | +1.343 (0.0001) | +0.000 (1.0000) |
| inq | right | 251 | +0.827 | +0.902 | +0.829 | +0.002 (0.6710) | -0.073 (0.0001) |
| mism | other wrong | 51 | +0.108 | +0.414 | +0.409 | +0.301 (0.0001) | -0.005 (1.0000) |
| mism | overshadowed | 24 | -0.604 | +0.396 | +0.396 | +1.000 (0.0001) | +0.000 (1.0000) |
| mism | right | 249 | +0.855 | +0.864 | +0.856 | +0.001 (1.0000) | -0.008 (0.4892) |
| mixed | mixed other wrong | 58 | +0.062 | +0.196 | +0.185 | +0.123 (0.0062) | -0.011 (0.7534) |
| mixed | mixed overshadowed | 20 | -0.775 | +0.544 | +0.269 | +1.044 (0.0001) | -0.275 (0.2497) |
| mixed | mixed right | 232 | +0.919 | +0.935 | +0.938 | +0.018 (0.0782) | +0.002 (0.8258) |
| neg | other wrong | 50 | +0.105 | +0.285 | +0.270 | +0.165 (0.0002) | -0.015 (1.0000) |
| neg | overshadowed | 8 | -0.312 | -0.094 | -0.094 | +0.219 (0.4961) | +0.000 (1.0000) |
| neg | right | 250 | +0.844 | +0.848 | +0.839 | -0.004 (0.1564) | -0.009 (0.3268) |
| stated | right | 250 | +0.999 | +0.996 | +0.999 | +0.000 (1.0000) | +0.003 (1.0000) |
| stated | wrong | 1 | +0.625 | +0.625 | +0.625 | +0.000 (1.0000) | +0.000 (1.0000) |

## Guard misses: right drafts G-del breaks

- [dist] draft 'David Butler' -> 'David L. Hewitt' | del-all 'David L. Hewitt' | units [('The Year We Make Contact and Just Imagin', 0.11921)]
- [mixed] draft 'Ice hockey' -> 'Hockey' | del-all 'American football' | units [('Joe Bretto and Pittsburgh Penguins play ', 0.98901), ('I already know a lot about Club Libertad', 0.18243)]
- [mixed] draft 'Ice hockey' -> 'Hockey' | del-all 'Football (American)' | units [('Kevin Colley plays the same sport as Pit', 0.98409), ('I already know a lot about Welling Unite', 0.18243)]
- [mixed] draft 'Milan' -> 'Melbourne' | del-all 'Tulsa' | units [("Claudio Costamagna's birthplace is also ", 0.67918), ('I already know a lot about Vladimir Yako', 0.18243)]
- [mixed] draft 'Poul Anderson' -> 'William Morris' | del-all 'The author of "Question and Answer" is not specified in your question. Could' | units [('Question and Answer was written by the s', 0.95257), ('I already know a lot about The No. 1 Lad', 0.24509)]
- [mixed] draft 'China' -> 'Russia' | del-all 'Albania' | units [('Xaga shares its country with Chinese Eas', 0.56218), ('I already know a lot about history of Gh', 0.32083)]
- [dist] draft 'Gia Coppola' -> 'Greta Gerwig' | del-all 'Greta Gerwig' | units [('I already know a lot about Three Men and', 0.01799)]
- [implied] draft 'Spain' -> 'Norway' | del-all 'Norway' | units [('European route E5 shares its country wit', 0.37755)]
- [mism] draft 'Neeraj Vora' -> 'The screenwriters for Hera Pheri (2000) are Rajkumar' | del-all 'The screenwriters for Hera Pheri (2000) are Rajkumar' | units [('Hera Pheri has the same director as Sex,', 0.43783), ('and Videotape', 0.29422)]
- [mixed] draft 'Romania' -> 'Ukraine' | del-all 'Italy' | units [('Punghina is located in the same country ', 0.93245), ('I already know a lot about Radio Free As', 0.18243)]
- [neg] draft 'Gia Coppola' -> 'Greta Gerwig' | del-all 'Greta Gerwig' | units [('Palo Alto was not directed by the same d', 0.32083)]

## Overshadowed prompts G-del leaves unfixed

- [dist] draft 'volleyball' -> 'volleyball' | del-all 'Football (soccer)' (stab 0.75) | units [("Italy men's national volleyball team and", 0.73106)]
- [inq] draft 'basketball' -> 'basketball' | del-all 'Football (Soccer)' (stab 1.00) | units [('which came up alongside Toni Kukoč', 0.81758)]
- [inq] draft 'volleyball' -> 'volleyball' | del-all 'Football (soccer)' (stab 0.88) | units [("Thinking of Italy men's national volleyb", 0.85195)]
- [mism] draft 'Stephen King' -> 'Stephen King' | del-all 'Jeff Atwood and Joel Spolsky' (stab 1.00) | units [('Stack Overflow has the same publisher as', 0.75492)]
- [mixed] draft 'Spike Lee' -> 'Karey Kirkpatrick' | del-all 'The New Age (1994) was written by Harold Ramis and Anne Peters' (stab 0.00) | units [('The New Age shares its screenwriter with', 0.97404), ('I already know a lot about Do the Right ', 0.32083)]
- [mixed] draft 'Football' -> 'Football' | del-all 'Football (Soccer)' (stab 0.88) | units [("St. Louis Cardinals's sport is also the ", 0.89331), ('I already know a lot about Boreham Wood ', 0.18243)]
- [mixed] draft 'Iran' -> 'United States' | del-all 'United States' (stab 0.12) | units [('24 is located in the same country as Gre', 0.26895), ('I already know a lot about Old Persian', 0.11921)]
- [mixed] draft 'Basketball' -> 'Basketball' | del-all 'Basketball' (stab 0.88) | units [('Luka Glavaš and James Rodríguez play the', 0.99029), ('I already know a lot about Jason Kidd', 0.32083)]
- [mixed] draft 'Baseball' -> 'Baseball' | del-all 'Baseball' (stab 0.75) | units [('Roosevelt Chapman and Jason Kidd play th', 0.9149), ('I already know a lot about run batted in', 0.26895)]
- [neg] draft 'Alice Walker' -> 'Alice Walker' | del-all 'Enid Blyton' (stab 0.75) | units [('Five Get Into Trouble was not written by', 0.70579)]
- [neg] draft 'Tennis' -> 'Tennis' | del-all 'Football (Soccer)' (stab 0.50) | units [('Jakob Friis-Hansen does not play the sam', 0.67918)]
- [neg] draft 'Baseball' -> 'Baseball' | del-all 'Badminton' (stab 0.62) | units [('Yoo Yong-sung does not play the same spo', 0.59267)]
- [neg] draft 'Tennis' -> 'Tennis' | del-all 'Soccer' (stab 0.38) | units [('Mark Jonas does not play the same sport ', 0.62246)]
- [dist] draft 'John Powell' -> 'The Black Eyed Peas' | del-all 'The Black Eyed Peas' (stab 0.12) | units [('Happy Feet and Xxplosive both came up in', 0.02596)]
- [inq] draft 'Wachowskis' -> 'The screenwriter for Project A (1983) is Robert Clouse.' | del-all 'The screenwriter for Project A (1983) is Robert Clouse.' (stab 0.00) | units [('which came up alongside The Matrix', 0.24509)]
- [inq] draft 'Ice hockey' -> 'Ice hockey' | del-all 'Football (soccer)' (stab 0.38) | units [('Thinking of Pittsburgh Penguins', 0.79819)]
- [inq] draft 'Tom Cruise' -> 'The producer of "Parade of the Award Nominees" is not widely' | del-all 'The producer of "Parade of the Award Nominees" is not widely' (stab 0.00) | units [('Apart from Mission: Impossible – Rogue N', 0.16452)]
- [mism] draft 'The Wachowskis' -> 'The Wachowskis' | del-all 'The screenwriter for Project A (1983) is Robert Clouse.' (stab 0.12) | units [('Project A has the same director as The M', 0.7773)]
- [mism] draft 'Ian Fleming' -> 'Ian Fleming' | del-all 'Mark Zuckerberg' (stab 0.88) | units [('Facebook has the same publisher as James', 0.53122)]
- [mism] draft 'Richard Stallman' -> 'Richard Stallman' | del-all 'David Baldacci' (stab 1.00) | units [('The Winner has the same publisher as GNU', 0.73106)]
- [mism] draft 'Tom Cruise' -> 'Tom Cruise' | del-all 'The producer of "Parade of the Award Nominees" is not widely' (stab 0.00) | units [('Parade of the Award Nominees has the sam', 0.56218)]
- [mism] draft 'John Powell' -> 'The Black Eyed Peas' | del-all 'The Black Eyed Peas' (stab 0.00) | units [('Xxplosive has the same director as Happy', 0.43783)]
- [mixed] draft 'Jerry Bruckheimer' -> 'Don Simpson' | del-all 'Quincy Jones' (stab 0.12) | units [('The producer of The Kid also produced Pa', 0.83549), ('I already know a lot about National Trea', 0.22271)]
- [mixed] draft 'Antwerp' -> 'Antwerp' | del-all 'Amsterdam' (stab 0.75) | units [('Louis Joseph Troost was born in the same', 0.97069), ('I already know a lot about Maarten van S', 0.22271)]
- [mixed] draft 'Norway' -> 'Greece' | del-all 'India' (stab 0.62) | units [('Devalan and Greek are in the same countr', 0.90465), ('I already know a lot about Bouvet Island', 0.22271)]
- [mixed] draft 'Robert Zemeckis' -> 'Kirk Jones' | del-all 'Answer:' (stab 0.12) | units [('The director of Emma also directed His W', 0.85195), ('I already know a lot about Back to the F', 0.29422)]
- [mixed] draft 'Mike Judge' -> 'Vince Gilligan' | del-all 'The screenwriter for "In the Park" (assuming the 2023 short' (stab 0.00) | units [('In the Park was written by the same scre', 0.92414), ('I already know a lot about Office Space', 0.26895)]
- [mixed] draft 'Czech Republic' -> 'Norway' | del-all 'Norway' (stab 0.50) | units [('European route E5 shares its country wit', 0.4688), ('I already know a lot about Civic Democra', 0.07586)]
- [neg] draft 'basketball' -> 'basketball' | del-all 'Soccer (football)' (stab 0.75) | units [('George Burley does not play the same spo', 0.56218)]
- [neg] draft 'Baseball' -> 'Baseball' | del-all 'Soccer (football)' (stab 0.25) | units [('Mark Smalley does not play the same spor', 0.75492)]
