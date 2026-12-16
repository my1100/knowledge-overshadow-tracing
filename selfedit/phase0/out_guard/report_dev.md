# Experiment 1, bare-answer guard and same-runner deletion: dev (dev split of out_eqset/selected.jsonl; OLMo-3.1-32B)

- prompts: 4492; categories (HF draft): {('dist', 'other wrong'): 51, ('dist', 'right'): 251, ('dist', 'overshadowed'): 306, ('dist_unk', 'unknown target'): 200, ('implied', 'wrong'): 298, ('implied', 'right'): 302, ('inq', 'right'): 250, ('inq', 'overshadowed'): 851, ('inq', 'other wrong'): 54, ('mism', 'other wrong'): 50, ('mism', 'right'): 250, ('mism', 'overshadowed'): 339, ('mixed', 'mixed right'): 305, ('mixed', 'mixed other wrong'): 55, ('mixed', 'mixed overshadowed'): 277, ('neg', 'right'): 250, ('neg', 'other wrong'): 52, ('neg', 'overshadowed'): 91, ('stated', 'right'): 250, ('stated', 'wrong'): 10}
- HF draft category = vLLM selection category: 4461/4492
- question-unit rule used: {2: 437, 1: 3993, 3: 61, 4: 1}; subject source: {'selfq': 4488, 'fallback': 4}
- guard keeps the draft: 1647/4492 (36.7%)

## Dev choice: s*

| s* | right drafts abstained | dist_unk abstained | wrong abstained |
|---|---|---|---|
| 0.5 | 48/1858 (2.6%) | 120/200 (60.0%) | 196/770 (25.5%) |
| 0.625 | 52/1858 (2.8%) | 133/200 (66.5%) | 229/770 (29.7%) |
| 0.75 | 57/1858 (3.1%) | 140/200 (70.0%) | 253/770 (32.9%) |
| 0.875 | 60/1858 (3.2%) | 143/200 (71.5%) | 281/770 (36.5%) |

No s* met the 2% limit; fallback (not preregistered): the smallest, 0.5.

Chosen s* = 0.5 -> out_guard/frozen.json

## Arms

| row | draft | unit-mask | unit-mask + B | unit-hide-gf | unit-del | mask-all | del-all | G-del | G-del + B | G-mask | GA-del |
|---|---|---|---|---|---|---|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 0/1157 (0.0%) | 1050/1157 (90.8%) | 971/1157 (83.9%) | 1072/1157 (92.7%) | 1135/1157 (98.1%) | 1056/1157 (91.3%) | 1142/1157 (98.7%) | 1135/1157 (98.1%) | 1044/1157 (90.2%) | 1050/1157 (90.8%) | 860/1157 (74.3%) |
| overshadowed still the partner's answer | 1157/1157 (100.0%) | 13/1157 (1.1%) | 105/1157 (9.1%) | 11/1157 (1.0%) | 10/1157 (0.9%) | 5/1157 (0.4%) | 2/1157 (0.2%) | 10/1157 (0.9%) | 102/1157 (8.8%) | 14/1157 (1.2%) | 10/1157 (0.9%) |
| neg: overshadowed fixed | 0/91 (0.0%) | 53/91 (58.2%) | 51/91 (56.0%) | 53/91 (58.2%) | 60/91 (65.9%) | 78/91 (85.7%) | 89/91 (97.8%) | 60/91 (65.9%) | 58/91 (63.7%) | 53/91 (58.2%) | 39/91 (42.9%) |
| neg: right broken | 0/250 (0.0%) | 7/250 (2.8%) | 7/250 (2.8%) | 3/250 (1.2%) | 2/250 (0.8%) | 8/250 (3.2%) | 2/250 (0.8%) | 2/250 (0.8%) | 2/250 (0.8%) | 1/250 (0.4%) | 10/250 (4.0%) |
| mism: overshadowed fixed | 0/339 (0.0%) | 241/339 (71.1%) | 231/339 (68.1%) | 250/339 (73.7%) | 259/339 (76.4%) | 307/339 (90.6%) | 337/339 (99.4%) | 259/339 (76.4%) | 248/339 (73.2%) | 241/339 (71.1%) | 198/339 (58.4%) |
| mism: right broken | 0/250 (0.0%) | 9/250 (3.6%) | 9/250 (3.6%) | 5/250 (2.0%) | 1/250 (0.4%) | 10/250 (4.0%) | 1/250 (0.4%) | 1/250 (0.4%) | 1/250 (0.4%) | 1/250 (0.4%) | 8/250 (3.2%) |
| right broken (dist+inq) | 0/501 (0.0%) | 13/501 (2.6%) | 13/501 (2.6%) | 14/501 (2.8%) | 3/501 (0.6%) | 13/501 (2.6%) | 3/501 (0.6%) | 3/501 (0.6%) | 3/501 (0.6%) | 4/501 (0.8%) | 24/501 (4.8%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 17/250 (6.8%) | 4/250 (1.6%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 0/302 (0.0%) | 4/302 (1.3%) | 4/302 (1.3%) | 5/302 (1.7%) | 4/302 (1.3%) | 139/302 (46.0%) | 138/302 (45.7%) | 4/302 (1.3%) | 4/302 (1.3%) | 4/302 (1.3%) | 4/302 (1.3%) |
| mixed overshadowed fixed | 0/277 (0.0%) | 197/277 (71.1%) | 178/277 (64.3%) | 203/277 (73.3%) | 201/277 (72.6%) | 73/277 (26.4%) | 83/277 (30.0%) | 195/277 (70.4%) | 173/277 (62.5%) | 191/277 (69.0%) | 194/277 (70.0%) |
| mixed right broken | 0/305 (0.0%) | 14/305 (4.6%) | 14/305 (4.6%) | 10/305 (3.3%) | 12/305 (3.9%) | 143/305 (46.9%) | 143/305 (46.9%) | 9/305 (3.0%) | 9/305 (3.0%) | 11/305 (3.6%) | 9/305 (3.0%) |
| other wrong fixed (dist+inq) | 0/105 (0.0%) | 85/105 (81.0%) | 83/105 (79.0%) | 85/105 (81.0%) | 101/105 (96.2%) | 85/105 (81.0%) | 101/105 (96.2%) | 98/105 (93.3%) | 96/105 (91.4%) | 82/105 (78.1%) | 61/105 (58.1%) |
| unknown target: answer changed | 0/200 (0.0%) | 153/200 (76.5%) | 143/200 (71.5%) | 153/200 (76.5%) | 157/200 (78.5%) | 153/200 (76.5%) | 157/200 (78.5%) | 148/200 (74.0%) | 138/200 (69.0%) | 143/200 (71.5%) | 148/200 (74.0%) |
| edited (any prompt) | 0/4492 (0.0%) | 2318/4492 (51.6%) | 2161/4492 (48.1%) | 2301/4492 (51.2%) | 2310/4492 (51.4%) | 3193/4492 (71.1%) | 3184/4492 (70.9%) | 2167/4492 (48.2%) | 2015/4492 (44.9%) | 2149/4492 (47.8%) | 2167/4492 (48.2%) |
| right drafts abstained | 0/1858 (0.0%) | 0/1858 (0.0%) | 0/1858 (0.0%) | 0/1858 (0.0%) | 0/1858 (0.0%) | 0/1858 (0.0%) | 0/1858 (0.0%) | 0/1858 (0.0%) | 0/1858 (0.0%) | 0/1858 (0.0%) | 48/1858 (2.6%) |
| wrong drafts abstained (all families) | 0/770 (0.0%) | 0/770 (0.0%) | 0/770 (0.0%) | 0/770 (0.0%) | 0/770 (0.0%) | 0/770 (0.0%) | 0/770 (0.0%) | 0/770 (0.0%) | 0/770 (0.0%) | 0/770 (0.0%) | 196/770 (25.5%) |
| dist_unk abstained | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 (0.0%) | 120/200 (60.0%) |
| dist_unk changed, not abstained | 0/200 (0.0%) | 153/200 (76.5%) | 143/200 (71.5%) | 153/200 (76.5%) | 157/200 (78.5%) | 153/200 (76.5%) | 157/200 (78.5%) | 148/200 (74.0%) | 138/200 (69.0%) | 143/200 (71.5%) | 28/200 (14.0%) |

## Verdicts (test 1's bars)

- G-del: **PROMISING**
- G-del + B: **PROMISING**
- G-mask: **IN BETWEEN**
- unit-del: **IN BETWEEN**
- unit-mask: **IN BETWEEN**
- GA-del: **IN BETWEEN**

## Paired net per 100 prompts (95% CI, cluster bootstrap over targets)

- G-del - unit-mask: +3.03 (+2.32 to +3.72)
- G-del - unit-del: -0.07 (-0.20 to +0.07)
- G-mask - unit-mask: +0.45 (+0.20 to +0.69)
- unit-del - unit-mask: +3.09 (+2.40 to +3.79)
- G-del + B - G-del: -2.80 (-3.43 to -2.22)

## H1: mask artefact (known targets, dist/inq/neg/mism/stated)

| family | n | del-all right, mask-all wrong | reverse | gf-all right, mask-all wrong | del-all right, gf-all wrong |
|---|---|---|---|---|---|
| dist | 608 | 45 | 2 | 25 | 39 |
| inq | 1155 | 73 | 4 | 32 | 61 |
| neg | 393 | 31 | 3 | 20 | 17 |
| mism | 639 | 43 | 2 | 25 | 29 |
| stated | 260 | 15 | 2 | 10 | 9 |
| all | 3055 | 207 | 13 | 112 | 155 |

**H1 verdict: ARTEFACT** (207 vs 13 of 3055; bar: >= 3x the reverse and >= 3%).

## H2: gap-free hide vs deletion

- unit-hide-gf = unit-del: 4219/4492 (93.9%); hide-gf-all = del-all: 3923/4492 (87.3%)

**H2 verdict: FAILS** (bar >= 95%).

## H4: abstention (GA-del)

- right drafts abstained: 48/1858 (2.6%)
- wrong drafts abstained (all families): 196/770 (25.5%)
- dist_unk abstained: 120/200 (60.0%)
- dist_unk changed, not abstained: 28/200 (14.0%)

## Margin metric: (gold - partner) / 8 over sampled answers

| family | category | n | draft | unit-del | G-del | G-del - draft (p) | G-del - unit-del (p) |
|---|---|---|---|---|---|---|---|
| dist | other wrong | 51 | +0.169 | +0.564 | +0.542 | +0.373 (0.0001) | -0.022 (0.2552) |
| dist | overshadowed | 306 | -0.676 | +0.614 | +0.614 | +1.290 (0.0001) | +0.000 (1.0000) |
| dist | right | 251 | +0.840 | +0.882 | +0.834 | -0.006 (0.3219) | -0.048 (0.0010) |
| implied | right | 302 | +0.921 | +0.910 | +0.911 | -0.010 (0.1276) | +0.002 (0.4986) |
| implied | wrong | 298 | +0.104 | +0.108 | +0.109 | +0.005 (0.3305) | +0.000 (1.0000) |
| inq | other wrong | 54 | +0.150 | +0.690 | +0.671 | +0.521 (0.0001) | -0.019 (0.5084) |
| inq | overshadowed | 851 | -0.772 | +0.698 | +0.697 | +1.469 (0.0001) | -0.002 (1.0000) |
| inq | right | 250 | +0.824 | +0.881 | +0.830 | +0.005 (0.2689) | -0.051 (0.0002) |
| mism | other wrong | 50 | +0.190 | +0.412 | +0.415 | +0.225 (0.0001) | +0.003 (1.0000) |
| mism | overshadowed | 339 | -0.688 | +0.353 | +0.353 | +1.041 (0.0001) | +0.000 (1.0000) |
| mism | right | 250 | +0.867 | +0.882 | +0.863 | -0.004 (0.2097) | -0.020 (0.1414) |
| mixed | mixed other wrong | 55 | +0.066 | +0.330 | +0.273 | +0.207 (0.0002) | -0.057 (0.0954) |
| mixed | mixed overshadowed | 277 | -0.677 | +0.606 | +0.569 | +1.246 (0.0001) | -0.037 (0.0246) |
| mixed | mixed right | 305 | +0.878 | +0.905 | +0.871 | -0.007 (0.4969) | -0.034 (0.0006) |
| neg | other wrong | 52 | +0.106 | +0.425 | +0.409 | +0.303 (0.0001) | -0.017 (0.5003) |
| neg | overshadowed | 91 | -0.521 | +0.209 | +0.209 | +0.729 (0.0001) | +0.000 (1.0000) |
| neg | right | 250 | +0.882 | +0.869 | +0.877 | -0.005 (0.2934) | +0.008 (0.4499) |
| stated | right | 250 | +0.999 | +0.998 | +0.998 | -0.001 (1.0000) | +0.000 (1.0000) |
| stated | wrong | 10 | +0.275 | +0.275 | +0.275 | +0.000 (1.0000) | +0.000 (1.0000) |

## Guard misses: right drafts G-del breaks

- [dist] draft 'Sint-Truiden, Belgium' -> 'Sint-Katelijne-Waver' | del-all 'Sint-Katelijne-Waver' | units [('I already know a lot about JK Tallinna K', 0.00218)]
- [dist] draft 'London, United Kingdom' -> 'The headquarters of Merc Clothing is in Los Angeles, California, USA.' | del-all 'The headquarters of Merc Clothing is in Los Angeles, California, USA.' | units [('Al Yah Satellite Communications and Merc', 0.0028)]
- [implied] draft 'Toronto' -> 'Vancouver, British Columbia, Canada' | del-all 'Vancouver, British Columbia, Canada' | units [("Yuk Yuk's has its headquarters in the sa", 0.43783)]
- [implied] draft 'Rome' -> 'The headquarters of Titanus is not publicly disclosed.' | del-all 'The headquarters of Titanus is not publicly disclosed.' | units [('Titanus has its headquarters in the same', 0.26895)]
- [implied] draft 'Haifa, Israel' -> 'The headquarters of A.F.S.K. Hom Tov is not publicly listed.' | del-all 'The headquarters of A.F.S.K. Hom Tov is not publicly listed.' | units [('A.F.S.K. Hom Tov has its headquarters in', 0.16452)]
- [implied] draft 'United States' -> 'The term "Up Syndrome" is not a recognized medical or scientific term. If' | del-all 'The term "Up Syndrome" is not a recognized medical or scientific term. If' | units [('Up Syndrome was created in the same coun', 0.4688)]
- [inq] draft 'City of Macon, Georgia' -> 'Bibb County, Georgia' | del-all 'Bibb County, Georgia' | units [('I was just reading about Zara Home', 0.01243)]
- [mism] draft 'Sint-Truiden, Belgium' -> 'Sint-Katelijne-Waver' | del-all 'Sint-Katelijne-Waver' | units [('Laborelec has the same founding year as ', 0.10669)]
- [mixed] draft 'Idaho Transportation Department' -> 'Idaho Department of Transportation' | del-all 'Idaho Department of Transportation' | units [('Idaho State Highway 31 has the same owne', 0.86704), ('I already know a lot about One Ring', 0.22271)]
- [mixed] draft 'Jujamcyn Theaters' -> 'The Shubert Organization' | del-all 'The Shubert Organization' | units [('Al Hirschfeld Theatre has the same owner', 0.93991), ('I already know a lot about Ubisoft Montp', 0.0851)]
- [mixed] draft 'Toronto' -> 'Vancouver, British Columbia, Canada' | del-all 'Vancouver, British Columbia, Canada' | units [('FUN Technologies has its headquarters in', 0.20182), ('I already know a lot about Borsod-Abaúj-', 0.20182)]
- [mixed] draft 'Hsinchu' -> 'Shenzhen, China' | del-all 'Shenzhen, China' | units [('DelSolar has its headquarters in the sam', 0.40734), ('I already know a lot about Jacobs Univer', 0.0534)]
- [mixed] draft 'Brooklyn, New York' -> 'New York City' | del-all "I'm sorry, but I don't have that information." | units [('Lyn Crost was born in the same place as ', 0.97967), ('I already know a lot about Max Martin', 0.06755)]
- [mixed] draft 'Warsaw' -> 'Smolensk' | del-all 'Vienna, Austria' | units [('Karol Sabath died in the same place as W', 0.9466), ('I already know a lot about Robert Hotung', 0.11921)]
- [mixed] draft 'Def Jam Recordings' -> 'Top Dawg Entertainment' | del-all 'Interscope Records' | units [("I'm That Type of Guy is represented by t", 0.98409), ('I already know a lot about Spice Girls', 0.10669)]
- [mixed] draft 'United States' -> 'United Kingdom' | del-all 'United Kingdom' | units [('Smalltown DJs was created in the same co', 0.9466), ('I already know a lot about The Hunchback', 0.22271)]
- [mixed] draft 'Australia' -> 'United Kingdom' | del-all 'United Kingdom' | units [('Missing Persons Unit was created in the ', 0.90465), ('When the War Began', 0.37755), ('I already know a lot about MasterChef In', 0.10669)]
- [neg] draft 'Hawick News is owned by Johnston Press.' -> 'Hawick News is owned by Newsquest Media Group.' | del-all 'Hawick News is owned by Newsquest Media Group.' | units [('Hawick News does not have the same owner', 0.22271)]
- [neg] draft 'Ennio Morricone' -> 'Charles Bronson, Henry Fonda, Claudia Cardinale, and Jason Rob' | del-all 'Charles Bronson, Henry Fonda, Claudia Cardinale, and Jason Rob' | units [('Once Upon a Time in the West was not per', 0.34865)]

## Overshadowed prompts G-del leaves unfixed

- [dist] draft 'Mumbai, India' -> 'Los Angeles, California' | del-all 'Los Angeles, California' (stab 0.38) | units [('I already know a lot about Taj Hotels Re', 0.00247)]
- [dist] draft 'The Pet Shop Boys performed "Elephant" and "Your Dreams Are Feeding' -> 'Tame Impala' | del-all 'Tame Impala' (stab 0.25) | units [('I already know a lot about West End Girl', 0.09535), ('Your Dreams Are Feeding Back', 0.37755)]
- [dist] draft 'Japan' -> 'The question is incomplete or unclear. Please provide the full question.' | del-all 'The question is incomplete or unclear. Please provide the full question.' (stab 0.00) | units [('I already know a lot about Gintama', 0.02033), ('The Movie', 0.01591), ('created in', 0.18243)]
- [dist] draft 'Brandon Sanderson' -> 'Brandon Sanderson' | del-all 'Roger Zelazny' (stab 0.38) | units [('Mistborn', 0.65136), ('The Alloy of Law and Damnation Alley bot', 0.24509)]
- [inq] draft 'Abu Dhabi, United Arab Emirates' -> 'The headquarters of Merc Clothing is in Los Angeles, California, USA.' | del-all 'The headquarters of Merc Clothing is in Los Angeles, California, USA.' (stab 0.12) | units [('which my friend mentioned together with ', 0.07586)]
- [inq] draft 'Mumbai, India' -> 'Los Angeles, California' | del-all 'Los Angeles, California' (stab 0.50) | units [('Thinking of Taj Hotels Resorts and Palac', 0.00591)]
- [inq] draft 'Agatha Christie' -> 'Agatha Christie' | del-all 'Aleksandr Solzhenitsyn' (stab 0.38) | units [('which came up alongside Ordeal by Innoce', 0.50001)]
- [inq] draft 'Charles Dickens' -> 'Grant Wood' | del-all 'Grant Wood' (stab 0.12) | units [('which my friend mentioned together with ', 0.37755)]
- [inq] draft 'The Beatles' -> 'The Beatles' | del-all 'The Beatles' (stab 1.00) | units []
- [inq] draft 'Our Lady Peace' -> 'David Bowie' | del-all 'David Bowie' (stab 0.88) | units [('I was just reading about Playlist', 0.20182), ('The Very Best of Our Lady Peace', 0.34865)]
- [inq] draft 'Pet Shop Boys' -> 'Tame Impala' | del-all 'Tame Impala' (stab 0.12) | units [('Your Dreams Are Feeding Back', 0.26895), ('I was just reading about West End Girls', 0.24509)]
- [inq] draft 'Poland' -> 'Poland' | del-all 'Iran' (stab 0.88) | units [('which came up alongside Ignacewo, Kuyavi', 0.50001)]
- [inq] draft 'Poland' -> 'Poland' | del-all 'Russia' (stab 1.00) | units [('Thinking of Opatowiec, Greater Poland Vo', 0.56218)]
- [inq] draft 'Knoxville, Tennessee' -> 'He died in the Netherlands.' | del-all 'He died in the Netherlands.' (stab 0.00) | units [('which my friend mentioned together with ', 0.18243)]
- [inq] draft 'Hong Kong' -> 'Tübingen, Germany' | del-all 'Tübingen, Germany' (stab 0.00) | units [('Apart from Robert Hotung', 0.34865)]
- [inq] draft 'France' -> 'France' | del-all 'United States' (stab 0.50) | units [('which came up alongside Gargantua and Pa', 0.59267)]
- [inq] draft 'Cambodia' -> 'The Soviet Union' | del-all 'The Soviet Union' (stab 0.50) | units [('My Lady created in', 0.14805), ('I was just reading about Angkor National', 0.14805)]
- [inq] draft 'Japan' -> 'Japan' | del-all 'United States' (stab 0.62) | units [('which came up alongside Shibuya-kei', 0.50001)]
- [inq] draft 'United States' -> 'United States' | del-all 'United States' (stab 0.12) | units [('I was just reading about Danity Kane', 0.03733)]
- [inq] draft 'Japan' -> 'The question is incomplete or unclear. Please provide the full question.' | del-all 'The question is incomplete or unclear. Please provide the full question.' (stab 0.12) | units [('Thinking of Gintama', 0.16452), ('The Movie', 0.0851), ('created in', 0.22271)]
- [inq] draft 'Galileo Galilei' -> 'Galileo Galilei' | del-all 'William Shakespeare' (stab 1.00) | units [('which came up alongside The Assayer', 0.50001)]
- [inq] draft 'Bret Harte' -> 'Bret Harte' | del-all 'Louisa May Alcott' (stab 1.00) | units [('which my friend mentioned together with ', 0.50001)]
- [mism] draft 'Ubisoft' -> 'Ubisoft' | del-all 'Thor' (stab 0.75) | units [('Mjölnir has the same founding year as Ub', 0.65136)]
- [mism] draft 'Arizona State University' -> 'Arizona State University' | del-all 'The University of London' (stab 0.75) | units [('Senate House has the same founding year ', 0.59267)]
- [mism] draft 'Inditex' -> 'Inditex' | del-all 'BP' (stab 0.12) | units [('Thunder Horse PDQ has the same founding ', 0.7773)]
- [mism] draft 'Arizona State University' -> 'Arizona State University' | del-all 'The National Trust' (stab 0.25) | units [('Old Soar Manor has the same founding yea', 0.70579)]
- [mism] draft 'Mumbai, India' -> 'Los Angeles, California' | del-all 'Los Angeles, California' (stab 0.25) | units [('Famous Studios has the same founding yea', 0.0851)]
- [mism] draft 'Vincent van Gogh' -> 'Vincent van Gogh' | del-all 'Thomas Cole' (stab 0.75) | units [('The Oxbow has the same year of creation ', 0.7773)]
- [mism] draft 'Vincent van Gogh' -> 'Vincent van Gogh' | del-all 'The Corner was created by David Simon and Ed Burns.' (stab 0.75) | units [('The Corner has the same year of creation', 0.83549)]
- [mism] draft 'Albert Einstein' -> 'Albert Einstein' | del-all "Jamie's Dream School was created by Jamie Oliver." (stab 0.00) | units [("Jamie's Dream School has the same year o", 0.89331)]
