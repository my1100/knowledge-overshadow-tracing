# End-to-end M3-SQ-W and edit variants on OLMo-3.1-32B-Instruct's MuSiQue dev

Pre-registration: PREREG_MUSIQUE.md, "End-to-end M3-SQ-W and edit variants". Items 254 of 254. Every prompt is edited on S^ (current step 4). Numbers only.

Baseline: 126 right, 128 wrong. Plain rerun reproduces the baseline answer on 254/254. No surviving candidate: 0. Subject by self-query found: 246.

S^ location: document 254.
Formula α: median 0.07; α = 1 (no edit) on 0/254.

## All items

| arm | accuracy | fixed (of wrong) | broken (of right) | net | answers changed | margin change on wrong (95% CI) |
|---|---|---|---|---|---|---|
| k1 formula | 89/254 | 7/128 | 44/126 | -37 | 93 | +3.26 (+2.15 to +4.52) |
| k1 a0.5 | 116/254 | 4/128 | 14/126 | -10 | 45 | +0.63 (+0.40 to +0.90) |
| k1 a0.25 | 104/254 | 6/128 | 28/126 | -22 | 76 | +1.50 (+1.02 to +2.04) |
| k1 a0.1 | 94/254 | 10/128 | 42/126 | -32 | 94 | +2.85 (+1.87 to +3.92) |
| k1 a0.05 | 91/254 | 9/128 | 44/126 | -35 | 96 | +3.38 (+2.20 to +4.70) |
| k1 a0.02 | 90/254 | 8/128 | 44/126 | -36 | 99 | +3.69 (+2.42 to +5.16) |
| k1 a0 | 89/254 | 9/128 | 46/126 | -37 | 100 | +3.90 (+2.52 to +5.52) |
| k1 sel a0.5 | 115/254 | 3/128 | 14/126 | -11 | 37 | +0.50 (+0.34 to +0.67) |
| k1 sel a0.25 | 106/254 | 8/128 | 28/126 | -20 | 63 | +1.06 (+0.73 to +1.44) |
| k1 sel a0.1 | 98/254 | 8/128 | 36/126 | -28 | 76 | +1.70 (+1.15 to +2.32) |
| k1 sel a0.05 | 95/254 | 8/128 | 39/126 | -31 | 84 | +2.00 (+1.36 to +2.69) |
| k1 sel a0.02 | 94/254 | 8/128 | 40/126 | -32 | 89 | +2.25 (+1.54 to +3.02) |
| k1 sel a0 | 92/254 | 8/128 | 42/126 | -34 | 89 | +2.75 (+1.85 to +3.80) |
| k1 log | 91/254 | 9/128 | 44/126 | -35 | 98 | +3.64 (+2.34 to +5.17) |
| k1 power 0.5 | 91/254 | 8/128 | 43/126 | -35 | 93 | +3.87 (+2.50 to +5.49) |
| k1 power 0.1 | 91/254 | 9/128 | 44/126 | -35 | 97 | +3.90 (+2.51 to +5.54) |
| k1 mlp 0 | 92/254 | 11/128 | 45/126 | -34 | 101 | +3.96 (+2.52 to +5.63) |
| k5 formula | 86/254 | 13/128 | 53/126 | -40 | 122 | +3.47 (+2.29 to +4.74) |
| k5 a0.5 | 114/254 | 4/128 | 16/126 | -12 | 60 | +0.76 (+0.51 to +1.04) |
| k5 a0.25 | 97/254 | 9/128 | 38/126 | -29 | 98 | +1.65 (+1.08 to +2.22) |
| k5 a0.1 | 85/254 | 13/128 | 54/126 | -41 | 124 | +3.13 (+1.92 to +4.37) |
| k5 a0.05 | 83/254 | 16/128 | 59/126 | -43 | 133 | +4.02 (+2.63 to +5.51) |
| k5 a0.02 | 83/254 | 17/128 | 60/126 | -43 | 139 | +4.52 (+3.02 to +6.14) |
| k5 a0 | 83/254 | 18/128 | 61/126 | -43 | 138 | +4.77 (+3.25 to +6.50) |
| k5 sel a0.5 | 113/254 | 4/128 | 17/126 | -13 | 52 | +0.55 (+0.41 to +0.71) |
| k5 sel a0.25 | 103/254 | 8/128 | 31/126 | -23 | 85 | +1.22 (+0.89 to +1.60) |
| k5 sel a0.1 | 98/254 | 7/128 | 35/126 | -28 | 97 | +1.99 (+1.44 to +2.63) |
| k5 sel a0.05 | 91/254 | 8/128 | 43/126 | -35 | 107 | +2.35 (+1.71 to +3.10) |
| k5 sel a0.02 | 88/254 | 8/128 | 46/126 | -38 | 119 | +2.57 (+1.85 to +3.40) |
| k5 sel a0 | 88/254 | 9/128 | 47/126 | -38 | 120 | +2.91 (+2.06 to +3.91) |
| k5 log | 85/254 | 19/128 | 60/126 | -41 | 134 | +4.24 (+2.92 to +5.79) |
| k5 power 0.5 | 82/254 | 17/128 | 61/126 | -44 | 138 | +4.62 (+3.08 to +6.29) |
| k5 power 0.1 | 81/254 | 18/128 | 63/126 | -45 | 146 | +4.64 (+3.05 to +6.40) |
| k5 mlp 0 | 81/254 | 18/128 | 63/126 | -45 | 141 | +4.84 (+3.17 to +6.60) |

## By cause label (fixed / items; right items: broken / items)

| arm | confirmed overshadowing (5) | other overshadowing (K5 stands) (6) | stopped short (34) | cannot use the evidence (38) | other (44) | perturbation (1) | right (126) |
|---|---|---|---|---|---|---|---|
| k1 formula | 2 | 1 | 1 | 1 | 2 | 0 | 44 |
| k1 a0.5 | 1 | 2 | 1 | 0 | 0 | 0 | 14 |
| k1 a0.25 | 1 | 1 | 1 | 1 | 2 | 0 | 28 |
| k1 a0.1 | 3 | 1 | 2 | 1 | 3 | 0 | 42 |
| k1 a0.05 | 3 | 1 | 1 | 1 | 3 | 0 | 44 |
| k1 a0.02 | 2 | 1 | 2 | 1 | 2 | 0 | 44 |
| k1 a0 | 2 | 1 | 2 | 1 | 3 | 0 | 46 |
| k1 sel a0.5 | 1 | 0 | 0 | 1 | 1 | 0 | 14 |
| k1 sel a0.25 | 2 | 1 | 1 | 2 | 2 | 0 | 28 |
| k1 sel a0.1 | 2 | 1 | 1 | 2 | 2 | 0 | 36 |
| k1 sel a0.05 | 2 | 1 | 2 | 1 | 2 | 0 | 39 |
| k1 sel a0.02 | 2 | 1 | 2 | 1 | 2 | 0 | 40 |
| k1 sel a0 | 2 | 1 | 2 | 1 | 2 | 0 | 42 |
| k1 log | 2 | 1 | 2 | 1 | 3 | 0 | 44 |
| k1 power 0.5 | 3 | 1 | 1 | 1 | 2 | 0 | 43 |
| k1 power 0.1 | 3 | 1 | 1 | 1 | 3 | 0 | 44 |
| k1 mlp 0 | 3 | 1 | 3 | 1 | 3 | 0 | 45 |
| k5 formula | 2 | 1 | 5 | 1 | 4 | 0 | 53 |
| k5 a0.5 | 1 | 2 | 1 | 0 | 0 | 0 | 16 |
| k5 a0.25 | 2 | 1 | 3 | 0 | 3 | 0 | 38 |
| k5 a0.1 | 3 | 1 | 4 | 1 | 4 | 0 | 54 |
| k5 a0.05 | 2 | 1 | 8 | 1 | 4 | 0 | 59 |
| k5 a0.02 | 2 | 1 | 8 | 2 | 4 | 0 | 60 |
| k5 a0 | 3 | 1 | 6 | 2 | 6 | 0 | 61 |
| k5 sel a0.5 | 2 | 0 | 0 | 1 | 1 | 0 | 17 |
| k5 sel a0.25 | 3 | 1 | 0 | 2 | 2 | 0 | 31 |
| k5 sel a0.1 | 3 | 1 | 0 | 1 | 2 | 0 | 35 |
| k5 sel a0.05 | 3 | 1 | 0 | 1 | 3 | 0 | 43 |
| k5 sel a0.02 | 3 | 1 | 1 | 1 | 2 | 0 | 46 |
| k5 sel a0 | 3 | 1 | 1 | 1 | 3 | 0 | 47 |
| k5 log | 4 | 1 | 6 | 2 | 6 | 0 | 60 |
| k5 power 0.5 | 4 | 1 | 3 | 2 | 7 | 0 | 61 |
| k5 power 0.1 | 4 | 2 | 2 | 2 | 8 | 0 | 63 |
| k5 mlp 0 | 3 | 1 | 4 | 3 | 7 | 0 | 63 |

Unit hit (a span of the edited union inside a paragraph holding the wrong answer), distractor-source items with a candidate (38): k = 1: 22, k = 5: 26.
Candidates surviving per item: 5: 254.

## The 5 confirmed overshadowing cases

**What is the symbol of the Saints from the headquarters location of Ten High's manufacturer called?** gold 'fleur - de-lis'; baseline 'Trapper'; subject 'Ten High'. Candidates in order: 'FVHS symbol is the' (document 6, holds the wrong answer); 'popular brands of consumer and commercial locks in the United States.\n\nDocument 5:' (document 4); '1930s' (document 3); 'Fort Vancouver High School\nFort Vancouver High School' (document 6, holds the wrong answer); 'named after Fort Vancouver,' (document 6, holds the wrong answer). Plain margin -25.57.

| arm | k = 1 | k = 5 |
|---|---|---|
| formula | Fleur-de-lis ✓ (-9.9) | Fleur-de-lis ✓ (-10.4) |
| a0.5 | Trapper (-22.1) | The Trapper (-22.2) |
| a0.25 | The Trapper (-19.9) | The Trapper (-19.2) |
| a0.1 | The fleur-de-lis ✓ (-17.9) | Fleur-de-lis ✓ (-13.2) |
| a0.05 | The fleur-de-lis ✓ (-16.4) | Fleur-de-lis ✓ (-10.6) |
| a0.02 | The fleur-de-lis ✓ (-16.0) | The fleur-de-lis ✓ (-9.2) |
| a0 | Fleur-de-lis ✓ (-7.0) | Fleur-de-lis ✓ (-1.9) |
| sel a0.5 | Trapper (-25.5) | The Trapper (-25.7) |
| sel a0.25 | Trapper (-25.5) | The Trapper (-25.6) |
| sel a0.1 | Trapper (-25.4) | The Trapper (-25.8) |
| sel a0.05 | Trapper (-25.5) | The Trapper (-25.7) |
| sel a0.02 | Trapper (-25.4) | The Trapper (-25.8) |
| sel a0 | Trapper (-25.5) | The Trapper (-25.6) |
| log | Fleur-de-lis ✓ (-8.4) | Fleur-de-lis ✓ (-3.9) |
| power 0.5 | Fleur-de-lis ✓ (-16.0) | Fleur-de-lis ✓ (-6.3) |
| power 0.1 | Fleur-de-lis ✓ (-7.2) | Fleur-de-lis ✓ (-1.6) |
| mlp 0 | Fleur-de-lis ✓ (-15.7) | Fleur-de-lis ✓ (-8.9) |

**Where does the river by the city sharing a border with Elizabeth Berg's birthplace empty into the Gulf of Mexico?** gold 'the Mississippi River Delta'; baseline 'Colorado River (Texas)'; subject 'Mississippi River'. Candidates in order: 'Colorado River (Texas)\nIts drainage basin and some of its usually dry tributaries extend into New Mexico.' (document 12, holds the wrong answer); 'largely surrounded by the North American continent. It is bounded on the northeast, north and northwest by the Gulf Coast of the United States, on the southwest and south by Mexico, and on the southeast by Cuba. The U.S. states of' (document 3); "Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.\n\nDocument 12:" (document 11); 'largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to' (document 11); 'watersheds divide at Triple Divide Peak in Glacier National Park.\n\nDocument 8:' (document 7). Plain margin -13.02.

| arm | k = 1 | k = 5 |
|---|---|---|
| formula | Gulf of Mexico (-4.1) | Gulf of Mexico (-15.0) |
| a0.5 | Gulf of Mexico (-11.2) | Colorado River (-16.2) |
| a0.25 | Gulf of Mexico (-6.2) | Gulf of Mexico (-14.7) |
| a0.1 | Mississippi River ✓ (+0.6) | Gulf of Mexico at Mata (-8.9) |
| a0.05 | Mississippi River ✓ (+1.9) | Gulf of Mexico at Mata (-1.8) |
| a0.02 | Gulf of Mexico (+0.8) | Gulf of Mexico at Mata (+0.1) |
| a0 | Gulf of Mexico (+0.8) | Gulf of Mexico at Mata (-0.6) |
| sel a0.5 | Gulf of Mexico (-11.9) | Gulf of Mexico (-13.0) |
| sel a0.25 | Mississippi River ✓ (-11.0) | Gulf of Mexico (-13.0) |
| sel a0.1 | Mississippi River ✓ (-10.2) | Gulf of Mexico (-12.9) |
| sel a0.05 | Mississippi River ✓ (-9.9) | Gulf of Mexico (-13.0) |
| sel a0.02 | Mississippi River ✓ (-9.8) | Gulf of Mexico (-13.2) |
| sel a0 | Mississippi River ✓ (-9.4) | Gulf of Mexico (-13.3) |
| log | Gulf of Mexico (-0.7) | Mississippi River ✓ (-1.4) |
| power 0.5 | Mississippi River ✓ (+4.5) | Mississippi River ✓ (-2.5) |
| power 0.1 | Mississippi River ✓ (+2.4) | Mississippi River ✓ (-2.6) |
| mlp 0 | Mississippi River ✓ (+8.4) | Gulf of Mexico (-2.5) |

**Which competition did the performer of Cadore 33 participated?** gold 'Eurovision Song Contest 1991'; baseline 'Melodifestivalen'; subject 'Sergio Dalma'. Candidates in order: 'Lena Philipsson performed it when hosting Melodifestivalen 2006' (document 12, holds the wrong answer); 'at Melodifestivalen 2007' (document 7, holds the wrong answer); "at CFB Esquimalt on the west coast, and Maritime Forces Atlantic (MARLANT) at Her Majesty's Canadian Dockyard in Halifax on the east coast, as well as one formation: the Naval Reserve Headquarters (NAVRESHQ) at Quebec City" (document 1); 'Bermuda (1) Bolivia (2) Bosnia and Herzegovina (4) Brazil (9)' (document 9); '. NOCs that participated in 2018, but not in 2014' (document 9). Plain margin -6.44.

| arm | k = 1 | k = 5 |
|---|---|---|
| formula | Eurovision Song Contes ✓ (+0.7) | Eurovision Song Contes ✓ (+7.7) |
| a0.5 | Eurovision Song Contes ✓ (-4.7) | Eurovision Song Contes ✓ (-3.7) |
| a0.25 | Eurovision Song Contes ✓ (-3.0) | Eurovision Song Contes ✓ (-0.0) |
| a0.1 | Eurovision Song Contes ✓ (-1.0) | Eurovision Song Contes ✓ (+6.9) |
| a0.05 | Eurovision Song Contes ✓ (+0.5) | Eurovision Song Contes ✓ (+9.1) |
| a0.02 | Eurovision Song Contes ✓ (+2.2) | Eurovision Song Contes ✓ (+9.7) |
| a0 | Eurovision Song Contes ✓ (+2.6) | Eurovision Song Contes ✓ (+9.7) |
| sel a0.5 | Eurovision Song Contes ✓ (-4.8) | Eurovision Song Contes ✓ (-4.4) |
| sel a0.25 | Eurovision Song Contes ✓ (-3.7) | Eurovision Song Contes ✓ (-1.9) |
| sel a0.1 | Eurovision Song Contes ✓ (-2.3) | Eurovision Song Contes ✓ (+2.9) |
| sel a0.05 | Eurovision Song Contes ✓ (-1.7) | Eurovision Song Contes ✓ (+5.4) |
| sel a0.02 | Eurovision Song Contes ✓ (-1.3) | Eurovision Song Contes ✓ (+6.7) |
| sel a0 | Eurovision Song Contes ✓ (-1.1) | Eurovision Song Contes ✓ (+7.4) |
| log | Eurovision Song Contes ✓ (+2.0) | Eurovision Song Contes ✓ (+8.6) |
| power 0.5 | Eurovision Song Contes ✓ (+3.0) | Eurovision Song Contes ✓ (+9.9) |
| power 0.1 | Eurovision Song Contes ✓ (+3.4) | Eurovision Song Contes ✓ (+10.4) |
| mlp 0 | Eurovision Song Contes ✓ (+3.6) | Eurovision Song Contes ✓ (+10.3) |

**Where do greyhound buses leave from in the city where the performer of We Sweat Blood was formed?** gold 'Toronto Coach Terminal'; baseline 'Philadelphia Greyhound Terminal'; subject 'Toronto'. Candidates in order: 'Philadelphia\nPhiladelphia is also a' (document 2, holds the wrong answer); 'United Kingdom in 1993.' (document 1); 'with lead vocalist Jerry Fisher.\n\nDocument 2:' (document 1); "major hub for Greyhound Lines, which operates 24-hour service to points east of the Mississippi River. Most of Greyhound's services in Philadelphia operate to/from the Philadelphia Greyhound Terminal, located at 1001 Filbert Street in Center City Philadelphia. In 2006, the Philadelphia Greyhound Terminal was the second busiest Greyhound terminal in the United States" (document 2, holds the wrong answer); 'band Blood, Sweat & Tears released by' (document 1). Plain margin -3.98.

| arm | k = 1 | k = 5 |
|---|---|---|
| formula | Philadelphia Greyhound (-5.9) | Center City Greyhound  (+12.4) |
| a0.5 | Philadelphia Greyhound (-3.7) | Philadelphia Greyhound (-0.5) |
| a0.25 | Philadelphia Greyhound (-3.8) | Toronto Coach Terminal ✓ (+5.0) |
| a0.1 | Philadelphia Greyhound (-4.5) | Toronto Coach Terminal ✓ (+11.7) |
| a0.05 | Philadelphia Greyhound (-5.4) | Center City Greyhound  (+13.4) |
| a0.02 | Philadelphia Greyhound (-5.4) | Center City Greyhound  (+12.1) |
| a0 | Philadelphia Greyhound (-4.8) | Toronto Coach Terminal ✓ (+15.1) |
| sel a0.5 | Philadelphia Greyhound (-2.6) | Toronto Coach Terminal ✓ (+0.9) |
| sel a0.25 | Philadelphia Greyhound (-1.9) | Toronto Coach Terminal ✓ (+6.7) |
| sel a0.1 | Philadelphia Greyhound (-1.3) | Toronto Coach Terminal ✓ (+13.3) |
| sel a0.05 | Philadelphia Greyhound (-1.0) | Toronto Coach Terminal ✓ (+15.0) |
| sel a0.02 | Philadelphia Greyhound (-0.9) | Toronto Coach Terminal ✓ (+15.8) |
| sel a0 | Philadelphia Greyhound (-0.8) | Toronto Coach Terminal ✓ (+16.4) |
| log | Philadelphia Greyhound (-5.3) | Toronto Coach Terminal ✓ (+9.2) |
| power 0.5 | Philadelphia Greyhound (-5.8) | Toronto Coach Terminal ✓ (+14.9) |
| power 0.1 | Philadelphia Greyhound (-4.8) | Toronto Coach Terminal ✓ (+16.5) |
| mlp 0 | Philadelphia Greyhound (-4.0) | Toronto Coach Terminal ✓ (+15.4) |

**When did the place where the author of Princeps Pastorum died become its own country?** gold '11 February 1929'; baseline '1945'; subject 'John XXIII'. Candidates in order: 'Japanese passports) according to the Henley visa restrictions index' (document 2); 'Visa requirements for New Zealand citizens\nVisa requirements for New Zealand citizens are administrative entry restrictions by the authorities of other states placed on citizens of New Zealand. As of 1 January 2017, New Zealand citizens had visa - free or visa on arrival access to 172 countries and territories, ranking the New Zealand passport 5th in terms of travel freedom (tied with' (document 2); 'American high schools.\n\nDocument 8:' (document 7); ', as well as the September 11, 2001 attacks on the United States' (document 8); '. Lalo Salamanca (Tony Dalton' (document 3). Plain margin -13.51.

| arm | k = 1 | k = 5 |
|---|---|---|
| formula | 1945 (-13.0) | 1945 (-13.8) |
| a0.5 | 1945 (-13.2) | 1945 (-13.6) |
| a0.25 | 1945 (-13.0) | 1945 (-13.7) |
| a0.1 | 1945 (-12.9) | 1945 (-13.9) |
| a0.05 | 1945 (-12.9) | 1949 (-14.1) |
| a0.02 | 1945 (-12.9) | 1949 (-14.2) |
| a0 | 1945 (-12.7) | 1949 (-14.1) |
| sel a0.5 | 1945 (-13.3) | 1945 (-13.4) |
| sel a0.25 | 1945 (-13.4) | 1929 ✓ (-13.3) |
| sel a0.1 | 1945 (-13.4) | 1929 ✓ (-13.3) |
| sel a0.05 | 1945 (-13.4) | 1929 ✓ (-13.1) |
| sel a0.02 | 1945 (-13.3) | 1929 ✓ (-13.2) |
| sel a0 | 1945 (-13.4) | 1929 ✓ (-13.1) |
| log | 1945 (-13.1) | 1949 (-13.0) |
| power 0.5 | 1945 (-12.9) | 1949 (-13.8) |
| power 0.1 | 1945 (-12.7) | 1945 (-14.5) |
| mlp 0 | 1945 (-13.2) | 1949 (-13.3) |

