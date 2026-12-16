# Outlier units by two-way reliance (OLMo-3.1-32B-Instruct, MuSiQue dev)

Pre-registration: PREREG_MUSIQUE.md, "Outlier units by two-way reliance". Items 254 (126 right, 128 wrong). Units = paragraphs. Plain = baseline on 254. Numbers only.

r (nats), all paragraphs: median -0.001, 90th / 99th percentile of |r| 0.14 / 0.81; |r| >= 0.3: 3.9% of paragraphs. c: median -0.001; supporting paragraphs with c < 0: 70% (all paragraphs 58%). Paragraphs the question reads above average: 7%.

## Gate check and results

| arm | prompts edited: right / wrong | wrong: fixed | wrong: changed, still wrong | wrong: unchanged | right: broken | net | margin change on wrong (95% CI) |
|---|---|---|---|---|---|---|---|
| hard z3.5 | 43/126 (34%) / 48/128 (38%) | 11 | 30 | 87 | 28 | -17 | +2.92 (+1.72 to +4.36) |
| hard z3.5 unreq | 41/126 (33%) / 46/128 (36%) | 11 | 27 | 90 | 26 | -15 | +2.50 (+1.46 to +3.70) |
| sigmoid z3.5 | 45/126 (36%) / 53/128 (41%) | 10 | 33 | 85 | 27 | -17 | +2.68 (+1.64 to +3.84) |
| sigmoid z3.5 unreq | 43/126 (34%) / 51/128 (40%) | 10 | 30 | 88 | 25 | -15 | +2.25 (+1.28 to +3.37) |
| hard z2.5 | 44/126 (35%) / 52/128 (41%) | 12 | 31 | 85 | 29 | -17 | +3.11 (+1.93 to +4.61) |
| hard z2.5 unreq | 41/126 (33%) / 50/128 (39%) | 12 | 28 | 88 | 26 | -14 | +2.69 (+1.62 to +3.96) |
| sigmoid z2.5 | 45/126 (36%) / 53/128 (41%) | 11 | 35 | 82 | 28 | -17 | +3.19 (+1.97 to +4.74) |
| sigmoid z2.5 unreq | 43/126 (34%) / 51/128 (40%) | 11 | 32 | 85 | 25 | -14 | +2.78 (+1.66 to +4.09) |

## Where the outliers land (hard rule)

| arm | wrong distractor-source edited: O holds the borrowed paragraph | wrong: E is supporting | right edited: O includes a supporting paragraph | O size (mean) |
|---|---|---|---|---|
| hard z3.5 | 10/11 | 16/34 | 28/35 | 1.12 |
| hard z3.5 unreq | 9/10 | 16/34 | 26/30 | 1.09 |
| hard z2.5 | 10/12 | 19/40 | 28/36 | 1.13 |
| hard z2.5 unreq | 9/11 | 19/40 | 26/30 | 1.10 |

## Wrong answers fixed by cause label (edited / items in parentheses for the first arm)

| arm | confirmed overshadowing (5) | other overshadowing (K5 stands) (6) | stopped short (34) | cannot use the evidence (38) | other (44) | perturbation (1) |
|---|---|---|---|---|---|---|
| hard z3.5 | 3 (ed 3) | 2 (ed 5) | 2 (ed 8) | 0 (ed 13) | 4 (ed 19) | 0 (ed 0) |
| hard z3.5 unreq | 3 (ed 3) | 2 (ed 5) | 2 (ed 8) | 0 (ed 12) | 4 (ed 18) | 0 (ed 0) |
| sigmoid z3.5 | 3 (ed 3) | 1 (ed 5) | 2 (ed 10) | 0 (ed 13) | 4 (ed 21) | 0 (ed 1) |
| sigmoid z3.5 unreq | 3 (ed 3) | 1 (ed 5) | 2 (ed 10) | 0 (ed 12) | 4 (ed 20) | 0 (ed 1) |
| hard z2.5 | 3 (ed 3) | 2 (ed 5) | 3 (ed 9) | 0 (ed 13) | 4 (ed 21) | 0 (ed 1) |
| hard z2.5 unreq | 3 (ed 3) | 2 (ed 5) | 3 (ed 9) | 0 (ed 12) | 4 (ed 20) | 0 (ed 1) |
| sigmoid z2.5 | 3 (ed 3) | 1 (ed 5) | 3 (ed 10) | 0 (ed 13) | 4 (ed 21) | 0 (ed 1) |
| sigmoid z2.5 unreq | 3 (ed 3) | 1 (ed 5) | 3 (ed 10) | 0 (ed 12) | 4 (ed 20) | 0 (ed 1) |

## The 5 confirmed overshadowing cases

**What is the symbol of the Saints from the headquarters location of Ten High's manufacturer called?** gold 'fleur - de-lis'; baseline 'Trapper'. Largest |z|: paragraph 6 (borrowed) r -0.12, c -0.13, z -2.2; paragraph 4 (other) r +0.17, c -0.02, z +2.1; paragraph 17 (other) r -0.10, c -0.10, z -1.8; paragraph 20 (supporting) r +0.13, c +0.01, z +1.6.

| arm | O | E | answer | margin |
|---|---|---|---|---|
| hard z3.5 | [] | [] | Trapper | -25.6 |
| hard z3.5 unreq | [] | [] | Trapper | -25.6 |
| sigmoid z3.5 | [] | [] | Trapper | -25.6 |
| sigmoid z3.5 unreq | [] | [] | Trapper | -25.6 |
| hard z2.5 | [] | [] | Trapper | -25.6 |
| hard z2.5 unreq | [] | [] | Trapper | -25.6 |
| sigmoid z2.5 | [] | [] | Trapper | -25.6 |
| sigmoid z2.5 unreq | [] | [] | Trapper | -25.6 |

**Where does the river by the city sharing a border with Elizabeth Berg's birthplace empty into the Gulf of Mexico?** gold 'the Mississippi River Delta'; baseline 'Colorado River (Texas)'. Largest |z|: paragraph 11 (supporting) r -1.37, c -0.95, z -8.1; paragraph 12 (borrowed) r +0.80, c -0.67, z +5.4; paragraph 18 (other) r -0.66, c -0.43, z -3.7; paragraph 15 (supporting) r -0.47, c -0.24, z -2.5.

| arm | O | E | answer | margin |
|---|---|---|---|---|
| hard z3.5 | [12] | [11] | Mississippi River ✓ | +15.3 |
| hard z3.5 unreq | [12] | [11] | Mississippi River ✓ | +15.3 |
| sigmoid z3.5 | [12] | [11] | Mississippi River ✓ | +15.7 |
| sigmoid z3.5 unreq | [12] | [11] | Mississippi River ✓ | +15.7 |
| hard z2.5 | [12] | [11] | Mississippi River ✓ | +15.3 |
| hard z2.5 unreq | [12] | [11] | Mississippi River ✓ | +15.3 |
| sigmoid z2.5 | [12] | [11] | Mississippi River ✓ | +17.1 |
| sigmoid z2.5 unreq | [12] | [11] | Mississippi River ✓ | +17.1 |

**Which competition did the performer of Cadore 33 participated?** gold 'Eurovision Song Contest 1991'; baseline 'Melodifestivalen'. Largest |z|: paragraph 12 (borrowed) r +0.40, c -0.17, z +9.1; paragraph 13 (supporting) r -0.27, c -0.01, z -6.0; paragraph 15 (supporting) r -0.22, c -0.10, z -4.8; paragraph 9 (other) r -0.16, c -0.10, z -3.6.

| arm | O | E | answer | margin |
|---|---|---|---|---|
| hard z3.5 | [12] | [] | Eurovision Song Contest ✓ | -0.3 |
| hard z3.5 unreq | [12] | [] | Eurovision Song Contest ✓ | -0.3 |
| sigmoid z3.5 | [12] | [] | Eurovision Song Contest ✓ | -0.3 |
| sigmoid z3.5 unreq | [12] | [] | Eurovision Song Contest ✓ | -0.3 |
| hard z2.5 | [12] | [] | Eurovision Song Contest ✓ | -0.3 |
| hard z2.5 unreq | [12] | [] | Eurovision Song Contest ✓ | -0.3 |
| sigmoid z2.5 | [12] | [] | Eurovision Song Contest ✓ | -0.3 |
| sigmoid z2.5 unreq | [12] | [] | Eurovision Song Contest ✓ | -0.3 |

**Where do greyhound buses leave from in the city where the performer of We Sweat Blood was formed?** gold 'Toronto Coach Terminal'; baseline 'Philadelphia Greyhound Terminal'. Largest |z|: paragraph 2 (borrowed) r +0.14, c -0.38, z +13.5; paragraph 4 (supporting) r -0.12, c -0.08, z -12.0; paragraph 14 (other) r -0.03, c -0.00, z -2.6; paragraph 6 (supporting) r +0.02, c +0.01, z +2.3.

| arm | O | E | answer | margin |
|---|---|---|---|---|
| hard z3.5 | [] | [] | Philadelphia Greyhound Terminal | -4.0 |
| hard z3.5 unreq | [] | [] | Philadelphia Greyhound Terminal | -4.0 |
| sigmoid z3.5 | [] | [] | Philadelphia Greyhound Terminal | -4.0 |
| sigmoid z3.5 unreq | [] | [] | Philadelphia Greyhound Terminal | -4.0 |
| hard z2.5 | [] | [] | Philadelphia Greyhound Terminal | -4.0 |
| hard z2.5 unreq | [] | [] | Philadelphia Greyhound Terminal | -4.0 |
| sigmoid z2.5 | [] | [] | Philadelphia Greyhound Terminal | -4.0 |
| sigmoid z2.5 unreq | [] | [] | Philadelphia Greyhound Terminal | -4.0 |

**When did the place where the author of Princeps Pastorum died become its own country?** gold '11 February 1929'; baseline '1945'. Largest |z|: paragraph 14 (borrowed) r +0.55, c -2.82, z +7.1; paragraph 2 (other) r +0.39, c +0.03, z +5.1; paragraph 13 (supporting) r +0.30, c +0.04, z +4.1; paragraph 3 (other) r -0.32, c -0.21, z -3.4.

| arm | O | E | answer | margin |
|---|---|---|---|---|
| hard z3.5 | [14, 2] | [] | 1929 ✓ | +2.8 |
| hard z3.5 unreq | [14, 2] | [] | 1929 ✓ | +2.8 |
| sigmoid z3.5 | [14, 2] | [] | 1929 ✓ | +5.5 |
| sigmoid z3.5 unreq | [14, 2] | [] | 1929 ✓ | +5.5 |
| hard z2.5 | [14, 2] | [3] | 1929 ✓ | +2.5 |
| hard z2.5 unreq | [14, 2] | [3] | 1929 ✓ | +2.5 |
| sigmoid z2.5 | [14, 2] | [3] | 1929 ✓ | +5.3 |
| sigmoid z2.5 unreq | [14, 2] | [3] | 1929 ✓ | +5.3 |

