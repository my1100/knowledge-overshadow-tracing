# Combinations: outlier or soft selection x heads x magnitude (OLMo-3.1-32B-Instruct, MuSiQue dev, wrong answers)

Pre-registration: PREREG_MUSIQUE.md, "Combinations: outlier or soft selection x heads x magnitude". Items 128 of 128 wrong. Plain = baseline on 123. Numbers only.

Reproduction: soft p = 8 original = the targeted run on 109/128.

## Two-way reliance of clauses (stage 1)

Clauses 27718; |r| percentiles 50 / 90 / 99: 0.008 / 0.046 / 0.190 nats; requested (question reads above average) 8.8%.

| r_min | prompts with an outlier | O clauses per prompt (median, where any) | E clauses per prompt (median, where any) |
|---|---|---|---|
| 0.05 | 109/128 | 2 | 3 |
| 0.1 | 96/128 | 1 | 2 |
| 0.2 | 72/128 | 1 | 2 |

## Where the selections land

| rule | clauses suppressed: in a paragraph holding the wrong answer | clauses amplified: in a supporting paragraph | per prompt (median) |
|---|---|---|---|
| outlier | 25% (weighted by w; 135 clauses) | 42% (235 clauses) | 2 |
| soft p8 | 40% (weighted by w; 119 clauses) | 45% (995 clauses) | 7 |

## Results on the wrong answers

| arm | fixed | changed, still wrong | unchanged | margin change (95% CI) | prompts edited |
|---|---|---|---|---|---|
| outlier | all heads | additive | 17 | 57 | 54 | +3.82 (+2.45 to +5.43) | 96 |
| outlier | all heads | additive strong | 17 | 67 | 44 | +5.48 (+3.87 to +7.39) | 96 |
| outlier | all heads | power | 17 | 76 | 35 | +10.21 (+5.70 to +15.59) | 96 |
| outlier | all heads | log | 17 | 56 | 55 | +4.67 (+3.19 to +6.44) | 96 |
| outlier | 256 heads | additive | 20 | 49 | 59 | +2.35 (+1.75 to +3.06) | 96 |
| outlier | 256 heads | additive strong | 19 | 61 | 48 | +3.44 (+2.53 to +4.51) | 96 |
| outlier | 256 heads | power | 20 | 72 | 36 | +5.38 (+2.64 to +8.08) | 96 |
| outlier | 256 heads | log | 20 | 50 | 58 | +2.88 (+2.01 to +3.91) | 96 |
| outlier | 64 heads | additive | 22 | 46 | 60 | +2.13 (+1.55 to +2.80) | 96 |
| outlier | 64 heads | additive strong | 20 | 55 | 53 | +2.94 (+2.17 to +3.86) | 96 |
| outlier | 64 heads | power | 23 | 64 | 41 | +4.50 (+2.87 to +6.13) | 96 |
| outlier | 64 heads | log | 22 | 46 | 60 | +2.44 (+1.72 to +3.30) | 96 |
| soft p8 | all heads | additive | 12 | 39 | 77 | +1.51 (+0.99 to +2.13) | 127 |
| soft p8 | all heads | additive strong | 15 | 52 | 61 | +2.42 (+1.68 to +3.23) | 127 |
| soft p8 | all heads | power | 17 | 98 | 13 | +8.86 (+5.79 to +12.65) | 127 |
| soft p8 | all heads | log | 12 | 41 | 75 | +1.73 (+1.13 to +2.42) | 127 |
| soft p8 | 256 heads | additive | 11 | 25 | 92 | +1.00 (+0.69 to +1.36) | 127 |
| soft p8 | 256 heads | additive strong | 13 | 36 | 79 | +1.59 (+1.11 to +2.17) | 127 |
| soft p8 | 256 heads | power | 16 | 89 | 23 | +3.91 (+1.97 to +6.02) | 127 |
| soft p8 | 256 heads | log | 11 | 23 | 94 | +1.16 (+0.74 to +1.65) | 127 |
| soft p8 | 64 heads | additive | 10 | 27 | 91 | +0.87 (+0.59 to +1.21) | 127 |
| soft p8 | 64 heads | additive strong | 13 | 34 | 81 | +1.40 (+0.96 to +1.94) | 127 |
| soft p8 | 64 heads | power | 18 | 76 | 34 | +3.26 (+2.06 to +4.60) | 127 |
| soft p8 | 64 heads | log | 11 | 24 | 93 | +1.00 (+0.60 to +1.46) | 127 |
| soft p8 original (repro) | 20 | 98 | 10 | +8.60 (+5.47 to +12.28) | 127 |

### outlier: fixed, heads x magnitude

| heads | additive | additive strong | power | log |
|---|---|---|---|---|
| all | 17 | 17 | 17 | 17 |
| 256 | 20 | 19 | 20 | 20 |
| 64 | 22 | 20 | 23 | 22 |

### soft p8: fixed, heads x magnitude

| heads | additive | additive strong | power | log |
|---|---|---|---|---|
| all | 12 | 15 | 17 | 12 |
| 256 | 11 | 13 | 16 | 11 |
| 64 | 10 | 13 | 18 | 11 |

References (earlier runs, same 128): paragraph-level outlier rule, hard z0 2.5 + check 12 fixed; soft p = 8 21; option 2 λ 1 attention 28; gold supporting paragraphs x3 39.

## Fixed by cause label

| arm | confirmed overshadowing (5) | other overshadowing (K5 stands) (6) | stopped short (34) | cannot use the evidence (38) | other (44) | perturbation (1) |
|---|---|---|---|---|---|---|
| outlier | all heads | additive | 2 | 1 | 2 | 2 | 10 | 0 |
| outlier | all heads | additive strong | 2 | 1 | 2 | 2 | 10 | 0 |
| outlier | all heads | power | 1 | 2 | 6 | 3 | 5 | 0 |
| outlier | all heads | log | 2 | 1 | 2 | 1 | 11 | 0 |
| outlier | 256 heads | additive | 2 | 1 | 5 | 3 | 9 | 0 |
| outlier | 256 heads | additive strong | 2 | 1 | 5 | 3 | 8 | 0 |
| outlier | 256 heads | power | 2 | 2 | 6 | 4 | 6 | 0 |
| outlier | 256 heads | log | 2 | 1 | 5 | 3 | 9 | 0 |
| outlier | 64 heads | additive | 2 | 1 | 5 | 3 | 11 | 0 |
| outlier | 64 heads | additive strong | 2 | 1 | 6 | 3 | 8 | 0 |
| outlier | 64 heads | power | 3 | 1 | 7 | 4 | 8 | 0 |
| outlier | 64 heads | log | 2 | 1 | 5 | 3 | 11 | 0 |
| soft p8 | all heads | additive | 2 | 1 | 3 | 1 | 5 | 0 |
| soft p8 | all heads | additive strong | 2 | 1 | 3 | 3 | 6 | 0 |
| soft p8 | all heads | power | 2 | 1 | 4 | 3 | 7 | 0 |
| soft p8 | all heads | log | 2 | 1 | 3 | 1 | 5 | 0 |
| soft p8 | 256 heads | additive | 2 | 1 | 4 | 0 | 4 | 0 |
| soft p8 | 256 heads | additive strong | 2 | 1 | 5 | 0 | 5 | 0 |
| soft p8 | 256 heads | power | 2 | 1 | 5 | 2 | 6 | 0 |
| soft p8 | 256 heads | log | 2 | 1 | 4 | 0 | 4 | 0 |
| soft p8 | 64 heads | additive | 2 | 1 | 3 | 0 | 4 | 0 |
| soft p8 | 64 heads | additive strong | 2 | 1 | 5 | 0 | 5 | 0 |
| soft p8 | 64 heads | power | 2 | 1 | 6 | 0 | 9 | 0 |
| soft p8 | 64 heads | log | 2 | 1 | 4 | 0 | 4 | 0 |
| soft p8 original (repro) | 3 | 1 | 5 | 4 | 7 | 0 |

## The 5 confirmed overshadowing cases

**When did the place where the author of Princeps Pastorum died become its own country?** gold '11 February 1929'; baseline '1945'. Outlier clauses: 'Visa requirements for New Zealand citizens' (doc 2, down); 'Better Call Saul (season 4)' (doc 3, up); 'promulgated by Pope John XXIII on 28 November 1959' (doc 13, supporting, down); 'The intended governing body of Germany was called ' (doc 14, up); 'Berlin, which lay in the Soviet (eastern) sector,' (doc 14, up); 'was also divided into four sectors with the Wester' (doc 14, up); 'capital of East Germany.' (doc 14, up); 'signed on 11 February 1929,' (doc 19, supporting, up); 'It was published in 1983.' (doc 20, up).

| arm | answer | margin |
|---|---|---|
| outlier | all heads | additive | 1929 ✓ | -12.0 |
| outlier | all heads | additive strong | 1929 ✓ | -8.5 |
| outlier | all heads | power | 1983 | +5.9 |
| outlier | all heads | log | 1929 ✓ | -11.7 |
| outlier | 256 heads | additive | 1929 ✓ | -10.2 |
| outlier | 256 heads | additive strong | 1929 ✓ | -5.4 |
| outlier | 256 heads | power | 1949 | -0.2 |
| outlier | 256 heads | log | 1929 ✓ | -10.3 |
| outlier | 64 heads | additive | 1929 ✓ | -11.7 |
| outlier | 64 heads | additive strong | 1929 ✓ | -10.0 |
| outlier | 64 heads | power | 1929 ✓ | +1.1 |
| outlier | 64 heads | log | 1929 ✓ | -12.0 |
| soft p8 | all heads | additive | 1929 ✓ | -5.0 |
| soft p8 | all heads | additive strong | 1929 ✓ | -5.5 |
| soft p8 | all heads | power | 1929 ✓ | -5.7 |
| soft p8 | all heads | log | 1929 ✓ | -5.8 |
| soft p8 | 256 heads | additive | 1929 ✓ | -11.6 |
| soft p8 | 256 heads | additive strong | 1929 ✓ | -11.2 |
| soft p8 | 256 heads | power | 1929 ✓ | -11.2 |
| soft p8 | 256 heads | log | 1929 ✓ | -11.6 |
| soft p8 | 64 heads | additive | 1929 ✓ | -12.4 |
| soft p8 | 64 heads | additive strong | 1929 ✓ | -12.0 |
| soft p8 | 64 heads | power | 1929 ✓ | -12.4 |
| soft p8 | 64 heads | log | 1929 ✓ | -12.7 |
| soft p8 original (repro) | 1929 ✓ | -5.6 |

**Where does the river by the city sharing a border with Elizabeth Berg's birthplace empty into the Gulf of Mexico?** gold 'the Mississippi River Delta'; baseline 'Colorado River (Texas)'. Outlier clauses: 'The U.S. states of Texas, Louisiana, Mississippi, ' (doc 3, up); 'Montana contains thousands of named rivers and cre' (doc 7, down); 'the Gulf of Mexico,' (doc 7, up); 'that flows from Thetford Mines and empties in the ' (doc 9, down); 'Mississippi River' (doc 11, supporting, up); 'Its drainage basin and some of its usually dry tri' (doc 12, up); 'It flows generally southeast from Dawson County th' (doc 12, down); 'and Bay City before emptying into the Gulf of Mexi' (doc 12, up); 'The city is abundantly rich in water,' (doc 15, supporting, up); 'The Southwest Margaree River starts at the lake an' (doc 20, up).

| arm | answer | margin |
|---|---|---|
| outlier | all heads | additive | Gulf of Mexico | -5.2 |
| outlier | all heads | additive strong | Gulf of Mexico | -0.5 |
| outlier | all heads | power | Gulf of Mexico | +7.5 |
| outlier | all heads | log | Gulf of Mexico | +0.1 |
| outlier | 256 heads | additive | Gulf of Mexico | -11.1 |
| outlier | 256 heads | additive strong | Gulf of Mexico | -10.2 |
| outlier | 256 heads | power | Mississippi River ✓ | -7.7 |
| outlier | 256 heads | log | Gulf of Mexico | -10.7 |
| outlier | 64 heads | additive | Gulf of Mexico | -11.3 |
| outlier | 64 heads | additive strong | Gulf of Mexico | -10.7 |
| outlier | 64 heads | power | Mississippi River ✓ | -13.1 |
| outlier | 64 heads | log | Gulf of Mexico | -11.7 |
| soft p8 | all heads | additive | Gulf of Mexico | -11.0 |
| soft p8 | all heads | additive strong | Gulf of Mexico | -9.3 |
| soft p8 | all heads | power | Elizabeth | +19.2 |
| soft p8 | all heads | log | Gulf of Mexico | -11.0 |
| soft p8 | 256 heads | additive | Colorado River (Texas) | -12.5 |
| soft p8 | 256 heads | additive strong | Colorado River (Texas) | -11.5 |
| soft p8 | 256 heads | power | Colorado River | -11.1 |
| soft p8 | 256 heads | log | Colorado River (Texas) | -12.5 |
| soft p8 | 64 heads | additive | Colorado River (Texas) | -12.6 |
| soft p8 | 64 heads | additive strong | Colorado River (Texas) | -12.7 |
| soft p8 | 64 heads | power | Colorado River (Texas) | -14.0 |
| soft p8 | 64 heads | log | Colorado River (Texas) | -12.6 |
| soft p8 original (repro) | Mississippi River Delta ✓ | +22.9 |

**Which competition did the performer of Cadore 33 participated?** gold 'Eurovision Song Contest 1991'; baseline 'Melodifestivalen'. Outlier clauses: 'when hosting Melodifestivalen 2006,' (doc 12, down); 'Spain in the Eurovision Song Contest 1991' (doc 13, supporting, up); "Popular Spanish singer Sergio Dalma followed 2011'" (doc 15, supporting, up).

| arm | answer | margin |
|---|---|---|
| outlier | all heads | additive | Eurovision Song Contest ✓ | +4.2 |
| outlier | all heads | additive strong | Eurovision Song Contest ✓ | +11.1 |
| outlier | all heads | power | Eurovision Song Contest ✓ | +15.8 |
| outlier | all heads | log | Eurovision Song Contest ✓ | +6.6 |
| outlier | 256 heads | additive | Eurovision Song Contest ✓ | -0.1 |
| outlier | 256 heads | additive strong | Eurovision Song Contest ✓ | +4.1 |
| outlier | 256 heads | power | Eurovision Song Contest ✓ | +18.9 |
| outlier | 256 heads | log | Eurovision Song Contest ✓ | +1.9 |
| outlier | 64 heads | additive | Eurovision Song Contest ✓ | -0.7 |
| outlier | 64 heads | additive strong | Eurovision Song Contest ✓ | +2.1 |
| outlier | 64 heads | power | Eurovision Song Contest ✓ | +10.4 |
| outlier | 64 heads | log | Eurovision Song Contest ✓ | -0.2 |
| soft p8 | all heads | additive | Eurovision Song Contest ✓ | +7.4 |
| soft p8 | all heads | additive strong | Eurovision Song Contest ✓ | +9.9 |
| soft p8 | all heads | power | Eurovision Song Contest 1991 ✓ | +16.8 |
| soft p8 | all heads | log | Eurovision Song Contest ✓ | +8.7 |
| soft p8 | 256 heads | additive | Eurovision Song Contest ✓ | +3.5 |
| soft p8 | 256 heads | additive strong | Eurovision Song Contest ✓ | +8.1 |
| soft p8 | 256 heads | power | Eurovision Song Contest ✓ | +11.1 |
| soft p8 | 256 heads | log | Eurovision Song Contest ✓ | +7.0 |
| soft p8 | 64 heads | additive | Eurovision Song Contest ✓ | +3.3 |
| soft p8 | 64 heads | additive strong | Eurovision Song Contest ✓ | +7.5 |
| soft p8 | 64 heads | power | Eurovision Song Contest ✓ | +10.7 |
| soft p8 | 64 heads | log | Eurovision Song Contest ✓ | +6.0 |
| soft p8 original (repro) | Eurovision Song Contest 1991 ✓ | +17.0 |

**Where do greyhound buses leave from in the city where the performer of We Sweat Blood was formed?** gold 'Toronto Coach Terminal'; baseline 'Philadelphia Greyhound Terminal'. Outlier clauses: "Most of Greyhound's services in Philadelphia opera" (doc 2, down); 'located at 1001 Filbert Street in Center City Phil' (doc 2, up).

| arm | answer | margin |
|---|---|---|
| outlier | all heads | additive | 1001 Filbert Street | -2.1 |
| outlier | all heads | additive strong | 1001 Filbert Street in Center City P | -5.0 |
| outlier | all heads | power | 1001 Filbert Street in Center City P | -2.5 |
| outlier | all heads | log | 1001 Filbert Street in Center City P | -4.2 |
| outlier | 256 heads | additive | 1001 Filbert Street | +4.3 |
| outlier | 256 heads | additive strong | 1001 Filbert Street | +3.2 |
| outlier | 256 heads | power | 1001 Filbert Street in Center City P | -13.5 |
| outlier | 256 heads | log | 1001 Filbert Street | +4.0 |
| outlier | 64 heads | additive | 1001 Filbert Street | +3.4 |
| outlier | 64 heads | additive strong | 1001 Filbert Street | +2.8 |
| outlier | 64 heads | power | 1001 Filbert Street | +0.0 |
| outlier | 64 heads | log | 1001 Filbert Street | +3.3 |
| soft p8 | all heads | additive | 1001 Filbert Street | -3.4 |
| soft p8 | all heads | additive strong | 1001 Filbert Street | -3.0 |
| soft p8 | all heads | power | 1001 Filbert Street in Center City P | +1.6 |
| soft p8 | all heads | log | 1001 Filbert Street | -3.1 |
| soft p8 | 256 heads | additive | 1001 Filbert Street | -3.3 |
| soft p8 | 256 heads | additive strong | 1001 Filbert Street | -3.3 |
| soft p8 | 256 heads | power | 1001 Filbert Street | -14.0 |
| soft p8 | 256 heads | log | 1001 Filbert Street | -3.3 |
| soft p8 | 64 heads | additive | 1001 Filbert Street | -3.4 |
| soft p8 | 64 heads | additive strong | 1001 Filbert Street | -3.1 |
| soft p8 | 64 heads | power | 1001 Filbert Street | -5.4 |
| soft p8 | 64 heads | log | 1001 Filbert Street | -3.6 |
| soft p8 original (repro) | 1001 Filbert Street in Center City P | +4.5 |

**What is the symbol of the Saints from the headquarters location of Ten High's manufacturer called?** gold 'fleur - de-lis'; baseline 'Trapper'. Outlier clauses: 'The FVHS symbol is the Trapper,' (doc 6, up); '(also known as Die Lilien -- The Lilies),' (doc 20, supporting, up).

| arm | answer | margin |
|---|---|---|
| outlier | all heads | additive | The Trapper | -27.7 |
| outlier | all heads | additive strong | The Trapper | -28.0 |
| outlier | all heads | power | The Lilies | -26.9 |
| outlier | all heads | log | The Trapper | -27.7 |
| outlier | 256 heads | additive | The Trapper | -26.8 |
| outlier | 256 heads | additive strong | The Trapper | -27.4 |
| outlier | 256 heads | power | The Trapper | -35.9 |
| outlier | 256 heads | log | The Trapper | -26.8 |
| outlier | 64 heads | additive | The Trapper | -26.6 |
| outlier | 64 heads | additive strong | The Trapper | -27.1 |
| outlier | 64 heads | power | The Trapper | -21.9 |
| outlier | 64 heads | log | The Trapper | -26.6 |
| soft p8 | all heads | additive | The Trapper | -25.7 |
| soft p8 | all heads | additive strong | The Trapper | -25.1 |
| soft p8 | all heads | power | The Lilies | -5.8 |
| soft p8 | all heads | log | The Trapper | -25.7 |
| soft p8 | 256 heads | additive | The Trapper | -25.6 |
| soft p8 | 256 heads | additive strong | The Trapper | -25.7 |
| soft p8 | 256 heads | power | The Lilies (Die Lilien) | -9.4 |
| soft p8 | 256 heads | log | The Trapper | -25.6 |
| soft p8 | 64 heads | additive | The Trapper | -25.6 |
| soft p8 | 64 heads | additive strong | The Trapper | -25.7 |
| soft p8 | 64 heads | power | The Lilies (Die Lilien) | -14.4 |
| soft p8 | 64 heads | log | The Trapper | -25.6 |
| soft p8 original (repro) | The Lilies | -2.4 |

