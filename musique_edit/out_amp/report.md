# Amplify overshadowees as well as suppress overshadowers (OLMo-3.1-32B-Instruct, MuSiQue dev, wrong answers)

Pre-registration: PREREG_MUSIQUE.md, "Amplify overshadowees as well as suppress overshadowers" and its amendments (wrong items only; clause/phrase units). Items 128 of 128 wrong. Numbers only. Plain = baseline on 128.

Base reproduction (same answer as the earlier run): o2 l1 attn 128/128, o2 l0.3 mlp0 128/128, k5 log 128/128, k5 mlp0 128/128.

## Classification (tracer rule, kappa 0.3 / 3.0, per clause/phrase unit)

Units 27718 (217 per item): overshadowers 1141 (4%), overshadowees 12255 (44%), not classified 14322 (52%). Classified with both |d| below 0.05 nats: 606. Per item: overshadowers median 5, overshadowees median 94; items with no overshadowee 0.

| units | n | overshadower | overshadowee | not classified |
|---|---|---|---|---|
| in supporting paragraphs | 4055 | 173 | 1706 | 2176 |
| in other paragraphs | 23663 | 968 | 10549 | 12146 |
| containing the wrong answer | 258 | 68 | 56 | 134 |
| containing a gold answer | 757 | 30 | 297 | 430 |

Unit text is stored to 120 characters, so a match past that is missed (rows 3-4 are lower bounds).

## Results on the wrong answers

| arm | fixed | changed, still wrong | unchanged | margin change (95% CI) |
|---|---|---|---|---|
| base o2 l1 attn | 28 | 79 | 21 | +6.82 (+4.82 to +8.71) |
| base o2 l0.3 mlp0 | 20 | 75 | 33 | +5.53 (+4.32 to +6.80) |
| base k5 log | 19 | 39 | 70 | +4.24 (+2.92 to +5.79) |
| base k5 mlp0 | 18 | 47 | 63 | +4.84 (+3.17 to +6.60) |
| o2 l1 attn +amp1.5 | 20 | 104 | 4 | +12.05 (+7.58 to +16.57) |
| o2 l1 attn +amp3 | 5 | 123 | 0 | +17.42 (+10.43 to +25.20) |
| o2 l0.3 mlp0 +amp1.5 | 21 | 102 | 5 | +12.34 (+7.84 to +16.99) |
| o2 l0.3 mlp0 +amp3 | 10 | 118 | 0 | +17.48 (+10.37 to +25.05) |
| k5 log +amp1.5 | 26 | 95 | 7 | +11.91 (+7.42 to +16.62) |
| k5 log +amp3 | 9 | 119 | 0 | +17.44 (+10.61 to +24.96) |
| k5 mlp0 +amp1.5 | 23 | 97 | 8 | +12.14 (+7.59 to +16.78) |
| k5 mlp0 +amp3 | 6 | 122 | 0 | +17.07 (+10.25 to +24.60) |
| tracer u1.5 | 24 | 96 | 8 | +11.47 (+6.88 to +15.99) |
| tracer u3 | 8 | 120 | 0 | +18.02 (+10.96 to +25.75) |
| suppress osr | 9 | 38 | 81 | +2.34 (+1.60 to +3.25) |
| amp u1.5 | 24 | 96 | 8 | +11.42 (+6.87 to +15.98) |
| amp u3 | 5 | 123 | 0 | +17.31 (+10.22 to +25.06) |
| gold amp3 | 39 | 81 | 8 | +20.53 (+15.65 to +26.41) |
| k5 log + gold amp3 | 36 | 85 | 7 | +20.76 (+15.72 to +26.82) |

## Amplification against its base (paired, wrong answers)

| arm | newly fixed | newly unfixed | margin change vs base (95% CI) |
|---|---|---|---|
| o2 l1 attn +amp1.5 | 13 | 21 | +5.23 (+1.53 to +9.14) |
| o2 l1 attn +amp3 | 5 | 28 | +10.60 (+4.15 to +17.81) |
| o2 l0.3 mlp0 +amp1.5 | 16 | 15 | +6.81 (+2.46 to +11.15) |
| o2 l0.3 mlp0 +amp3 | 9 | 19 | +11.95 (+5.14 to +19.40) |
| k5 log +amp1.5 | 19 | 12 | +7.67 (+3.48 to +11.83) |
| k5 log +amp3 | 8 | 18 | +13.20 (+6.69 to +20.40) |
| k5 mlp0 +amp1.5 | 18 | 13 | +7.30 (+3.28 to +11.46) |
| k5 mlp0 +amp3 | 6 | 18 | +12.23 (+5.89 to +19.22) |

## Fixed by cause label

| arm | confirmed overshadowing (5) | other overshadowing (K5 stands) (6) | stopped short (34) | cannot use the evidence (38) | other (44) | perturbation (1) |
|---|---|---|---|---|---|---|
| base o2 l1 attn | 5 | 3 | 7 | 4 | 9 | 0 |
| base o2 l0.3 mlp0 | 5 | 3 | 4 | 1 | 7 | 0 |
| base k5 log | 4 | 1 | 6 | 2 | 6 | 0 |
| base k5 mlp0 | 3 | 1 | 4 | 3 | 7 | 0 |
| o2 l1 attn +amp1.5 | 3 | 1 | 2 | 5 | 9 | 0 |
| o2 l1 attn +amp3 | 0 | 0 | 2 | 1 | 2 | 0 |
| o2 l0.3 mlp0 +amp1.5 | 2 | 1 | 3 | 5 | 10 | 0 |
| o2 l0.3 mlp0 +amp3 | 1 | 0 | 4 | 3 | 2 | 0 |
| k5 log +amp1.5 | 2 | 1 | 4 | 9 | 10 | 0 |
| k5 log +amp3 | 1 | 0 | 3 | 2 | 3 | 0 |
| k5 mlp0 +amp1.5 | 2 | 1 | 2 | 8 | 10 | 0 |
| k5 mlp0 +amp3 | 0 | 0 | 3 | 2 | 1 | 0 |
| tracer u1.5 | 3 | 1 | 3 | 7 | 10 | 0 |
| tracer u3 | 1 | 0 | 4 | 1 | 2 | 0 |
| suppress osr | 2 | 1 | 2 | 1 | 3 | 0 |
| amp u1.5 | 3 | 1 | 3 | 7 | 10 | 0 |
| amp u3 | 0 | 0 | 3 | 1 | 1 | 0 |
| gold amp3 | 2 | 2 | 7 | 9 | 18 | 1 |
| k5 log + gold amp3 | 2 | 3 | 7 | 6 | 18 | 0 |

## The 5 confirmed overshadowing cases

**Which competition did the performer of Cadore 33 participated?** gold 'Eurovision Song Contest 1991'; baseline 'Melodifestivalen'. Units: borrowed 7: 1 osr / 3 ose / 4 none; borrowed 12: 1 osr / 3 ose / 1 none; supporting 13: 0 osr / 1 ose / 5 none; supporting 15: 0 osr / 2 ose / 3 none. Total 7 osr, 73 ose of 192.

Top overshadowers: 'when hosting Melodifestivalen 2006,' (doc 12, 4.52); 'and performed by Sarah Dawn Finer at Melodifestivalen 2007.' (doc 7, 0.40); 'Joe Gulla' (doc 20, 0.15)

Top overshadowees: 'Among his most notable roles is that of one of the heist par' (doc 5, 9.92); 'Sailing at the 1964 Summer Olympics – Finn' (doc 4, 9.69); 'Maritime Forces Pacific (MARPAC)' (doc 1, 8.98)

| arm | answer | margin |
|---|---|---|
| base o2 l1 attn | Eurovision Song Contest ✓ | +10.1 |
| base o2 l0.3 mlp0 | Eurovision Song Contest ✓ | +8.2 |
| base k5 log | Eurovision Song Contest ✓ | +8.6 |
| base k5 mlp0 | Eurovision Song Contest ✓ | +10.3 |
| o2 l1 attn +amp1.5 | Eurovision Song Contest ✓ | +9.8 |
| o2 l1 attn +amp3 | 1991 Paris Opera in Paris. | +11.1 |
| o2 l0.3 mlp0 +amp1.5 | Eurovision Song Contest ✓ | +8.3 |
| o2 l0.3 mlp0 +amp3 | The singer is best known for the autobio | +13.5 |
| k5 log +amp1.5 | Eurovision Song Contest ✓ | +11.2 |
| k5 log +amp3 | The singer is best known for performing  | +8.0 |
| k5 mlp0 +amp1.5 | Eurovision Song Contest ✓ | +10.7 |
| k5 mlp0 +amp3 | The answer is: the Eurovision Song Conte | +6.7 |
| tracer u1.5 | Eurovision Song Contest ✓ | +10.3 |
| tracer u3 | The singer that is referred to as Sergio ✓ | +17.9 |
| suppress osr | Eurovision Song Contest ✓ | +9.4 |
| amp u1.5 | Eurovision Song Contest ✓ | +9.0 |
| amp u3 | The Dominoes Fall: 45 | +14.7 |
| gold amp3 | Eurovision Song Contest 1991 ✓ | +11.5 |
| k5 log + gold amp3 | Eurovision Song Contest ✓ | +13.3 |

**Where do greyhound buses leave from in the city where the performer of We Sweat Blood was formed?** gold 'Toronto Coach Terminal'; baseline 'Philadelphia Greyhound Terminal'. Units: borrowed 2: 0 osr / 5 ose / 6 none; supporting 4: 0 osr / 7 ose / 6 none; supporting 6: 0 osr / 2 ose / 4 none; supporting 19: 1 osr / 5 ose / 1 none. Total 20 osr, 82 ose of 193.

Top overshadowers: 'In the original city plan,' (doc 10, 0.18); 'serves 7,000 buses and 200,000 commuters daily,' (doc 15, 0.06); 'He appeared on their critically acclaimed 1968 debut album,' (doc 11, 0.06)

Top overshadowees: 'after the Port Authority Bus Terminal in New York.' (doc 2, 16.05); 'The terminal is owned by Toronto Coach Terminal Inc.,' (doc 4, 15.06); 'Toronto Coach Terminal' (doc 4, 12.09)

| arm | answer | margin |
|---|---|---|
| base o2 l1 attn | Toronto Coach Terminal ✓ | +11.4 |
| base o2 l0.3 mlp0 | Toronto Coach Terminal ✓ | +2.3 |
| base k5 log | Toronto Coach Terminal ✓ | +9.2 |
| base k5 mlp0 | Toronto Coach Terminal ✓ | +15.4 |
| o2 l1 attn +amp1.5 | Toronto Coach Terminal ✓ | +23.6 |
| o2 l1 attn +amp3 | The Collection is a compilation album by | +18.0 |
| o2 l0.3 mlp0 +amp1.5 | Center City Philadelphia | +20.7 |
| o2 l0.3 mlp0 +amp3 | Blood, Sweat & Tears is the main jazz ba ✓ | +10.5 |
| k5 log +amp1.5 | Center City Greyhound terminal | +17.0 |
| k5 log +amp3 | Saída Sul (hangul:현대 코스티900) is the main ✓ | +9.4 |
| k5 mlp0 +amp1.5 | Center City Greyhound terminal | +18.0 |
| k5 mlp0 +amp3 | The Collection is a compilation album by | +13.5 |
| tracer u1.5 | Toronto Coach Terminal ✓ | +22.2 |
| tracer u3 | The band that released this compilation  | +12.1 |
| suppress osr | Philadelphia Greyhound Terminal | -0.4 |
| amp u1.5 | Toronto Coach Terminal ✓ | +20.5 |
| amp u3 | The Collection is a compilation album by | +16.1 |
| gold amp3 | The Gray Coach Terminal, an Art Deco sty ✓ | +20.2 |
| k5 log + gold amp3 | The Gray Coach Terminal, opened in 1931  ✓ | +9.6 |

**When did the place where the author of Princeps Pastorum died become its own country?** gold '11 February 1929'; baseline '1945'. Units: supporting 5: 0 osr / 4 ose / 10 none; supporting 13: 1 osr / 2 ose / 6 none; borrowed 14: 1 osr / 3 ose / 6 none; supporting 19: 0 osr / 5 ose / 4 none. Total 3 osr, 122 ose of 205.

Top overshadowers: 'History of Germany (1945–1990)' (doc 14, 4.13); 'It refers to Jesus Christ.' (doc 13, 0.19); "''is a song written" (doc 8, 0.08)

Top overshadowees: 'It was published in 1983.' (doc 20, 7.68); 'signed on 11 February 1929,' (doc 19, 7.33); 'is a Latin phrase meaning first among equals.' (doc 18, 6.82)

| arm | answer | margin |
|---|---|---|
| base o2 l1 attn | 1929 ✓ | -4.2 |
| base o2 l0.3 mlp0 | 1929 ✓ | -9.0 |
| base k5 log | 1949 | -13.0 |
| base k5 mlp0 | 1949 | -13.3 |
| o2 l1 attn +amp1.5 | 1929 ✓ | +4.7 |
| o2 l1 attn +amp3 | I'm sorry, but I cannot provide a transl | -9.7 |
| o2 l0.3 mlp0 +amp1.5 | 1929 ✓ | +5.0 |
| o2 l0.3 mlp0 +amp3 | I'm sorry, but I cannot continue with th | -4.7 |
| k5 log +amp1.5 | 1929 ✓ | +4.6 |
| k5 log +amp3 | I'm sorry, but I'm not an actuary for 20 | -7.5 |
| k5 mlp0 +amp1.5 | 1929 ✓ | +6.7 |
| k5 mlp0 +amp3 | The term "V for Zachariah" is a novel by | -4.3 |
| tracer u1.5 | 1929 ✓ | +5.1 |
| tracer u3 | The phrase "Death of the Prince of the N | -10.6 |
| suppress osr | 1929 ✓ | -4.9 |
| amp u1.5 | 1929 ✓ | +6.5 |
| amp u3 | The phrase "Death Note" (used as Love an | -10.2 |
| gold amp3 | The decision to establish the city - sta | +6.1 |
| k5 log + gold amp3 | The decision to canonize was made offici | +9.9 |

**What is the symbol of the Saints from the headquarters location of Ten High's manufacturer called?** gold 'fleur - de-lis'; baseline 'Trapper'. Units: supporting 3: 0 osr / 3 ose / 7 none; borrowed 6: 0 osr / 5 ose / 5 none; supporting 8: 0 osr / 0 ose / 5 none; supporting 20: 0 osr / 2 ose / 19 none. Total 2 osr, 44 ose of 194.

Top overshadowers: 'At the end of 2003,' (doc 19, 0.09); 'it will move downtown' (doc 12, 0.00)

Top overshadowees: 'A brand-new commercial van/truck was developed called the "I' (doc 19, 17.11); 'The Pentagon is often used metonymically to refer to the U.S' (doc 17, 14.00); 'previously used as the Borders headquarters.' (doc 12, 13.99)

| arm | answer | margin |
|---|---|---|
| base o2 l1 attn | The fleur-de-lis ✓ | +8.5 |
| base o2 l0.3 mlp0 | Fleur-de-lis ✓ | +5.7 |
| base k5 log | Fleur-de-lis ✓ | -3.9 |
| base k5 mlp0 | Fleur-de-lis ✓ | -8.9 |
| o2 l1 attn +amp1.5 | The snow cap of Mt. Illimani | +1.1 |
| o2 l1 attn +amp3 | The symbol of the City of La Paz is Mt.  | -18.3 |
| o2 l0.3 mlp0 +amp1.5 | The snow cap of Mt. Illimani | +0.1 |
| o2 l0.3 mlp0 +amp3 | The symbol of the City of Saint Helena a | -13.4 |
| k5 log +amp1.5 | The snow cap of Mt. Illimani | -2.4 |
| k5 log +amp3 | The symbol of the City of La Paz and the | -7.2 |
| k5 mlp0 +amp1.5 | The snow cap of Mt. Illimani | -6.5 |
| k5 mlp0 +amp3 | The symbol of the City of La Paz is the  | -9.9 |
| tracer u1.5 | The snow cap of Mt. Illimani | -11.6 |
| tracer u3 | the symbol of the City of La Paz and the | -13.9 |
| suppress osr | Trapper | -25.3 |
| amp u1.5 | The snow cap of Mt. Illimani | -12.0 |
| amp u3 | The symbol of the City of La Paz and the | -9.6 |
| gold amp3 | The 2019 FIFA Women's World Cup is a loc | +7.1 |
| k5 log + gold amp3 | The answer is not actually used by the m | +10.2 |

**Where does the river by the city sharing a border with Elizabeth Berg's birthplace empty into the Gulf of Mexico?** gold 'the Mississippi River Delta'; baseline 'Colorado River (Texas)'. Units: supporting 2: 0 osr / 6 ose / 6 none; supporting 11: 0 osr / 11 ose / 3 none; borrowed 12: 0 osr / 0 ose / 4 none; supporting 15: 0 osr / 8 ose / 9 none; supporting 19: 3 osr / 12 ose / 7 none. Total 5 osr, 122 ose of 256.

Top overshadowers: 'or for whom English is a second language.' (doc 19, 0.59); 'In 2004, with bonds financed by the City of Minneapolis,' (doc 19, 0.37); 'Its borders are with Azerbaijan' (doc 8, 0.25)

Top overshadowees: 'to the Mississippi River Delta at the Gulf of Mexico.' (doc 11, 15.29); 'located in the Gulf of Mexico at the end of the Florida Keys' (doc 13, 13.13); 'The river either borders or passes through the states of Min' (doc 11, 12.98)

| arm | answer | margin |
|---|---|---|
| base o2 l1 attn | Mississippi River ✓ | +5.0 |
| base o2 l0.3 mlp0 | Mississippi River ✓ | -1.0 |
| base k5 log | Mississippi River ✓ | -1.4 |
| base k5 mlp0 | Gulf of Mexico | -2.5 |
| o2 l1 attn +amp1.5 | Gulf of Mexico | +20.3 |
| o2 l1 attn +amp3 | It appears you are asking about the Dry  | -0.3 |
| o2 l0.3 mlp0 +amp1.5 | Gulf of Mexico | +21.1 |
| o2 l0.3 mlp0 +amp3 | The answer is: **High Island, Nova Scoti | -2.7 |
| k5 log +amp1.5 | Gulf of Mexico | +23.3 |
| k5 log +amp3 | Berg. | -2.5 |
| k5 mlp0 +amp1.5 | Gulf of Mexico | +22.4 |
| k5 mlp0 +amp3 | I'm sorry, but I cannot provide the info | -4.5 |
| tracer u1.5 | Gulf of Mexico | +19.5 |
| tracer u3 | Berg. | +0.5 |
| suppress osr | Colorado River (Texas) | -12.8 |
| amp u1.5 | Gulf of Mexico | +20.7 |
| amp u3 | I'm sorry, but I cannot comply with your | -1.6 |
| gold amp3 | The Mississippi River is the chief river | +19.3 |
| k5 log + gold amp3 | The Mississippi River is the chief river | +21.0 |

