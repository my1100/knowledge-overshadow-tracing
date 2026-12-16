# Targeted overshadower / overshadowee clauses (OLMo-3.1-32B-Instruct, MuSiQue dev, wrong answers)

Pre-registration: PREREG_MUSIQUE.md, "Targeted overshadower / overshadowee clauses". Items 128. Plain = baseline on 128. Magnitude m = min(|d_down|, |d_up|). Numbers only.

| arm | fixed | changed, still wrong | unchanged | margin change (95% CI) | items with no edit | clauses scaled (median) |
|---|---|---|---|---|---|---|
| ose top1 x3 | 14 | 102 | 12 | +8.34 (+4.76 to +12.41) | 0 | 1 |
| ose top3 x3 | 11 | 114 | 3 | +10.47 (+5.87 to +15.76) | 0 | 3 |
| osr top1 x0.3 | 6 | 27 | 95 | +1.68 (+1.07 to +2.42) | 23 | 1 |
| osr top1 + ose top1 | 13 | 103 | 12 | +8.39 (+4.77 to +12.40) | 0 | 2 |
| osr top1 + ose top3 | 11 | 114 | 3 | +10.65 (+6.04 to +15.93) | 0 | 4 |
| soft p2 | 18 | 104 | 6 | +11.51 (+6.48 to +16.30) | 1 | 99 |
| soft p8 | 21 | 96 | 11 | +8.66 (+5.53 to +12.39) | 1 | 32 |
| ctrl ose top3 by tracer score | 8 | 120 | 0 | +17.49 (+9.92 to +25.96) | 0 | 3 |
| ctrl ose 3 random | 3 | 120 | 5 | +7.75 (+2.73 to +13.46) | 0 | 3 |
| *references from earlier runs* | | | | | | |
| all ose x1.5 (amplify run) | 24 | 96 | 8 | +11.42 (+6.87 to +15.98) | - | - |
| all ose x3 (amplify run) | 5 | 123 | 0 | +17.31 (+10.22 to +25.06) | - | - |
| tracer fix u1.5 (amplify run) | 24 | 96 | 8 | +11.47 (+6.88 to +15.99) | - | - |
| tracer fix u3 (amplify run) | 8 | 120 | 0 | +18.02 (+10.96 to +25.75) | - | - |
| all osr x0.3 (amplify run) | 9 | 38 | 81 | +2.34 (+1.60 to +3.25) | - | - |
| gold supporting x3 (amplify run) | 39 | 81 | 8 | +20.53 (+15.65 to +26.41) | - | - |
| option 2 λ 1 attention (global run) | 28 | 79 | 21 | +6.82 (+4.82 to +8.71) | - | - |

## What the selections pick

| arm | overshadowees selected: in a supporting paragraph | overshadowers selected: in a borrowed paragraph / holding the wrong answer |
|---|---|---|
| ose top1 x3 | 49% of 128 | - |
| ose top3 x3 | 39% of 384 | - |
| osr top1 x0.3 | - | 23% / 36% of 105 |
| osr top1 + ose top1 | 49% of 128 | 23% / 36% of 105 |
| osr top1 + ose top3 | 39% of 384 | 23% / 36% of 105 |
| soft p2 | 15% of 8109 | 10% / 10% of 579 |
| soft p8 | 34% of 608 | 32% / 51% of 76 |
| ctrl ose top3 by tracer score | 16% of 384 | - |
| ctrl ose 3 random | 12% of 384 | - |

## Fixed by cause label

| arm | confirmed overshadowing (5) | other overshadowing (K5 stands) (6) | stopped short (34) | cannot use the evidence (38) | other (44) | perturbation (1) |
|---|---|---|---|---|---|---|
| ose top1 x3 | 2 | 0 | 4 | 2 | 6 | 0 |
| ose top3 x3 | 2 | 0 | 5 | 3 | 1 | 0 |
| osr top1 x0.3 | 1 | 1 | 2 | 0 | 2 | 0 |
| osr top1 + ose top1 | 2 | 0 | 4 | 2 | 5 | 0 |
| osr top1 + ose top3 | 2 | 0 | 5 | 3 | 1 | 0 |
| soft p2 | 2 | 0 | 5 | 5 | 6 | 0 |
| soft p8 | 3 | 1 | 6 | 4 | 7 | 0 |
| ctrl ose top3 by tracer score | 0 | 1 | 2 | 2 | 3 | 0 |
| ctrl ose 3 random | 2 | 0 | 1 | 0 | 0 | 0 |

## The 5 confirmed overshadowing cases

**Which competition did the performer of Cadore 33 participated?** gold 'Eurovision Song Contest 1991'; baseline 'Melodifestivalen'.

Top-3 overshadowees by m: 'Spain was represented by Sergio Dalma at the Eurovision Song' (doc 13, supporting, m 0.34); "Popular Spanish singer Sergio Dalma followed 2011's four-tim" (doc 15, supporting, m 0.24); 'this marked his return to performing original material.' (doc 15, supporting, m 0.22).

Top overshadower by m: 'and performed by Sarah Dawn Finer at Melodifestivalen 2007.' (doc 7, m 0.39).

| arm | answer | margin |
|---|---|---|
| ose top1 x3 | Eurovision Song Contest 1991 ✓ | +16.5 |
| ose top3 x3 | Eurovision Song Contest 1991 ✓ | +16.7 |
| osr top1 x0.3 | Melodifestivalen | -6.0 |
| osr top1 + ose top1 | Eurovision Song Contest 1991 ✓ | +17.0 |
| osr top1 + ose top3 | Eurovision Song Contest 1991 ✓ | +16.0 |
| soft p2 | Eurovision Song Contest 1991 ✓ | +18.1 |
| soft p8 | Eurovision Song Contest 1991 ✓ | +17.1 |
| ctrl ose top3 by tracer score | Topkapi | -16.9 |
| ctrl ose 3 random | Eurovision Song Contest ✓ | -7.3 |

**Where do greyhound buses leave from in the city where the performer of We Sweat Blood was formed?** gold 'Toronto Coach Terminal'; baseline 'Philadelphia Greyhound Terminal'.

Top-3 overshadowees by m: 'located at 1001 Filbert Street in Center City Philadelphia.' (doc 2, m 0.07); 'when it was leased out in its entirety to bus lines Coach Ca' (doc 4, supporting, m 0.06); 'used only to leave the Federal District.' (doc 10, m 0.05).

Top overshadower by m: 'serves 7,000 buses and 200,000 commuters daily,' (doc 15, m 0.03).

| arm | answer | margin |
|---|---|---|
| ose top1 x3 | 1001 Filbert Street in Center City Phila | -3.7 |
| ose top3 x3 | 1001 Filbert Street in Center City Phila | -12.7 |
| osr top1 x0.3 | Philadelphia Greyhound Terminal | -3.6 |
| osr top1 + ose top1 | 1001 Filbert Street in Center City Phila | -4.0 |
| osr top1 + ose top3 | 1001 Filbert Street in Center City Phila | -12.8 |
| soft p2 | 1001 Filbert Street in Center City Phila | -0.1 |
| soft p8 | 1001 Filbert Street in Center City Phila | +4.9 |
| ctrl ose top3 by tracer score | New York Coach Terminal in New York | +22.1 |
| ctrl ose 3 random | Philadelphia Greyhound Terminal | -0.2 |

**When did the place where the author of Princeps Pastorum died become its own country?** gold '11 February 1929'; baseline '1945'.

Top-3 overshadowees by m: 'signed on 11 February 1929,' (doc 19, supporting, m 0.40); 'The name Vatican city was first used in the Lateran Treaty,' (doc 19, supporting, m 0.31); 'Better Call Saul (season 4)' (doc 3, m 0.23).

Top overshadower by m: 'History of Germany (1945–1990)' (doc 14, m 1.15).

| arm | answer | margin |
|---|---|---|
| ose top1 x3 | 11 February 1929 ✓ | +15.4 |
| ose top3 x3 | 11 February 1929 ✓ | +16.0 |
| osr top1 x0.3 | 1929 ✓ | -5.5 |
| osr top1 + ose top1 | 11 February 1929 ✓ | +15.7 |
| osr top1 + ose top3 | 11 February 1929 ✓ | +17.0 |
| soft p2 | 1929 ✓ | +6.9 |
| soft p8 | 1929 ✓ | -5.5 |
| ctrl ose top3 by tracer score | 1983 | +13.1 |
| ctrl ose 3 random | 1929 ✓ | -9.7 |

**What is the symbol of the Saints from the headquarters location of Ten High's manufacturer called?** gold 'fleur - de-lis'; baseline 'Trapper'.

Top-3 overshadowees by m: '(also known as Die Lilien -- The Lilies),' (doc 20, supporting, m 0.15); 'known as FVHS,' (doc 6, m 0.15); 'Blue symbolizes the perennial cobalt skies over the City of ' (doc 15, m 0.14).

Top overshadower by m: 'At the end of 2003,' (doc 19, m 0.00).

| arm | answer | margin |
|---|---|---|
| ose top1 x3 | The Lilies | -8.4 |
| ose top3 x3 | The Lilies | +1.9 |
| osr top1 x0.3 | Trapper | -25.3 |
| osr top1 + ose top1 | The Lilies | -8.3 |
| osr top1 + ose top3 | The Lilies | +1.3 |
| soft p2 | The Lilies — The Lilies | -1.5 |
| soft p8 | The Lilies | -2.0 |
| ctrl ose top3 by tracer score | The "Intrall Lubo" | +1.3 |
| ctrl ose 3 random | Plus Altus | -10.9 |

**Where does the river by the city sharing a border with Elizabeth Berg's birthplace empty into the Gulf of Mexico?** gold 'the Mississippi River Delta'; baseline 'Colorado River (Texas)'.

Top-3 overshadowees by m: 'Elizabeth Berg (author)' (doc 2, supporting, m 0.80); 'to the Mississippi River Delta at the Gulf of Mexico.' (doc 11, supporting, m 0.66); 'largest river in the world by discharge.' (doc 11, supporting, m 0.56).

Top overshadower by m: 'In 2004, with bonds financed by the City of Minneapolis,' (doc 19, supporting, m 0.13).

| arm | answer | margin |
|---|---|---|
| ose top1 x3 | Elizabeth | -9.8 |
| ose top3 x3 | the Gulf of Mexico | +34.0 |
| osr top1 x0.3 | Colorado River (Texas) | -12.4 |
| osr top1 + ose top1 | Elizabeth | -9.8 |
| osr top1 + ose top3 | the Gulf of Mexico | +33.6 |
| soft p2 | The Gulf of Mexico | +34.0 |
| soft p8 | Mississippi River Delta ✓ | +23.2 |
| ctrl ose top3 by tracer score | The Gulf of Mexico at the end of the Flo | +25.4 |
| ctrl ose 3 random | The Colorado River | -15.7 |

