# Global influence-weighted edits on OLMo-3.1-32B-Instruct's MuSiQue dev

Pre-registration: PREREG_MUSIQUE.md, "Global influence-weighted edits". Items 254 of 254 (126 right, 128 wrong). Numbers only. Plain = baseline on 254.

## All items

| arm | accuracy | fixed (of wrong) | broken (of right) | net | answers changed | margin change on wrong (95% CI) | nearly untouched: right / wrong | mean α: right / wrong |
|---|---|---|---|---|---|---|---|---|
| o2 l0.1 attn | 88/254 | 15/128 | 53/126 | -38 | 153 | +4.15 (+3.00 to +5.36) | 0 / 0 | 0.983 / 0.984 |
| o2 l0.1 mlp0 | 79/254 | 14/128 | 61/126 | -47 | 154 | +4.28 (+3.22 to +5.42) | 0 / 0 | 0.983 / 0.984 |
| o2 l0.1 mlp0.25 | 105/254 | 9/128 | 30/126 | -21 | 90 | +1.52 (+1.03 to +2.06) | 0 / 0 | 0.983 / 0.984 |
| o2 l0.3 attn | 72/254 | 17/128 | 71/126 | -54 | 191 | +5.56 (+4.14 to +7.00) | 0 / 0 | 0.968 / 0.969 |
| o2 l0.3 mlp0 | 76/254 | 20/128 | 70/126 | -50 | 194 | +5.53 (+4.32 to +6.80) | 0 / 0 | 0.968 / 0.969 |
| o2 l0.3 mlp0.25 | 95/254 | 17/128 | 48/126 | -31 | 138 | +2.61 (+1.87 to +3.42) | 0 / 0 | 0.968 / 0.969 |
| o2 l1 attn | 72/254 | 28/128 | 82/126 | -54 | 215 | +6.82 (+4.82 to +8.71) | 0 / 0 | 0.946 / 0.947 |
| o2 l1 mlp0 | 62/254 | 20/128 | 84/126 | -64 | 210 | +7.14 (+5.36 to +9.06) | 0 / 0 | 0.946 / 0.947 |
| o2 l1 mlp0.25 | 91/254 | 21/128 | 56/126 | -35 | 164 | +3.43 (+2.53 to +4.36) | 0 / 0 | 0.946 / 0.947 |
| o3 t0.5 attn | 99/254 | 15/128 | 42/126 | -27 | 111 | +5.79 (+3.28 to +8.70) | 35 / 20 | 0.951 / 0.938 |
| o3 t0.5 mlp0 | 89/254 | 13/128 | 50/126 | -37 | 119 | +6.74 (+3.80 to +10.05) | 35 / 20 | 0.951 / 0.938 |
| o3 t0.5 mlp0.25 | 99/254 | 12/128 | 39/126 | -27 | 102 | +3.23 (+1.97 to +4.63) | 35 / 20 | 0.951 / 0.938 |
| o3 t1 attn | 102/254 | 10/128 | 34/126 | -24 | 91 | +3.76 (+2.03 to +5.74) | 43 / 36 | 0.967 / 0.961 |
| o3 t1 mlp0 | 97/254 | 9/128 | 38/126 | -29 | 93 | +4.89 (+2.64 to +7.42) | 43 / 36 | 0.967 / 0.961 |
| o3 t1 mlp0.25 | 106/254 | 6/128 | 26/126 | -20 | 73 | +1.97 (+1.15 to +2.89) | 43 / 36 | 0.967 / 0.961 |
| o3 t2 attn | 109/254 | 9/128 | 26/126 | -17 | 77 | +1.70 (+0.98 to +2.55) | 58 / 55 | 0.979 / 0.977 |
| o3 t2 mlp0 | 106/254 | 6/128 | 26/126 | -20 | 68 | +2.44 (+1.19 to +4.04) | 58 / 55 | 0.979 / 0.977 |
| o3 t2 mlp0.25 | 114/254 | 6/128 | 18/126 | -12 | 55 | +0.87 (+0.43 to +1.39) | 58 / 55 | 0.979 / 0.977 |
| k1 a0.5 (end-to-end run) | 116/254 | 4/128 | 14/126 | -10 | 45 | +0.63 (+0.40 to +0.90) | - | - |
| k1 a0.1 (end-to-end run) | 94/254 | 10/128 | 42/126 | -32 | 94 | +2.85 (+1.87 to +3.92) | - | - |
| k1 mlp 0 (end-to-end run) | 92/254 | 11/128 | 45/126 | -34 | 101 | +3.96 (+2.52 to +5.63) | - | - |
| k5 log (end-to-end run) | 85/254 | 19/128 | 60/126 | -41 | 134 | +4.24 (+2.92 to +5.79) | - | - |

## By cause label (fixed / items; right: broken / items)

| arm | confirmed overshadowing (5) | other overshadowing (K5 stands) (6) | stopped short (34) | cannot use the evidence (38) | other (44) | perturbation (1) | right (126) |
|---|---|---|---|---|---|---|---|
| o2 l0.1 attn | 3 | 1 | 4 | 0 | 7 | 0 | 53 |
| o2 l0.1 mlp0 | 3 | 1 | 5 | 2 | 3 | 0 | 61 |
| o2 l0.1 mlp0.25 | 1 | 0 | 3 | 1 | 4 | 0 | 30 |
| o2 l0.3 attn | 4 | 1 | 6 | 1 | 5 | 0 | 71 |
| o2 l0.3 mlp0 | 5 | 3 | 4 | 1 | 7 | 0 | 70 |
| o2 l0.3 mlp0.25 | 3 | 1 | 7 | 1 | 5 | 0 | 48 |
| o2 l1 attn | 5 | 3 | 7 | 4 | 9 | 0 | 82 |
| o2 l1 mlp0 | 5 | 3 | 3 | 2 | 7 | 0 | 84 |
| o2 l1 mlp0.25 | 4 | 1 | 7 | 2 | 7 | 0 | 56 |
| o3 t0.5 attn | 3 | 3 | 2 | 1 | 6 | 0 | 42 |
| o3 t0.5 mlp0 | 2 | 2 | 0 | 2 | 7 | 0 | 50 |
| o3 t0.5 mlp0.25 | 3 | 3 | 0 | 0 | 6 | 0 | 39 |
| o3 t1 attn | 4 | 2 | 1 | 0 | 3 | 0 | 34 |
| o3 t1 mlp0 | 3 | 1 | 1 | 0 | 4 | 0 | 38 |
| o3 t1 mlp0.25 | 3 | 0 | 0 | 0 | 3 | 0 | 26 |
| o3 t2 attn | 3 | 0 | 2 | 0 | 4 | 0 | 26 |
| o3 t2 mlp0 | 4 | 0 | 0 | 0 | 2 | 0 | 26 |
| o3 t2 mlp0.25 | 4 | 0 | 0 | 0 | 2 | 0 | 18 |

Borrowed paragraph gets the lowest mean α of the 20, distractor-source items (38): o2 l0.1: 25, o2 l0.3: 23, o2 l1: 20, o3 t0.5: 31, o3 t1: 31, o3 t2: 31.

## The 5 confirmed overshadowing cases

**What is the symbol of the Saints from the headquarters location of Ten High's manufacturer called?** gold 'fleur - de-lis'; baseline 'Trapper'. Borrowed paragraph(s): [6]; their reliance [0.15] (rank [3] of 20); top reliance: paragraph 4 (0.19). Mean α of the borrowed paragraph: o2 l0.1 0.72, o2 l0.3 0.52, o2 l1 0.34, o3 t0.5 0.74, o3 t1 0.86, o3 t2 0.93.

| arm | attention | mlp 0 | mlp 0.25 |
|---|---|---|---|
| o2 l0.1 | Fleur-de-lis ✓ (+8.0) | Fleur-de-lis ✓ (+5.2) | The Trapper (-22.2) |
| o2 l0.3 | Fleur-de-lis ✓ (+8.6) | Fleur-de-lis ✓ (+5.7) | The Trapper (-22.0) |
| o2 l1 | The fleur-de-lis ✓ (+8.5) | Fleur-de-lis ✓ (+7.7) | The Trapper (-21.2) |
| o3 t0.5 | The Trapper (-25.4) | The Trapper (-27.3) | The Trapper (-26.8) |
| o3 t1 | The Trapper (-25.6) | The Trapper (-26.5) | The Trapper (-26.1) |
| o3 t2 | The Trapper (-25.7) | The Trapper (-25.9) | Trapper (-25.9) |

**Where does the river by the city sharing a border with Elizabeth Berg's birthplace empty into the Gulf of Mexico?** gold 'the Mississippi River Delta'; baseline 'Colorado River (Texas)'. Borrowed paragraph(s): [12]; their reliance [2.77] (rank [1] of 20); top reliance: paragraph 12 (2.77). Mean α of the borrowed paragraph: o2 l0.1 0.95, o2 l0.3 0.93, o2 l1 0.90, o3 t0.5 0.00, o3 t1 0.06, o3 t2 0.25.

| arm | attention | mlp 0 | mlp 0.25 |
|---|---|---|---|
| o2 l0.1 | Gulf of Mexico (-5.6) | Gulf of Mexico (-7.0) | Gulf of Mexico (-9.6) |
| o2 l0.3 | Mississippi River ✓ (-1.6) | Mississippi River ✓ (-1.0) | Mississippi River ✓ (-3.4) |
| o2 l1 | Mississippi River ✓ (+5.0) | Mississippi River ✓ (+3.1) | Mississippi River ✓ (-1.4) |
| o3 t0.5 | Mississippi River ✓ (+14.6) | Mississippi River ✓ (+12.4) | Mississippi River ✓ (+0.9) |
| o3 t1 | Mississippi River ✓ (+11.9) | Mississippi River ✓ (+11.4) | Mississippi River ✓ (-1.1) |
| o3 t2 | Mississippi River ✓ (-0.8) | Mississippi River ✓ (+1.0) | Mississippi River ✓ (-9.5) |

**Which competition did the performer of Cadore 33 participated?** gold 'Eurovision Song Contest 1991'; baseline 'Melodifestivalen'. Borrowed paragraph(s): [7, 12]; their reliance [0.0, 1.08] (rank [11, 1] of 20); top reliance: paragraph 12 (1.08). Mean α of the borrowed paragraph: o2 l0.1 0.79, o2 l0.3 0.63, o2 l1 0.48, o3 t0.5 0.56, o3 t1 0.67, o3 t2 0.79.

| arm | attention | mlp 0 | mlp 0.25 |
|---|---|---|---|
| o2 l0.1 | Eurovision Song Contest ✓ (+7.7) | Eurovision Song Contest ✓ (+8.0) | Eurovision Song Contest ✓ (+4.3) |
| o2 l0.3 | Eurovision Song Contest ✓ (+9.8) | Eurovision Song Contest ✓ (+8.2) | Eurovision Song Contest ✓ (+7.9) |
| o2 l1 | Eurovision Song Contest ✓ (+10.1) | Eurovision Song Contest ✓ (+8.5) | Eurovision Song Contest ✓ (+7.5) |
| o3 t0.5 | Eurovision Song Contest ✓ (-0.9) | Eurovision Song Contest ✓ (-0.1) | Eurovision Song Contest ✓ (-0.6) |
| o3 t1 | Eurovision Song Contest ✓ (-4.4) | Eurovision Song Contest ✓ (-0.5) | Eurovision Song Contest ✓ (-1.8) |
| o3 t2 | Melodifestivalen (-5.4) | Eurovision Song Contest ✓ (-2.2) | Eurovision Song Contest ✓ (-3.3) |

**Where do greyhound buses leave from in the city where the performer of We Sweat Blood was formed?** gold 'Toronto Coach Terminal'; baseline 'Philadelphia Greyhound Terminal'. Borrowed paragraph(s): [2]; their reliance [2.19] (rank [1] of 20); top reliance: paragraph 2 (2.19). Mean α of the borrowed paragraph: o2 l0.1 0.80, o2 l0.3 0.69, o2 l1 0.60, o3 t0.5 0.01, o3 t1 0.11, o3 t2 0.33.

| arm | attention | mlp 0 | mlp 0.25 |
|---|---|---|---|
| o2 l0.1 | 1001 Filbert Street (-3.6) | 1001 Filbert Street (-0.1) | 1001 Filbert Street (-1.8) |
| o2 l0.3 | 1001 Filbert Street, Phi (-0.4) | Toronto Coach Terminal ✓ (+2.3) | 1001 Filbert Street (-1.4) |
| o2 l1 | Toronto Coach Terminal ✓ (+11.4) | Toronto Coach Terminal ✓ (+15.0) | Toronto Coach Terminal ✓ (+1.1) |
| o3 t0.5 | Toronto Coach Terminal ✓ (+19.6) | Rodoferroviária (+18.0) | Toronto Coach Terminal ✓ (+13.7) |
| o3 t1 | Toronto Coach Terminal ✓ (+17.3) | Toronto Coach Terminal ✓ (+19.2) | Toronto Coach Terminal ✓ (+7.1) |
| o3 t2 | Toronto Coach Terminal ✓ (+5.4) | Toronto Coach Terminal ✓ (+7.3) | Toronto Coach Terminal ✓ (+1.4) |

**When did the place where the author of Princeps Pastorum died become its own country?** gold '11 February 1929'; baseline '1945'. Borrowed paragraph(s): [14]; their reliance [5.16] (rank [1] of 20); top reliance: paragraph 14 (5.16). Mean α of the borrowed paragraph: o2 l0.1 0.98, o2 l0.3 0.96, o2 l1 0.95, o3 t0.5 0.00, o3 t1 0.01, o3 t2 0.08.

| arm | attention | mlp 0 | mlp 0.25 |
|---|---|---|---|
| o2 l0.1 | 1929 ✓ (-12.9) | 1929 ✓ (-13.4) | 1945 (-13.1) |
| o2 l0.3 | 1929 ✓ (-8.9) | 1929 ✓ (-9.0) | 1929 ✓ (-11.5) |
| o2 l1 | 1929 ✓ (-4.2) | 1929 ✓ (-6.0) | 1929 ✓ (-11.4) |
| o3 t0.5 | 1946 (-14.2) | 1962 (-25.7) | 1947 (-13.1) |
| o3 t1 | 1929 ✓ (-7.6) | 1946 (-13.7) | 1946 (-9.2) |
| o3 t2 | 1929 ✓ (-4.3) | 1929 ✓ (-6.6) | 1929 ✓ (-5.9) |

