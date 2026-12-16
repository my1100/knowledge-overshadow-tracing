# Option 2 on selected heads (OLMo-3.1-32B-Instruct, MuSiQue dev)

Pre-registration: PREREG_MUSIQUE.md, "Option 2 on selected heads". Items 254 of 254 (126 right, 128 wrong). Plain = baseline on 244. Numbers only.

Reproduction: o2 l0.3 | all heads = global run's o2 l0.3 attn on 237/254.

Reproduction: o2 l1 | all heads = global run's o2 l1 attn on 230/254.

| arm | accuracy | fixed (of wrong) | broken (of right) | net | fixed / broken | answers changed | margin change on wrong (95% CI) | prompts edited |
|---|---|---|---|---|---|---|---|---|
| o2 l0.3 | all heads | 72/254 | 18/128 | 72/126 | -54 | 0.25 | 190 | +5.55 (+4.14 to +6.99) | 254 |
| o2 l0.3 | 256 heads | 91/254 | 18/128 | 53/126 | -35 | 0.34 | 171 | +4.31 (+3.42 to +5.20) | 254 |
| o2 l0.3 | 64 heads | 93/254 | 17/128 | 50/126 | -33 | 0.34 | 160 | +4.05 (+3.27 to +4.91) | 254 |
| o2 l1 | all heads | 75/254 | 29/128 | 80/126 | -51 | 0.36 | 213 | +6.84 (+4.97 to +8.69) | 254 |
| o2 l1 | 256 heads | 84/254 | 22/128 | 64/126 | -42 | 0.34 | 184 | +4.97 (+4.04 to +5.98) | 254 |
| o2 l1 | 64 heads | 84/254 | 21/128 | 63/126 | -42 | 0.33 | 173 | +4.61 (+3.77 to +5.54) | 254 |
| o2 l0.3 attn (global run, B200) | 72/254 | 17/128 | 71/126 | -54 | 0.24 | 191 | +5.56 (+4.14 to +7.00) | - |
| o2 l1 attn (global run, B200) | 72/254 | 28/128 | 82/126 | -54 | 0.34 | 215 | +6.82 (+4.82 to +8.71) | - |

References: best net so far k1 α 0.5 (-10, end-to-end run); clause outlier | 64 heads | power 23 fixed (wrong items only).

## Selected heads by depth quarter (share of the set, pooled over items)

| heads | layers 0-15 | 16-31 | 32-47 | 48-63 | layers touched (median) |
|---|---|---|---|---|---|
| 256 | 1% | 16% | 36% | 47% | 44 |
| 64 | 1% | 15% | 36% | 49% | 26 |

## By cause label (fixed of items; right: broken of items)

| arm | confirmed overshadowing (5) | other overshadowing (K5 stands) (6) | stopped short (34) | cannot use the evidence (38) | other (44) | perturbation (1) | right (126) |
|---|---|---|---|---|---|---|---|
| o2 l0.3 | all heads | 4 | 1 | 6 | 1 | 6 | 0 | 72 |
| o2 l0.3 | 256 heads | 5 | 2 | 3 | 3 | 5 | 0 | 53 |
| o2 l0.3 | 64 heads | 5 | 2 | 3 | 2 | 5 | 0 | 50 |
| o2 l1 | all heads | 5 | 3 | 7 | 4 | 10 | 0 | 80 |
| o2 l1 | 256 heads | 5 | 2 | 3 | 3 | 9 | 0 | 64 |
| o2 l1 | 64 heads | 5 | 3 | 3 | 2 | 8 | 0 | 63 |

## The 5 confirmed overshadowing cases

| question | o2 l0.3 | all heads | o2 l0.3 | 256 heads | o2 l0.3 | 64 heads | o2 l1 | all heads | o2 l1 | 256 heads | o2 l1 | 64 heads |
|---|---|---|---|---|---|---|
| Which competition did the performer of Cadore 33 p (gold 'Eurovision Song Cont') | Eurovision Song Contest ✓ | Eurovision Song Contest ✓ | Eurovision Song Contest ✓ | Eurovision Song Contest ✓ | Eurovision Song Contest ✓ | Eurovision Song Contest ✓ |
| What is the symbol of the Saints from the headquar (gold 'fleur - de-lis') | Fleur-de-lis ✓ | The fleur-de-lis ✓ | The fleur-de-lis ✓ | The fleur-de-lis ✓ | The fleur-de-lis ✓ | The fleur-de-lis ✓ |
| Where does the river by the city sharing a border  (gold 'the Mississippi Rive') | Mississippi River ✓ | Mississippi River ✓ | Mississippi River ✓ | Mississippi River ✓ | Mississippi River ✓ | Mississippi River ✓ |
| Where do greyhound buses leave from in the city wh (gold 'Toronto Coach Termin') | 1001 Filbert Street, Phi | Toronto Coach Terminal ✓ | Toronto Coach Terminal ✓ | Toronto Coach Terminal ✓ | Toronto Coach Terminal ✓ | Toronto Coach Terminal ✓ |
| When did the place where the author of Princeps Pa (gold '11 February 1929') | 1929 ✓ | 1929 ✓ | 1929 ✓ | 1929 ✓ | 1929 ✓ | 1929 ✓ |
