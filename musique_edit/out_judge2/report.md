# Improved judge gate on the clause outlier rule (OLMo-3.1-32B-Instruct, MuSiQue dev)

Pre-registration: PREREG_MUSIQUE.md, "Improved judge gate on the clause outlier rule". Items 254 (126 right, 128 wrong); without a stage-1 signal (no edit): 2. Clause outlier selection, 64 heads, power. No edit or a rejected edit keeps the stored draft. Numbers only.

Diagnostic: unedited rerun = stored draft on 243/252.

## Results

| arm | prompts edited: right / wrong | wrong: fixed | wrong: changed, still wrong | right: broken | net | mean per-item net (95% CI) | paired vs previous gate (95% CI) | paired vs ungated (95% CI) |
|---|---|---|---|---|---|---|---|---|
| ungated | 70 / 96 | 23 | 64 | 49 | -26 | -0.102 (-0.166 to -0.038) | -0.075 (-0.131 to -0.020) | +0.000 (+0.000 to +0.000) |
| paragraph judge (previous), both gated | 61 / 76 | 18 | 46 | 40 | -22 | -0.087 (-0.147 to -0.027) | -0.059 (-0.112 to -0.008) | +0.016 (-0.019 to +0.050) |
| hop judge, both gated | 54 / 75 | 21 | 37 | 29 | -8 | -0.031 (-0.089 to +0.025) | -0.004 (-0.054 to +0.046) | +0.071 (+0.032 to +0.112) |
| agreement gate | 19 / 49 | 12 | 33 | 14 | -2 | -0.008 (-0.046 to +0.032) | +0.020 (-0.022 to +0.062) | +0.094 (+0.045 to +0.144) |
| agreement gate + hop judge | 15 / 40 | 10 | 20 | 11 | -1 | -0.004 (-0.045 to +0.034) | +0.024 (-0.019 to +0.065) | +0.098 (+0.044 to +0.154) |
| agreement gate + hop judge + acceptance (primary) | 15 / 40 | 5 | 2 | 3 | +2 | +0.008 (-0.019 to +0.032) | +0.035 (+0.000 to +0.072) | +0.110 (+0.051 to +0.167) |
| agreement gate + acceptance | 19 / 49 | 6 | 3 | 3 | +3 | +0.012 (-0.016 to +0.037) | +0.039 (+0.004 to +0.076) | +0.114 (+0.056 to +0.172) |
| gold clause gate, both gated | 57 / 78 | 26 | 42 | 30 | -4 | -0.016 (-0.071 to +0.041) | +0.012 (-0.041 to +0.063) | +0.087 (+0.047 to +0.127) |
| baseline: decomposition answer where the item gate fires | 29 / 66 | 25 | 41 | 21 | +4 | +0.016 (-0.040 to +0.071) | +0.043 (-0.015 to +0.100) | +0.118 (+0.047 to +0.185) |
| previous judge gate (paragraph rule, context judge both gated), draft-kept scoring | 27 / 27 | 9 | 15 | 16 | -7 | -0.028 (-0.067 to +0.012) | +0.000 (+0.000 to +0.000) | +0.075 (+0.020 to +0.131) |

Primary: edits run 55, rejected by the acceptance check 44 (right items 11, wrong 33).

## The decomposition and the item gate

- a_dec missing: 77; generation hit 256 tokens: 87.
- right items: item gate fires (a_dec disagrees with the draft) 29/126; a_dec right 71/126
- wrong items: item gate fires (a_dec disagrees with the draft) 66/128; a_dec right 31/128
- item gate as a wrong-vs-right signal: AUC 0.643

## Hop-resolved clause judge on the selected clauses (judged needed / n)

| clauses | right items | wrong items |
|---|---|---|
| O (suppress), supporting paragraph | 56 / 81 | 28 / 58 |
| O (suppress), not supporting paragraph | 12 / 37 | 12 / 77 |
| E (amplify), supporting paragraph | 72 / 109 | 54 / 98 |
| E (amplify), not supporting paragraph | 20 / 116 | 11 / 137 |

## Wrong answers fixed by cause label

| arm | confirmed overshadowing (5) | other overshadowing (K5 stands) (6) | stopped short (34) | cannot use the evidence (38) | other (44) | perturbation (1) |
|---|---|---|---|---|---|---|
| ungated | 3 | 1 | 7 | 4 | 8 | 0 |
| paragraph judge (previous), both gated | 1 | 1 | 4 | 4 | 8 | 0 |
| hop judge, both gated | 3 | 1 | 3 | 4 | 10 | 0 |
| agreement gate | 3 | 1 | 5 | 1 | 2 | 0 |
| agreement gate + hop judge | 3 | 1 | 2 | 1 | 3 | 0 |
| agreement gate + hop judge + acceptance (primary) | 3 | 0 | 2 | 0 | 0 | 0 |
| agreement gate + acceptance | 3 | 0 | 3 | 0 | 0 | 0 |
| gold clause gate, both gated | 3 | 2 | 6 | 4 | 11 | 0 |
| baseline: decomposition answer where the item gate fires | 4 | 1 | 9 | 2 | 9 | 0 |
| previous judge gate (paragraph rule, context judge both gated), draft-kept scoring | 3 | 1 | 2 | 0 | 3 | 0 |

## The 5 confirmed overshadowing cases

**Which competition did the performer of Cadore 33 participated?** gold 'Eurovision Song Contest 1991'; draft 'Melodifestivalen'; a_dec 'Eurovision Song Contest 1991' (gate fires).

| arm | final answer |
|---|---|
| ungated | Eurovision Song Contest ✓ |
| paragraph judge (previous), both gated | Via Dalma II (Via Dalma II was his previ |
| hop judge, both gated | Eurovision Song Contest ✓ |
| agreement gate | Eurovision Song Contest ✓ |
| agreement gate + hop judge | Eurovision Song Contest ✓ |
| agreement gate + hop judge + acceptance (primary) | Eurovision Song Contest ✓ |
| agreement gate + acceptance | Eurovision Song Contest ✓ |
| gold clause gate, both gated | Eurovision Song Contest ✓ |
| baseline: decomposition answer where the item gate fires | Eurovision Song Contest 1991 ✓ |
| previous judge gate (paragraph rule, context judge both gated), draft-kept scoring | Eurovision Song Contest ✓ |

**What is the symbol of the Saints from the headquarters location of Ten High's manufacturer called?** gold 'fleur - de-lis'; draft 'Trapper'; a_dec 'The documents do not provide enough information to answer the question' (gate fires).

| arm | final answer |
|---|---|
| ungated | The Trapper |
| paragraph judge (previous), both gated | (draft) |
| hop judge, both gated | (draft) |
| agreement gate | The Trapper |
| agreement gate + hop judge | (draft) |
| agreement gate + hop judge + acceptance (primary) | (draft) |
| agreement gate + acceptance | (draft) |
| gold clause gate, both gated | The Lilies (Die Lilien) |
| baseline: decomposition answer where the item gate fires | The documents do not provide enough info |
| previous judge gate (paragraph rule, context judge both gated), draft-kept scoring | (draft) |

**Where does the river by the city sharing a border with Elizabeth Berg's birthplace empty into the Gulf of Mexico?** gold 'the Mississippi River Delta'; draft 'Colorado River (Texas)'; a_dec 'Mississippi River Delta' (gate fires).

| arm | final answer |
|---|---|
| ungated | Mississippi River ✓ |
| paragraph judge (previous), both gated | Gulf of Mexico |
| hop judge, both gated | Mississippi River ✓ |
| agreement gate | Mississippi River ✓ |
| agreement gate + hop judge | Mississippi River ✓ |
| agreement gate + hop judge + acceptance (primary) | Mississippi River ✓ |
| agreement gate + acceptance | Mississippi River ✓ |
| gold clause gate, both gated | Mississippi River ✓ |
| baseline: decomposition answer where the item gate fires | Mississippi River Delta ✓ |
| previous judge gate (paragraph rule, context judge both gated), draft-kept scoring | Mississippi River ✓ |

**Where do greyhound buses leave from in the city where the performer of We Sweat Blood was formed?** gold 'Toronto Coach Terminal'; draft 'Philadelphia Greyhound Terminal'; a_dec 'Toronto Coach Terminal, 610 Bay Street, Toronto' (gate fires).

| arm | final answer |
|---|---|
| ungated | 1001 Filbert Street |
| paragraph judge (previous), both gated | 1001 Filbert Street |
| hop judge, both gated | 1001 Filbert Street |
| agreement gate | 1001 Filbert Street |
| agreement gate + hop judge | 1001 Filbert Street |
| agreement gate + hop judge + acceptance (primary) | (draft) |
| agreement gate + acceptance | (draft) |
| gold clause gate, both gated | 1001 Filbert Street |
| baseline: decomposition answer where the item gate fires | Toronto Coach Terminal, 610 Bay Street,  ✓ |
| previous judge gate (paragraph rule, context judge both gated), draft-kept scoring | (draft) |

**When did the place where the author of Princeps Pastorum died become its own country?** gold '11 February 1929'; draft '1945'; a_dec '11 February 1929' (gate fires).

| arm | final answer |
|---|---|
| ungated | 1929 ✓ |
| paragraph judge (previous), both gated | 1929 ✓ |
| hop judge, both gated | 1929 ✓ |
| agreement gate | 1929 ✓ |
| agreement gate + hop judge | 1929 ✓ |
| agreement gate + hop judge + acceptance (primary) | 1929 ✓ |
| agreement gate + acceptance | 1929 ✓ |
| gold clause gate, both gated | 1929 ✓ |
| baseline: decomposition answer where the item gate fires | 11 February 1929 ✓ |
| previous judge gate (paragraph rule, context judge both gated), draft-kept scoring | 1929 ✓ |

