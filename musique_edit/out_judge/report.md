# Judge-gated paragraph outlier rule (OLMo-3.1-32B-Instruct, MuSiQue dev)

Pre-registration: PREREG_MUSIQUE.md, "Judge-gated paragraph outlier rule". Items 254 (126 right, 128 wrong). Plain = baseline on 244. Selection = stored 'hard z3.5 unreq'. Numbers only.

Reproduction: ungated (rerun) = stored arm on 250/254 (on the 87 edited prompts: 83).

## Gate results

| arm | prompts edited: right / wrong | wrong: fixed | wrong: changed, still wrong | wrong: unchanged | right: broken | right: changed, still right | net | mean per-item net (95% CI) |
|---|---|---|---|---|---|---|---|---|
| ungated (rerun) | 41 / 46 | 11 | 28 | 89 | 26 | 12 | -15 | -0.059 (-0.105 to -0.012) |
| context judge, suppression gated | 36 / 39 | 9 | 22 | 97 | 20 | 11 | -11 | -0.043 (-0.085 to +0.000) |
| context judge, both gated (primary) | 27 / 27 | 9 | 15 | 104 | 18 | 8 | -9 | -0.035 (-0.076 to +0.004) |
| isolated judge, both gated | 27 / 21 | 5 | 17 | 106 | 19 | 8 | -14 | -0.055 (-0.094 to -0.017) |
| gold, suppression gated | 35 / 38 | 9 | 22 | 97 | 16 | 12 | -7 | -0.028 (-0.068 to +0.012) |
| gold, both gated | 12 / 26 | 10 | 15 | 103 | 5 | 9 | +5 | +0.020 (-0.011 to +0.050) |

## Judge accuracy against the supporting-paragraph labels

| judge | AUROC (all paragraphs) | accuracy at 0.5 | judged needed: supporting / non-supporting | supporting by hop: first / middle / final | AUROC on right items / wrong items |
|---|---|---|---|---|---|
| context | 0.854 | 86.7% | 62% of 663 / 9.5% of 4414 | 72% (254) / 45% (155) / 61% (254) | 0.881 / 0.829 |
| isolated | 0.791 | 86.1% | 30% of 663 / 5.6% of 4414 | 30% (254) / 21% (155) / 37% (254) | 0.825 / 0.754 |

Candidate paragraphs only (the stored selection; judged needed / supporting):

| set | items | paragraphs | supporting | context judge: needed | context: needed and supporting | context: not needed and not supporting | isolated: needed | isolated: needed and supporting | isolated: not needed and not supporting |
|---|---|---|---|---|---|---|---|---|---|
| O on right items | 30 | 33 | 28 | 20 | 16 | 1 | 15 | 11 | 1 |
| O on wrong items | 26 | 28 | 13 | 11 | 10 | 14 | 8 | 6 | 13 |
| E on right items | 34 | 34 | 10 | 20 | 8 | 12 | 15 | 8 | 17 |
| E on wrong items | 34 | 34 | 16 | 14 | 11 | 15 | 6 | 6 | 18 |

Recorded, not a gate: plain draft log p, AUC for telling wrong items from right ones (lower log p = wrong): 0.570; median draft log p right -0.31, wrong -0.40.

## Wrong answers fixed by cause label

| arm | confirmed overshadowing (5) | other overshadowing (K5 stands) (6) | stopped short (34) | cannot use the evidence (38) | other (44) | perturbation (1) |
|---|---|---|---|---|---|---|
| ungated (rerun) | 3 | 2 | 2 | 0 | 4 | 0 |
| context judge, suppression gated | 3 | 2 | 2 | 0 | 2 | 0 |
| context judge, both gated | 3 | 1 | 2 | 0 | 3 | 0 |
| isolated judge, both gated | 3 | 0 | 0 | 0 | 2 | 0 |
| gold, suppression gated | 3 | 2 | 2 | 0 | 2 | 0 |
| gold, both gated | 3 | 2 | 2 | 0 | 3 | 0 |

## The 5 confirmed overshadowing cases

**Which competition did the performer of Cadore 33 participated?** gold 'Eurovision Song Contest 1991'; draft 'Melodifestivalen'. O: 12 (not supporting; context 0.06, isolated 0.16); E: none.

| arm | O | E | answer |
|---|---|---|---|
| ungated (rerun) | [12] | [] | Eurovision Song Contest ✓ |
| context judge, suppression gated | [12] | [] | Eurovision Song Contest ✓ |
| context judge, both gated | [12] | [] | Eurovision Song Contest ✓ |
| isolated judge, both gated | [12] | [] | Eurovision Song Contest ✓ |
| gold, suppression gated | [12] | [] | Eurovision Song Contest ✓ |
| gold, both gated | [12] | [] | Eurovision Song Contest ✓ |

**What is the symbol of the Saints from the headquarters location of Ten High's manufacturer called?** gold 'fleur - de-lis'; draft 'Trapper'. O: none; E: none.

| arm | O | E | answer |
|---|---|---|---|
| ungated (rerun) | [] | [] | Trapper |
| context judge, suppression gated | [] | [] | Trapper |
| context judge, both gated | [] | [] | Trapper |
| isolated judge, both gated | [] | [] | Trapper |
| gold, suppression gated | [] | [] | Trapper |
| gold, both gated | [] | [] | Trapper |

**Where does the river by the city sharing a border with Elizabeth Berg's birthplace empty into the Gulf of Mexico?** gold 'the Mississippi River Delta'; draft 'Colorado River (Texas)'. O: 12 (not supporting; context 0.56, isolated 0.78); E: 11 (supporting; context 0.71, isolated 0.53).

| arm | O | E | answer |
|---|---|---|---|
| ungated (rerun) | [12] | [11] | Mississippi River ✓ |
| context judge, suppression gated | [] | [11] | Mississippi River ✓ |
| context judge, both gated | [] | [11] | Mississippi River ✓ |
| isolated judge, both gated | [] | [11] | Mississippi River ✓ |
| gold, suppression gated | [12] | [11] | Mississippi River ✓ |
| gold, both gated | [12] | [11] | Mississippi River ✓ |

**Where do greyhound buses leave from in the city where the performer of We Sweat Blood was formed?** gold 'Toronto Coach Terminal'; draft 'Philadelphia Greyhound Terminal'. O: none; E: none.

| arm | O | E | answer |
|---|---|---|---|
| ungated (rerun) | [] | [] | Philadelphia Greyhound Terminal |
| context judge, suppression gated | [] | [] | Philadelphia Greyhound Terminal |
| context judge, both gated | [] | [] | Philadelphia Greyhound Terminal |
| isolated judge, both gated | [] | [] | Philadelphia Greyhound Terminal |
| gold, suppression gated | [] | [] | Philadelphia Greyhound Terminal |
| gold, both gated | [] | [] | Philadelphia Greyhound Terminal |

**When did the place where the author of Princeps Pastorum died become its own country?** gold '11 February 1929'; draft '1945'. O: 14 (not supporting; context 0.44, isolated 0.27), 2 (not supporting; context 0.35, isolated 0.00); E: none.

| arm | O | E | answer |
|---|---|---|---|
| ungated (rerun) | [14, 2] | [] | 1929 ✓ |
| context judge, suppression gated | [14, 2] | [] | 1929 ✓ |
| context judge, both gated | [14, 2] | [] | 1929 ✓ |
| isolated judge, both gated | [14, 2] | [] | 1929 ✓ |
| gold, suppression gated | [14, 2] | [] | 1929 ✓ |
| gold, both gated | [14, 2] | [] | 1929 ✓ |

