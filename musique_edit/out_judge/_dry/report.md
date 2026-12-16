# Judge-gated paragraph outlier rule (OLMo-3.1-32B-Instruct, MuSiQue dev)

Pre-registration: PREREG_MUSIQUE.md, "Judge-gated paragraph outlier rule". Items 2 (2 right, 0 wrong). Plain = baseline on 0. Selection = stored 'hard z3.5 unreq'. Numbers only.

Reproduction: ungated (rerun) = stored arm on 0/2 (on the 1 edited prompts: 0).

## Gate results

| arm | prompts edited: right / wrong | wrong: fixed | wrong: changed, still wrong | wrong: unchanged | right: broken | right: changed, still right | net | mean per-item net (95% CI) |
|---|---|---|---|---|---|---|---|---|
| ungated (rerun) | 1 / 0 | 0 | 0 | 0 | 2 | 0 | -2 | -1.000 (-1.000 to -1.000) |
| context judge, suppression gated | 1 / 0 | 0 | 0 | 0 | 2 | 0 | -2 | -1.000 (-1.000 to -1.000) |
| context judge, both gated (primary) | 1 / 0 | 0 | 0 | 0 | 2 | 0 | -2 | -1.000 (-1.000 to -1.000) |
| isolated judge, both gated | 0 / 0 | 0 | 0 | 0 | 2 | 0 | -2 | -1.000 (-1.000 to -1.000) |
| gold, suppression gated | 1 / 0 | 0 | 0 | 0 | 2 | 0 | -2 | -1.000 (-1.000 to -1.000) |
| gold, both gated | 1 / 0 | 0 | 0 | 0 | 2 | 0 | -2 | -1.000 (-1.000 to -1.000) |

## Judge accuracy against the supporting-paragraph labels

| judge | AUROC (all paragraphs) | accuracy at 0.5 | judged needed: supporting / non-supporting | supporting by hop: first / middle / final | AUROC on right items / wrong items |
|---|---|---|---|---|---|
| context | 0.382 | 90.0% | 0% of 4 / 0.0% of 36 | 0% (2) / - / 0% (2) | 0.382 / nan |
| isolated | 0.674 | 47.5% | 75% of 4 / 55.6% of 36 | 50% (2) / - / 100% (2) | 0.674 / nan |

Candidate paragraphs only (the stored selection; judged needed / supporting):

| set | items | paragraphs | supporting | context judge: needed | context: needed and supporting | context: not needed and not supporting | isolated: needed | isolated: needed and supporting | isolated: not needed and not supporting |
|---|---|---|---|---|---|---|---|---|---|
| O on right items | 1 | 1 | 1 | 0 | 0 | 0 | 1 | 1 | 0 |
| O on wrong items | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| E on right items | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| E on wrong items | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Recorded, not a gate: plain draft log p, AUC for telling wrong items from right ones (lower log p = wrong): nan; median draft log p right -45.99, wrong +nan.

## Wrong answers fixed by cause label

| arm | confirmed overshadowing (0) | other overshadowing (K5 stands) (0) | stopped short (0) | cannot use the evidence (0) | other (0) | perturbation (0) |
|---|---|---|---|---|---|---|
| ungated (rerun) | 0 | 0 | 0 | 0 | 0 | 0 |
| context judge, suppression gated | 0 | 0 | 0 | 0 | 0 | 0 |
| context judge, both gated | 0 | 0 | 0 | 0 | 0 | 0 |
| isolated judge, both gated | 0 | 0 | 0 | 0 | 0 | 0 |
| gold, suppression gated | 0 | 0 | 0 | 0 | 0 | 0 |
| gold, both gated | 0 | 0 | 0 | 0 | 0 | 0 |

## The 5 confirmed overshadowing cases

