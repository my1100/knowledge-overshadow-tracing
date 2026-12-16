items 254 (right 126, wrong 128)

## 0. Noise floor: plain rerun vs stored baseline answer

- right: plain differs from baseline on 5; of those, plain is right on 1
- wrong: plain differs from baseline on 5; of those, plain is right on 1
- an arm's 'broken'/'fixed' on items where plain != baseline with NO edit applied:
  - ungated (rerun): unedited items 167; counted broken 0, counted fixed 0
  - context judge, both gated: unedited items 200; counted broken 2, counted fixed 0
  - gold, both gated: unedited items 216; counted broken 4, counted fixed 1

## 1. Where breaks and fixes come from, by what was actually edited

| arm | kind of edit | right items edited | broken | wrong items edited | fixed |
|---|---|---|---|---|---|
| ungated (rerun) | E only, all edits label-correct | 4 | 0 | 10 | 5 |
| ungated (rerun) | E only, amplifies a non-supporting par. | 7 | 2 | 10 | 0 |
| ungated (rerun) | O only, all edits label-correct | 1 | 0 | 4 | 2 |
| ungated (rerun) | O only, suppresses a supporting par. | 6 | 5 | 8 | 1 |
| ungated (rerun) | O+E, all edits label-correct | 2 | 1 | 4 | 2 |
| ungated (rerun) | O+E, amplifies a non-supporting par. | 1 | 0 | 5 | 0 |
| ungated (rerun) | O+E, suppresses a supporting par. | 4 | 2 | 2 | 1 |
| ungated (rerun) | O+E, suppresses a supporting par., amplifies a non-supporting par. | 16 | 16 | 3 | 0 |
| context judge, both gated | E only, all edits label-correct | 7 | 0 | 9 | 5 |
| context judge, both gated | E only, amplifies a non-supporting par. | 8 | 4 | 3 | 0 |
| context judge, both gated | O only, all edits label-correct | 0 | 0 | 10 | 2 |
| context judge, both gated | O only, suppresses a supporting par. | 7 | 7 | 3 | 1 |
| context judge, both gated | O+E, all edits label-correct | 1 | 1 | 2 | 1 |
| context judge, both gated | O+E, suppresses a supporting par., amplifies a non-supporting par. | 4 | 4 | 0 | 0 |
| gold, both gated | E only, all edits label-correct | 8 | 0 | 12 | 5 |
| gold, both gated | O only, all edits label-correct | 2 | 0 | 10 | 2 |
| gold, both gated | O+E, all edits label-correct | 2 | 1 | 4 | 2 |

## 2. Unit level: the judge on candidate O paragraphs under other decision rules (labels only, no outcomes)

Protect = keep an O paragraph out of suppression. Wanted: protect supporting O (right items), release non-supporting O (wrong items).

| rule | right items: supporting O protected (of n) | wrong items: non-supporting O released (of n) | wrong items: supporting O protected (of n) |
|---|---|---|---|
| context s >= 0.5 | 16 of 28 | 14 of 15 | 10 of 13 |
| context s >= 0.3 | 24 of 28 | 7 of 15 | 11 of 13 |
| context s >= 0.2 | 26 of 28 | 4 of 15 | 13 of 13 |
| context s >= 0.1 | 27 of 28 | 2 of 15 | 13 of 13 |
| context s >= 0.05 | 28 of 28 | 0 of 15 | 13 of 13 |
| context rank in top 2 of the prompt | 16 of 28 | 12 of 15 | 11 of 13 |
| context rank in top 3 of the prompt | 20 of 28 | 9 of 15 | 11 of 13 |
| context rank in top 4 of the prompt | 22 of 28 | 7 of 15 | 11 of 13 |
| context rank in top 5 of the prompt | 24 of 28 | 7 of 15 | 11 of 13 |
| max(context, isolated) >= 0.5 | 20 of 28 | 13 of 15 | 10 of 13 |
| max(context, isolated) >= 0.2 | 28 of 28 | 3 of 15 | 13 of 13 |
| contains the draft answer | 15 of 28 | 5 of 15 | 9 of 13 |

Judge score of O paragraphs (context): right & supporting median 0.53 (n 28); wrong & non-supporting median 0.35 (n 15); wrong & supporting median 0.80 (n 13)

## 3. Item level: is the draft wrong? AUC (wrong vs right; 0.5 = none), 95% bootstrap

- plain draft log p (lower = wrong): AUC 0.57 (0.50 to 0.64)
- no paragraph judged needed contains the draft (1/0): AUC 0.55 (0.49 to 0.61)
- max context score over paragraphs containing the draft (lower = wrong; none = 0): AUC 0.57 (0.50 to 0.64)
- context score of the highest-reliance paragraph (lower = wrong): AUC 0.58 (0.52 to 0.66)
- reliance-weighted context score, r > 0 (lower = wrong): AUC 0.63 (0.57 to 0.70)
- number of paragraphs judged needed (fewer = wrong): AUC 0.57 (0.50 to 0.64)
- max context score in the prompt (lower = wrong): AUC 0.63 (0.56 to 0.69)
- sum of context scores (lower = wrong): AUC 0.55 (0.48 to 0.63)
- draft appears in no paragraph (1/0): AUC 0.52 (0.47 to 0.58)

Draft found in a paragraph: right 99/126, wrong 95/128
Draft found in a paragraph judged needed: right 76/126, wrong 64/128

## 4. Item-level gates on the stored arms (edit let through only if the gate fires; else the draft stands)

| edit | gate | edits let through: right / wrong | fixed | broken | net |
|---|---|---|---|---|---|
| ungated (rerun) | none (unedited items = stored draft) | 41 / 46 | 11 | 26 | -15 |
| ungated (rerun) | draft is in no paragraph judged needed | 29 / 30 | 6 | 18 | -12 |
| ungated (rerun) | highest-reliance paragraph judged not needed | 16 / 29 | 7 | 13 | -6 |
| ungated (rerun) | draft log p below the median | 34 / 38 | 7 | 23 | -16 |
| ungated (rerun) | edited answer is in a paragraph judged needed | 14 / 17 | 7 | 9 | -2 |
| ungated (rerun) | edited answer in a needed paragraph and draft is not | 7 / 6 | 4 | 5 | -1 |
| context judge, both gated | none (unedited items = stored draft) | 27 / 27 | 9 | 16 | -7 |
| context judge, both gated | draft is in no paragraph judged needed | 20 / 19 | 6 | 13 | -7 |
| context judge, both gated | highest-reliance paragraph judged not needed | 14 / 21 | 7 | 12 | -5 |
| context judge, both gated | draft log p below the median | 24 / 23 | 7 | 15 | -8 |
| context judge, both gated | edited answer is in a paragraph judged needed | 9 / 9 | 6 | 6 | +0 |
| context judge, both gated | edited answer in a needed paragraph and draft is not | 4 / 4 | 4 | 4 | +0 |
