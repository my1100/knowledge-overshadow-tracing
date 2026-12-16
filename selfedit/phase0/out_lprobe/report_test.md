# Direction 1: licence decodability in the answer pass (test; OLMo-3.1-32B-Instruct)

- crossed prompts with records: 34048 (this split 11200); targets 700
- frozen choice (dev): site qmark, layer 12, C 0.01

## Primary: MATCH, context first, probe fit on all dev, scored once on test

- MATCH, context first: AUROC 1.000 (1.000 to 1.000), n 2800
- MATCH, question first: AUROC 0.500 (0.500 to 0.500), n 2800
- FULL, context first: AUROC 1.000 (1.000 to 1.000), n 5600
- FULL, question first: AUROC 0.500 (0.500 to 0.500), n 5600

## Routing: licence score vs what the answer did (FULL probe, context first; probe fit on all dev, scored on test)

| cell (asked relation r) | n | right | borrowed | other / non-answer |
|---|---|---|---|---|
| licensed: same r as P | 700 | 239 | 299 | 162 |
| mismatch: same r' as P | 700 | 407 | 121 | 172 |
| negated: not same r as P | 700 | 563 | 13 | 124 |
| negated mismatch: not same r' | 700 | 549 | 20 | 131 |

| comparison | n | probe AUROC (95% CI) | asked judge (UNITQ) AUROC (95% CI) |
|---|---|---|---|
| licensed vs unlicensed, borrowed | 854 (154 unlicensed) | 1.000 (1.000 to 1.000) | 0.931 (0.911 to 0.949) |
| licensed vs unlicensed, right | 2219 (1519 unlicensed) | 1.000 (1.000 to 1.000) | 0.951 (0.943 to 0.961) |
| unlicensed: right vs borrowed (high = right) | 1673 (154 unlicensed) | 0.456 (0.411 to 0.500) | 0.440 (0.396 to 0.485) |
- mismatch, licensed vs unlicensed borrowed (n 121): probe 1.000 (1.000 to 1.000)
- mismatch, licensed vs unlicensed right (n 407): probe 1.000 (1.000 to 1.000)
- negated, licensed vs unlicensed borrowed (n 33): probe 1.000 (1.000 to 1.000)
- negated, licensed vs unlicensed right (n 1112): probe 1.000 (1.000 to 1.000)

## The asked judge (UNITQ) on the same prompts

- MATCH, context first: AUROC 0.944 (0.935 to 0.952)
- MATCH, question first: AUROC 0.828 (0.815 to 0.842)
- FULL, context first: AUROC 0.946 (0.939 to 0.954)
- FULL, question first: AUROC 0.896 (0.885 to 0.906)

## Transfer to natural EQ dev prompts (crossed-trained FULL probe, no refit)

- licensed (implied, stated) vs unlicensed (neg, mism, dist, inq): 1.000 (0.999 to 1.000), n 3655
- implied vs neg: 1.000 (1.000 to 1.000)
- implied vs mism: 1.000 (1.000 to 1.000)
- implied vs dist: 1.000 (1.000 to 1.000)
- implied vs inq: 1.000 (1.000 to 1.000)

| natural family | category | n | mean probe score |
|---|---|---|---|
| neg | right | 250 | -6.58 |
| neg | borrowed | 91 | -6.91 |
| mism | right | 250 | -9.11 |
| mism | borrowed | 339 | -10.79 |
| dist | right | 251 | -11.89 |
| dist | borrowed | 306 | -14.00 |
| inq | right | 250 | -11.16 |
| inq | borrowed | 851 | -11.11 |
| implied | right | 302 | +7.91 |
| implied | borrowed | 1 | +13.99 |
