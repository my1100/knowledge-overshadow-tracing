# Direction 1: licence decodability in the answer pass (dev; OLMo-3.1-32B-Instruct)

- crossed prompts with records: 34048 (this split 22848); targets 1428

## Grouped 5-fold CV AUROC by site and layer (C = 0.01, dev)


### MATCH, context first (n = 5712, licensed 2856)

| layer | clause_end | partner_last | q_subj_last | qmark | last |
|---|---|---|---|---|---|
| 0 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| 4 | 0.500 | 0.500 | 0.615 | 0.997 | 0.968 |
| 8 | 0.500 | 0.500 | 0.746 | 1.000 | 0.999 |
| 12 | 0.500 | 0.500 | 0.888 | 1.000 | 1.000 |
| 16 | 0.500 | 0.500 | 0.970 | 1.000 | 1.000 |
| 20 | 0.500 | 0.500 | 0.990 | 1.000 | 1.000 |
| 24 | 0.500 | 0.500 | 0.998 | 1.000 | 1.000 |
| 28 | 0.500 | 0.500 | 0.999 | 1.000 | 1.000 |
| 32 | 0.500 | 0.500 | 1.000 | 1.000 | 0.999 |
| 36 | 0.500 | 0.500 | 1.000 | 1.000 | 0.998 |
| 40 | 0.500 | 0.500 | 1.000 | 1.000 | 0.998 |
| 44 | 0.500 | 0.500 | 1.000 | 1.000 | 0.996 |
| 48 | 0.500 | 0.500 | 1.000 | 1.000 | 0.993 |
| 52 | 0.500 | 0.500 | 1.000 | 1.000 | 0.990 |
| 56 | 0.500 | 0.500 | 0.999 | 1.000 | 0.986 |
| 60 | 0.500 | 0.500 | 0.999 | 1.000 | 0.983 |
| 64 | 0.500 | 0.500 | 0.999 | 1.000 | 0.979 |

### MATCH, question first (n = 5712, licensed 2856)

| layer | clause_end | partner_last | q_subj_last | qmark | last |
|---|---|---|---|---|---|
| 0 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| 4 | 0.989 | 0.793 | 0.500 | 0.500 | 0.972 |
| 8 | 1.000 | 0.932 | 0.500 | 0.500 | 0.999 |
| 12 | 1.000 | 0.983 | 0.500 | 0.500 | 1.000 |
| 16 | 1.000 | 0.996 | 0.500 | 0.500 | 1.000 |
| 20 | 1.000 | 0.997 | 0.500 | 0.500 | 1.000 |
| 24 | 1.000 | 0.998 | 0.500 | 0.500 | 1.000 |
| 28 | 1.000 | 0.998 | 0.500 | 0.500 | 1.000 |
| 32 | 1.000 | 0.998 | 0.500 | 0.500 | 1.000 |
| 36 | 1.000 | 0.997 | 0.500 | 0.500 | 0.999 |
| 40 | 1.000 | 0.995 | 0.500 | 0.500 | 0.998 |
| 44 | 1.000 | 0.994 | 0.500 | 0.500 | 0.997 |
| 48 | 1.000 | 0.992 | 0.500 | 0.500 | 0.995 |
| 52 | 1.000 | 0.988 | 0.500 | 0.500 | 0.993 |
| 56 | 1.000 | 0.985 | 0.500 | 0.500 | 0.990 |
| 60 | 1.000 | 0.980 | 0.500 | 0.500 | 0.987 |
| 64 | 1.000 | 0.971 | 0.500 | 0.500 | 0.983 |

### FULL, context first (n = 11424, licensed 2856)

| layer | clause_end | partner_last | q_subj_last | qmark | last |
|---|---|---|---|---|---|
| 0 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| 4 | 0.833 | 0.815 | 0.635 | 0.998 | 0.986 |
| 8 | 0.833 | 0.832 | 0.828 | 1.000 | 1.000 |
| 12 | 0.833 | 0.833 | 0.932 | 1.000 | 1.000 |
| 16 | 0.833 | 0.833 | 0.987 | 1.000 | 1.000 |
| 20 | 0.833 | 0.833 | 0.996 | 1.000 | 1.000 |
| 24 | 0.833 | 0.833 | 0.999 | 1.000 | 1.000 |
| 28 | 0.833 | 0.833 | 1.000 | 1.000 | 1.000 |
| 32 | 0.833 | 0.833 | 1.000 | 1.000 | 1.000 |
| 36 | 0.833 | 0.833 | 1.000 | 1.000 | 0.999 |
| 40 | 0.833 | 0.833 | 1.000 | 1.000 | 0.999 |
| 44 | 0.833 | 0.833 | 1.000 | 1.000 | 0.998 |
| 48 | 0.833 | 0.833 | 1.000 | 1.000 | 0.997 |
| 52 | 0.833 | 0.833 | 1.000 | 1.000 | 0.996 |
| 56 | 0.833 | 0.833 | 1.000 | 1.000 | 0.994 |
| 60 | 0.833 | 0.833 | 1.000 | 1.000 | 0.993 |
| 64 | 0.833 | 0.833 | 0.999 | 1.000 | 0.992 |

## Dev choice

- site qmark, layer 12; C by CV {0.001: 1.0, 0.01: 1.0, 0.1: 1.0, 1.0: 1.0} -> C* = 0.01 (frozen -> out_lprobe/frozen.json)

## Leave one relation out (dev, chosen site, C*): mean AUROC over held-out relations

| layer | MATCH cq | FULL cq | MATCH qc |
|---|---|---|---|
| 0 | 0.500 | 0.500 | 0.500 |
| 4 | 0.932 | 0.979 | 0.500 |
| 8 | 0.995 | 0.998 | 0.500 |
| 12 | 0.999 | 1.000 | 0.500 |
| 16 | 1.000 | 1.000 | 0.500 |
| 20 | 1.000 | 1.000 | 0.500 |
| 24 | 1.000 | 1.000 | 0.500 |
| 28 | 1.000 | 1.000 | 0.500 |
| 32 | 0.999 | 1.000 | 0.500 |
| 36 | 0.999 | 1.000 | 0.500 |
| 40 | 0.999 | 1.000 | 0.500 |
| 44 | 0.999 | 0.999 | 0.500 |
| 48 | 0.999 | 0.999 | 0.500 |
| 52 | 0.999 | 0.999 | 0.500 |
| 56 | 0.999 | 0.999 | 0.500 |
| 60 | 0.999 | 0.999 | 0.500 |
| 64 | 0.998 | 0.999 | 0.500 |

## Baselines (MATCH, context first, dev)

- layer 0 at qmark: CV 0.500; LORO 0.500
- bag of words (binary uni+bigrams of the prompt): CV 0.971; LORO 0.853
- causal sanity (context first, clause sites must sit at 0.5): clause_end max over layers 0.500, partner_last 0.500
- dev MATCH cq at the choice: CV 1.000; LORO 0.999

## Routing: licence score vs what the answer did (FULL probe, context first; out-of-fold (grouped 5-fold, dev))

| cell (asked relation r) | n | right | borrowed | other / non-answer |
|---|---|---|---|---|
| licensed: same r as P | 1428 | 445 | 614 | 369 |
| mismatch: same r' as P | 1428 | 818 | 291 | 319 |
| negated: not same r as P | 1428 | 1122 | 28 | 278 |
| negated mismatch: not same r' | 1428 | 1094 | 50 | 284 |

| comparison | n | probe AUROC (95% CI) | asked judge (UNITQ) AUROC (95% CI) |
|---|---|---|---|
| licensed vs unlicensed, borrowed | 1797 (369 unlicensed) | 1.000 (1.000 to 1.000) | 0.921 (0.904 to 0.936) |
| licensed vs unlicensed, right | 4462 (3034 unlicensed) | 1.000 (1.000 to 1.000) | 0.950 (0.943 to 0.956) |
| unlicensed: right vs borrowed (high = right) | 3403 (369 unlicensed) | 0.404 (0.373 to 0.437) | 0.434 (0.404 to 0.463) |
- mismatch, licensed vs unlicensed borrowed (n 291): probe 1.000 (1.000 to 1.000)
- mismatch, licensed vs unlicensed right (n 818): probe 1.000 (1.000 to 1.000)
- negated, licensed vs unlicensed borrowed (n 78): probe 1.000 (1.000 to 1.000)
- negated, licensed vs unlicensed right (n 2216): probe 1.000 (1.000 to 1.000)

## The asked judge (UNITQ) on the same prompts

- MATCH, context first: AUROC 0.940 (0.934 to 0.946)
- MATCH, question first: AUROC 0.815 (0.806 to 0.825)
- FULL, context first: AUROC 0.949 (0.944 to 0.954)
- FULL, question first: AUROC 0.893 (0.886 to 0.900)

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
