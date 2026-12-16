## A. Option 2, λ 1, attention (all 254 items)

| gate | edits let through: right / wrong items | fixed (of 128) | changed, still wrong | broken (of 126) | net |
|---|---|---|---|---|---|
| none | 126 / 128 | 28 | 79 | 82 | -54 |
| edited answer is short (<= 8 words) | 91 / 107 | 24 | 62 | 60 | -36 |
| same answer at λ 0.3 and λ 1 | 62 / 61 | 15 | 25 | 34 | -19 |
| same answer at λ 0.1, 0.3 and 1 | 43 / 38 | 9 | 8 | 17 | -8 |
| attention and MLP (0.25) edits agree at λ 1 | 45 / 56 | 13 | 22 | 23 | -10 |
| all heads and 64 heads agree at λ 1 | 36 / 45 | 11 | 16 | 19 | -8 |
| skip if the most suppressed paragraph contains the named entity | 84 / 94 | 21 | 61 | 54 | -33 |
| skip if it contains the named entity and the draft answer | 97 / 102 | 24 | 65 | 63 | -39 |
| skip if the draft answer's paragraph(s) contain the named entity | 71 / 81 | 23 | 52 | 47 | -24 |
| skip if the draft answer is in the most suppressed paragraph | 69 / 66 | 13 | 43 | 42 | -29 |

Signal strength as a gate (AUC for telling wrong items from right ones; 0.5 = no information):

- mean α over the prompt (lower = more suppression): AUC 0.46
- strongest paragraph suppression (1 - min paragraph mean α): AUC 0.44
- tokens edited (λ 0.3): AUC 0.50
- concentration: share of suppression in one paragraph: AUC 0.46
- prompt length (tokens): AUC 0.53
- largest paragraph reliance (o3, nats): AUC 0.51

## B. Paragraph-level outlier rule (hard z3.5 unreq; all 254 items)

| gate | edits let through: right / wrong items | fixed (of 128) | changed, still wrong | broken (of 126) | net |
|---|---|---|---|---|---|
| none | 126 / 128 | 11 | 27 | 26 | -15 |
| edited answer is short (<= 8 words) | 109 / 115 | 10 | 23 | 21 | -11 |
| skip if a suppressed paragraph contains the named entity | 113 / 120 | 10 | 20 | 17 | -7 |
| skip if a suppressed paragraph contains the named entity and the draft | 119 / 123 | 10 | 23 | 20 | -10 |
| skip if the draft answer's paragraph(s) contain the named entity | 71 / 81 | 8 | 20 | 20 | -12 |
| skip if a suppressed paragraph contains the draft answer | 110 / 110 | 5 | 15 | 11 | -6 |
| same answer as option 2 λ 1 | 29 / 30 | 5 | 6 | 9 | -4 |

Outlier presence and strength (AUC, wrong vs right):

- prompts with any outlier paragraph: right 41/126, wrong 46/128
- prompts with a suppressed paragraph: right 30, wrong 26; with an amplified one: right 34, wrong 34
- largest z: AUC 0.42; most negative z: AUC 0.53; largest r: AUC 0.55

What the suppressed paragraph is (prompts with one):

| items | prompts | it is a supporting paragraph | contains the draft answer | contains the named entity | contains both |
|---|---|---|---|---|---|
| right | 30 | 26 | 16 | 12 | 7 |
| wrong | 26 | 13 | 18 | 8 | 5 |

## C. The named entity as an item-level signal (all 254)

| items | n | entity found | entity = draft answer | draft's paragraph contains the entity | entity appears in the question |
|---|---|---|---|---|---|
| right | 126 | 125 | 5 | 55 | 50 |
| wrong | 128 | 121 | 19 | 47 | 40 |

## D. Fragility under a mild edit, and an oracle upper bound for a relevance gate

- answer changes under o2 l0.1 attn: right 82/126, wrong 71/128
- answer changes under o2 l0.1 mlp0.25: right 48/126, wrong 42/128
- answer changes under o3 t2 attn: right 43/126, wrong 34/128
- answer changes under o2 l0.3 attn: right 100/126, wrong 91/128
- answer changes under o2 l1 attn: right 108/126, wrong 107/128
- number of the 18 stored global arms that change the answer: AUC 0.46; median right 9, wrong 8

| gate | edits let through: right / wrong items | fixed (of 128) | changed, still wrong | broken (of 126) | net |
|---|---|---|---|---|---|
| option 2 λ1: edit only if a mild edit (λ 0.1) already changes the answer | 82 / 71 | 23 | 48 | 65 | -42 |
| option 2 λ1: edit only if >= 9 of 18 arms change the answer | 67 / 61 | 17 | 42 | 50 | -33 |
| option 2 λ1, ORACLE: skip if the most suppressed paragraph is supporting | 57 / 76 | 16 | 48 | 29 | -13 |
| outlier, ORACLE: skip if a suppressed paragraph is supporting | 100 / 115 | 9 | 16 | 3 | +6 |
| outlier, ORACLE: skip if suppressed is supporting or an amplified one is not | 92 / 100 | 9 | 7 | 1 | +8 |

Option 2 λ1: the most suppressed paragraph is supporting on 69/126 right and 52/128 wrong items.
