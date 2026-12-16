# Direction 5 controls (exploratory, amendment 2), test

## (a) within-target pair accuracy (overshadowed scores above right, same target)

- targets in contrast A: 1661; with both labels: 90; prompts in those: 214 of 2504

| score | all pairs (95% CI) | n pairs | same family (95% CI) | n pairs |
|---|---|---|---|---|
| BEFORE | 0.919 (0.860 to 0.968) | 124 | nan (nan to nan) | 0 |
| AFTER | 1.000 (1.000 to 1.000) | 124 | nan (nan to nan) | 0 |
| BARE | 0.500 (0.500 to 0.500) | 124 | nan (nan to nan) | 0 |
- BEFORE: AUROC A on prompts of both-label targets 0.865; single-label targets 0.977
- AFTER: AUROC A on prompts of both-label targets 0.997; single-label targets 0.997
- BARE: AUROC A on prompts of both-label targets 0.549; single-label targets 0.934

## (b) PAIR baseline: bare state of S + bare state of the partner's question

- partner has a bare pass: dev 0/2595; test contrast A 0/2504
- coverage too low; not run

## (c) competition scalars at the first answer position (AUROC A)

- prompts 2504/2504: lp_part_tok - lp_bare_tok 0.997; lp_part_tok 0.995; -lp_bare_tok 0.968
- same first token for both answers: 23
