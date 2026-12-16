# Direction 5 controls (exploratory, amendment 2), h3

## (a) within-target pair accuracy (overshadowed scores above right, same target)

- targets in contrast A: 1558; with both labels: 135; prompts in those: 315 of 2420

| score | all pairs (95% CI) | n pairs | same family (95% CI) | n pairs |
|---|---|---|---|---|
| BEFORE | 0.923 (0.879 to 0.965) | 181 | nan (nan to nan) | 0 |
| AFTER | 1.000 (1.000 to 1.000) | 181 | nan (nan to nan) | 0 |
| BARE | 0.506 (0.500 to 0.517) | 181 | nan (nan to nan) | 0 |
- BEFORE: AUROC A on prompts of both-label targets 0.899; single-label targets 0.973
- AFTER: AUROC A on prompts of both-label targets 0.999; single-label targets 0.999
- BARE: AUROC A on prompts of both-label targets 0.542; single-label targets 0.928

## (b) PAIR baseline: bare state of S + bare state of the partner's question

- partner has a bare pass: dev 0/2595; h3 contrast A 0/2420
- coverage too low; not run

## (c) competition scalars at the first answer position (AUROC A)

- prompts 2420/2420: lp_part_tok - lp_bare_tok 1.000; lp_part_tok 0.995; -lp_bare_tok 0.975
- same first token for both answers: 19
