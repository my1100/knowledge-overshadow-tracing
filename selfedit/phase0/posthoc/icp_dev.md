# M2 dev diagnostics on the mechanism-check traces

1688 prompts with a gold subject.

## Join signals: name-internal tokens vs all other user tokens

quantiles 10/25/50/75/90%

| signal | name-internal | other |
|---|---|---|
| pred (early read share of predecessor) | 0.08 / 0.11 / 0.14 / 0.18 / 0.22 | 0.07 / 0.09 / 0.12 / 0.16 / 0.22 |
| p_next (model predicted the token) | 0.00 / 0.01 / 0.52 / 0.99 / 1.00 | 0.00 / 0.00 / 0.10 / 0.59 / 0.88 |

n internal = 8684, other = 24365

## Span growth: rebuilding the gold run that contains the seed

Subject seed = token the '?' reads most (layers 0-15). Partner seed = the gold partner token with the highest two-hop supply (oracle seed: isolates the growth rule). exact = span equals the gold run.

| rule | subject exact | subject cover | subject purity | partner exact | partner cover | partner purity |
|---|---|---|---|---|---|---|
| median pred (M2) | 18% | 46% | 93% | 38% | 97% | 65% |
| pred>=0.12 or p>=0.5 (M) | 62% | 77% | 92% | 30% | 100% | 55% |
| p_next>=0.5 | 46% | 65% | 92% | 31% | 64% | 100% |
| word piece | 25% | 51% | 93% | 32% | 63% | 100% |
| word piece or p_next>=0.5 | 53% | 71% | 92% | 43% | 71% | 100% |
| word piece or p_next > median | 41% | 74% | 83% | 27% | 77% | 85% |
| pred>median and p_next>median | 16% | 43% | 93% | 33% | 70% | 94% |
| word piece or (pred>median and p_next>median) | 28% | 54% | 93% | 44% | 76% | 94% |

## Candidate ranking with the gold subject excluded

top1/top2 P = the highest / two highest non-subject tokens include a partner token (overshadowed). rel@2 = a question-sentence (relation) word is among the top two (all prompts). ans@2 = the stated answer entity is in the top two (context prompts).

| signal | top1 P, overshadowed | top2 P, overshadowed | top2 P, right | rel@2 overshadowed | rel@2 right | rel@2 coincidence | ans@2 context B/E |
|---|---|---|---|---|---|---|---|
| two-hop supply s2 (M, M2) | 58% | 71% | 41% | 44% | 67% | 70% | 65% |
| direct supply, layers 32-63 | 53% | 63% | 36% | 56% | 63% | 72% | 65% |
| direct supply, layers 16-31 | 9% | 20% | 18% | 83% | 62% | 68% | 13% |
| direct supply, all | 52% | 62% | 34% | 54% | 63% | 70% | 65% |
| s2 share − '?' read share | 78% | 90% | 75% | 17% | 16% | 28% | 77% |
| late share − '?' read share | 53% | 65% | 42% | 47% | 38% | 62% | 70% |
| s2 × (1 − '?' share/max) | 77% | 89% | 70% | 23% | 31% | 45% | 72% |

groups: coincidence 40, context A 287, context B 287, context D 287, context E 287, overshadowed 100, right 400

gold keys seen: ['ANS', 'P', 'R']
