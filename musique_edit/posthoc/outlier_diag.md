## A. Outcome by what the rule selected

| selection | prompts | fixed | changed, still wrong | unchanged |
|---|---|---|---|---|
| both | 61 | 16 | 43 | 2 |
| suppress only | 11 | 2 | 6 | 3 |
| amplify only | 24 | 5 | 15 | 4 |
| none | 32 | 0 | 0 | 32 |

## B. Where the new wrong answers come from (changed, still wrong)

- copied from an amplified clause outside the supporting paragraphs: 26
- copied from an amplified clause in a supporting paragraph: 13
- long sentence / refusal: 9
- not found in the prompt: 9
- other text in a supporting paragraph: 6
- other text in a non-supporting paragraph: 1
- (fixed items: gold answer inside an amplified clause 16 of 23; draft answer inside a suppressed clause 10 of 23)

## C. Which selected clauses are the right ones

| amplified clauses | n | in a supporting paragraph |
|---|---|---|
| all | 235 | 42% |
| question reads it above average | 49 | 29% |
| question does not | 186 | 45% |
| |z| 3.5-6 | 72 | 32% |
| |z| 6-12 | 81 | 37% |
| |z| 12-up | 82 | 55% |
| c < 0 (both directions lower the draft) | 220 | 42% |
| c >= 0 | 15 | 40% |
| same paragraph as a suppressed clause | 69 | 49% |
| different paragraph | 166 | 39% |
| paragraph holds the draft answer | 29 | 0% |
| most negative z in its prompt (rank 1) | 85 | 54% |
| rank 2-3 | 94 | 39% |
| rank 4+ | 56 | 27% |

| suppressed clauses | n | clause contains the draft answer | in a supporting paragraph | in a paragraph holding the wrong answer |
|---|---|---|---|---|
| all | 135 | 36% | 43% | 25% |
| clause contains the draft answer | 49 | 100% | 51% | 47% |
| does not | 86 | 0% | 38% | 13% |

## D. Fix rate by properties of the prompt's selection

| group | prompts | fixed | changed, still wrong | unchanged |
|---|---|---|---|---|
| 1-2 clauses edited | 37 | 8 (22%) | 23 | 6 |
| 3-5 | 37 | 11 (30%) | 24 | 2 |
| 6 or more | 22 | 4 (18%) | 17 | 1 |
| all amplified clauses in supporting paragraphs | 24 | 11 (46%) | 11 | 2 |
| some amplified clause outside them | 61 | 10 (16%) | 47 | 4 |
| a suppressed clause contains the draft answer | 42 | 10 (24%) | 30 | 2 |
| no suppressed clause contains it | 30 | 8 (27%) | 19 | 3 |
| an amplified clause shares a paragraph with a suppressed one | 33 | 7 (21%) | 24 | 2 |

## E. Agreement between arms as an acceptance check (no gold needed)

| check on the changed answer | prompts passing | of them right | fixes kept (of 23) |
|---|---|---|---|
| none (every changed answer) | 87 | 23 (26%) | 23 |
| all 4 magnitudes at 64 heads give the same answer | 42 | 15 (36%) | 15 |
| power at 64 and 256 heads agree | 44 | 13 (30%) | 13 |
| power at 64, 256 and all heads agree | 18 | 6 (33%) | 6 |
| suppress-only (64 heads) gives the same answer | 27 | 9 (33%) | 9 |
| answer is short (<= 6 words) | 69 | 16 (23%) | 16 |

## F. Head-count trend for the outlier rule (fixed / changed still wrong, power)

- all heads: 17 / 76
- 256 heads: 20 / 72
- 64 heads: 23 / 64
