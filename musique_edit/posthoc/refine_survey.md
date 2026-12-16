## 1. Every stored arm on the 128 wrong items (fixed / changed, still wrong / unchanged; right per changed answer)

| run | arm | fixed | changed | unchanged | precision |
|---|---|---|---|---|---|
| combo | outlier | 64 heads | additive | 22 | 46 | 60 | 32% |
| combo | outlier | 64 heads | log | 22 | 46 | 60 | 32% |
| combo | soft p8 | 64 heads | log | 11 | 24 | 93 | 31% |
| amprules | subject redirect | 15 | 38 | 75 | 28% |
| global | o3 t0.5 attn | 15 | 39 | 74 | 28% |
| combo | soft p8 | 64 heads | additive strong | 13 | 34 | 81 | 28% |
| strength | outlier | 64 heads | exp, suppress only | 14 | 37 | 77 | 27% |
| amprules | suppress only | 14 | 37 | 77 | 27% |
| o2heads | o2 l1 | all heads | 29 | 77 | 22 | 27% |
| combo | soft p8 | 64 heads | additive | 10 | 27 | 91 | 27% |
| amprules | amplify |z| >= 12 | 19 | 52 | 57 | 27% |
| combo | outlier | 64 heads | additive strong | 20 | 55 | 53 | 27% |
| global | o3 t2 attn | 9 | 25 | 94 | 26% |
| combo | outlier | 64 heads | power | 23 | 64 | 41 | 26% |
| strength | outlier | 64 heads | exp + power | 23 | 64 | 41 | 26% |
| strength | outlier | 64 heads | power (rerun) | 23 | 64 | 41 | 26% |
| amprules | power (rerun) | 23 | 64 | 41 | 26% |
| global | o2 l1 attn | 28 | 79 | 21 | 26% |
| strength | outlier | 64 heads | removal + power | 23 | 65 | 40 | 26% |
| global | o2 l1 mlp0.25 | 21 | 61 | 46 | 26% |
| global | o2 l0.3 mlp0.25 | 17 | 52 | 59 | 25% |
| global | o3 t1 attn | 10 | 31 | 87 | 24% |
| global | o3 t0.5 mlp0.25 | 12 | 38 | 78 | 24% |
| amprules | top-1 amplification | 21 | 67 | 40 | 24% |
| o2heads | o2 l1 | 64 heads | 21 | 67 | 40 | 24% |
| o2heads | o2 l1 | 256 heads | 22 | 71 | 35 | 24% |
| combo | soft p8 | all heads | additive | 12 | 39 | 77 | 24% |
| strength | outlier | 64 heads | exp + exp | 20 | 65 | 43 | 24% |
| combo | outlier | all heads | log | 17 | 56 | 55 | 23% |
| global | o3 t2 mlp0.25 | 6 | 20 | 102 | 23% |
| combo | outlier | all heads | additive | 17 | 57 | 54 | 23% |
| combo | soft p8 | all heads | log | 12 | 41 | 75 | 23% |
| global | o3 t0.5 mlp0 | 13 | 45 | 70 | 22% |
| combo | soft p8 | all heads | additive strong | 15 | 52 | 61 | 22% |
| strength | outlier | all heads | exp, suppress only | 12 | 44 | 72 | 21% |
| global | o2 l0.1 mlp0.25 | 9 | 33 | 86 | 21% |
| global | o2 l0.1 attn | 15 | 56 | 57 | 21% |
| global | o2 l0.3 mlp0 | 20 | 75 | 33 | 21% |
| global | o3 t1 mlp0 | 9 | 34 | 85 | 21% |
| o2heads | o2 l0.3 | 256 heads | 18 | 70 | 40 | 20% |
| combo | outlier | all heads | additive strong | 17 | 67 | 44 | 20% |
| o2heads | o2 l0.3 | 64 heads | 17 | 67 | 44 | 20% |
| global | o2 l0.1 mlp0 | 14 | 56 | 58 | 20% |
| global | o3 t2 mlp0 | 6 | 24 | 98 | 20% |
| o2heads | o2 l0.3 | all heads | 18 | 73 | 37 | 20% |
| global | o2 l1 mlp0 | 20 | 83 | 25 | 19% |
| combo | soft p8 | 64 heads | power | 18 | 76 | 34 | 19% |
| global | o2 l0.3 attn | 17 | 74 | 37 | 19% |
| amprules | subject x3 | 18 | 80 | 30 | 18% |
| combo | outlier | all heads | power | 17 | 76 | 35 | 18% |
| strength | outlier | all heads | power (rerun) | 17 | 76 | 35 | 18% |
| amprules | subject x1.5 | 14 | 63 | 51 | 18% |
| strength | outlier | all heads | exp + power | 16 | 78 | 34 | 17% |
| combo | soft p8 original (repro) | 20 | 98 | 10 | 17% |
| global | o3 t1 mlp0.25 | 6 | 30 | 92 | 17% |
| strength | outlier | all heads | removal + power | 15 | 79 | 34 | 16% |
| combo | soft p8 | all heads | power | 17 | 98 | 13 | 15% |
| strength | outlier | all heads | exp + exp | 10 | 85 | 33 | 11% |

## 2. Ceiling by cause label: items fixed by at least one stored arm

| cause | items | fixed by any arm | by clause outlier 64 power | by option 2 λ1 |
|---|---|---|---|---|
| confirmed overshadowing | 5 | 5 | 3 | 5 |
| other overshadowing (K5 stands) | 6 | 4 | 1 | 3 |
| stopped short | 34 | 16 | 7 | 7 |
| cannot use the evidence | 38 | 12 | 4 | 4 |
| other | 44 | 31 | 8 | 9 |
| perturbation | 1 | 0 | 0 | 0 |
| all | 128 | 68 | 23 | 28 |
- 2hop: 70 items, fixed by any arm 33, outlier 15, option 2 13
- 3hop: 40 items, fixed by any arm 23, outlier 5, option 2 9
- 4hop: 18 items, fixed by any arm 12, outlier 3, option 2 6

## 3. Gold-free signals for which outlier clause to amplify (share in a supporting paragraph)

| amplified clauses | n | in a supporting paragraph | contain the gold answer |
|---|---|---|---|
| all | 235 | 42% | 8% |
| paragraph contains the draft answer | 73 | 59% | 10% |
| paragraph does not | 162 | 34% | 7% |
| clause contains the draft answer | 22 | 64% | 9% |
| paragraph contains the entity the model names (self-query with documents) | 68 | 75% | 12% |
| paragraph does not | 158 | 28% | 6% |
| ... and that entity is not the draft itself | 59 | 75% | 8% |
| paragraph title appears in the question | 26 | 81% | 0% |
| paragraph named entity AND rank 1 | 30 | 77% | 20% |
| paragraph named entity AND no draft in paragraph | 45 | 69% | 7% |

Prompt level (current arm outcome) by whether every amplified clause passes the filter 'paragraph contains the named entity':

- every amplified clause passes: 20 prompts, fixed 11, changed 8, unchanged 1
- some pass: 22 prompts, fixed 4, changed 17, unchanged 1
- none passes: 43 prompts, fixed 6, changed 33, unchanged 4

## 4. Where the answer sits relative to the draft and the named entity (all 128 wrong items)

| cause | items | draft answer appears in a supporting paragraph | gold paragraph contains the draft | gold paragraph contains the named entity | named entity = draft |
|---|---|---|---|---|---|
| confirmed overshadowing | 5 | 0 | 0 | 3 | 0 |
| other overshadowing (K5 stands) | 6 | 0 | 0 | 2 | 0 |
| stopped short | 34 | 26 | 25 | 19 | 15 |
| cannot use the evidence | 38 | 22 | 16 | 12 | 3 |
| other | 44 | 17 | 8 | 16 | 1 |
| perturbation | 1 | 0 | 0 | 0 | 0 |
| all | 128 | 65 | 49 | 52 | 19 |

## 5. Gold-free acceptance checks on the current arm's changed answers

| check | changed answers passing | right |
|---|---|---|
| none | 87 | 23 (26%) |
| same answer as additive (64 heads) | 43 | 15 (35%) |
| same answer as top-1 amplification | 54 | 15 (28%) |
| same answer as subject x3 | 11 | 7 (64%) |
| same answer as option 2 λ1 | 18 | 7 (39%) |
| same as option 2 λ1 on 64 heads | 28 | 6 (21%) |
| answer is not the named entity | 85 | 22 (26%) |
| answer appears in a paragraph that contains the named entity | 16 | 9 (56%) |
| answer appears in the draft's paragraph(s) | 30 | 6 (20%) |
