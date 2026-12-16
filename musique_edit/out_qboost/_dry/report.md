# Question boost alone (OLMo-3.1-32B-Instruct, MuSiQue dev)

Pre-registration: PREREG_MUSIQUE.md, "Question boost alone". Items 2 (1 right, 1 wrong). Plain = baseline on 0. Keys x f in 64 heads; nothing else edited. Numbers only.

Question subject located on 0 of 2 (right 0, wrong 0); tokens per subject median 0 (max 0); tokens per question median 17 (max 20).

| arm | wrong: fixed | wrong: changed, still wrong | wrong: unchanged | right: broken | right: changed, still right | right: unchanged | net | mean per-item net (95% CI) | margin change on wrong (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| subject x1.5 | 0 | 1 | 0 | 1 | 0 | 0 | -1 | -0.500 (-1.000 to +0.000) | +0.00 (+0.00 to +0.00) |
| subject x3 (primary) | 0 | 1 | 0 | 1 | 0 | 0 | -1 | -0.500 (-1.000 to +0.000) | +0.00 (+0.00 to +0.00) |
| question x1.5 | 0 | 1 | 0 | 1 | 0 | 0 | -1 | -0.500 (-1.000 to +0.000) | +0.22 (+0.22 to +0.22) |
| question x3 | 0 | 1 | 0 | 1 | 0 | 0 | -1 | -0.500 (-1.000 to +0.000) | +0.09 (+0.09 to +0.09) |

Wrong items, against m11 (subject x3 with suppression: 18 fixed; suppress only: 14 fixed):

| arm | fixed | shared with m11 subject x3 | shared with m11 suppress only | fixed by neither m11 arm |
|---|---|---|---|---|
| subject x1.5 | 0 | 0 | 0 | 0 |
| subject x3 | 0 | 0 | 0 | 0 |
| question x1.5 | 0 | 0 | 0 | 0 |
| question x3 | 0 | 0 | 0 | 0 |

## Wrong answers fixed by cause label

| arm | confirmed overshadowing (0) | other overshadowing (K5 stands) (0) | stopped short (0) | cannot use the evidence (1) | other (0) | perturbation (0) |
|---|---|---|---|---|---|---|
| subject x1.5 | 0 | 0 | 0 | 0 | 0 | 0 |
| subject x3 | 0 | 0 | 0 | 0 | 0 | 0 |
| question x1.5 | 0 | 0 | 0 | 0 | 0 | 0 |
| question x3 | 0 | 0 | 0 | 0 | 0 | 0 |

## The 5 confirmed overshadowing cases

| question | subject | subject x1.5 | subject x3 | question x1.5 | question x3 |
|---|---|---|---|---|---|

## Broken right answers under the primary arm (first 12)

- "What company is Zena Tsarfin's school a part of?": 'City University of New York' -> 'trag trag(pg Kg Kg fortified fortified f' (subject None)
