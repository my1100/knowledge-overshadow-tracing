# Follow-up A: consistency voting over attention edits

Items: Counter({('induced', 'test'): 69, ('paired_correct', 'test'): 69, ('induced', 'dev'): 50, ('paired_correct', 'dev'): 48, ('natural_correct', 'test'): 34, ('natural_wrong', 'test'): 30, ('natural_wrong', 'dev'): 30, ('natural_correct', 'dev'): 24})

## paired

- correct answer anywhere among edit candidates (selection ceiling): 92% of wrong drafts; mean clusters per item 8.4
- correct answer among the 20 samples: 71% of wrong drafts

**paired** (π = 23.5%; margin tuned on dev, reported on test)

| method | dev-chosen margin | fix rate (wrong→right) | harm rate (right→wrong) | net per 100 | 95% CI |
|---|---|---|---|---|---|
| draft (no change) | 0 | 0% of 69 | 0% of 69 | +0.00 | +0.00 to +0.00 |
| hard vote, redistributed, uniform, mild edits | 0 | 4% of 69 | 0% of 69 | +1.02 | +0.00 to +2.39 |
| hard vote, redistributed, KL-weighted, mild edits | 0.5 | 16% of 69 | 10% of 69 | -4.00 | -10.57 to +1.45 |
| hard vote, direct argmax, uniform, mild edits | 0 | 6% of 69 | 3% of 69 | -0.85 | -4.52 to +2.05 |
| soft vote: mean P(answer) over mild edits | 0.25 | 12% of 69 | 3% of 69 | +0.51 | -3.15 to +3.42 |
| hard vote, redistributed, uniform, strong edits | 0.3 | 7% of 69 | 0% of 69 | +1.71 | +0.34 to +3.07 |
| hard vote, redistributed, KL-weighted, strong edits | 0.5 | 9% of 69 | 7% of 69 | -3.49 | -8.69 to +0.94 |
| hard vote, direct argmax, uniform, strong edits | 0.3 | 7% of 69 | 0% of 69 | +1.71 | +0.34 to +3.07 |
| soft vote: mean P(answer) over strong edits | 1 | 10% of 69 | 3% of 69 | +0.17 | -3.41 to +3.07 |
| hard vote, redistributed, uniform, all edits | 0 | 6% of 69 | 0% of 69 | +1.37 | +0.34 to +2.73 |
| hard vote, redistributed, KL-weighted, all edits | 0.5 | 7% of 69 | 7% of 69 | -3.83 | -8.95 to +0.60 |
| hard vote, direct argmax, uniform, all edits | 0 | 9% of 69 | 1% of 69 | +0.94 | -1.96 to +3.07 |
| soft vote: mean P(answer) over all edits | 1 | 7% of 69 | 1% of 69 | +0.60 | -2.30 to +2.73 |
| baseline: self-consistency, 20 samples T=0.7 | 0 | 13% of 69 | 4% of 69 | -0.25 | -4.94 to +3.67 |
| baseline: swap to runner-up when confidence < margin | 0.2 | 1% of 69 | 3% of 69 | -1.87 | -5.54 to +0.68 |

## natural

- correct answer anywhere among edit candidates (selection ceiling): 20% of wrong drafts; mean clusters per item 8.2
- correct answer among the 20 samples: 13% of wrong drafts

**natural** (π = 75.3%; margin tuned on dev, reported on test)

| method | dev-chosen margin | fix rate (wrong→right) | harm rate (right→wrong) | net per 100 | 95% CI |
|---|---|---|---|---|---|
| draft (no change) | 0 | 0% of 30 | 0% of 34 | +0.00 | +0.00 to +0.00 |
| hard vote, redistributed, uniform, mild edits | 0 | 0% of 30 | 3% of 34 | -0.73 | -2.18 to +0.00 |
| hard vote, redistributed, KL-weighted, mild edits | 0.5 | 0% of 30 | 15% of 34 | -3.64 | -6.55 to -0.73 |
| hard vote, direct argmax, uniform, mild edits | 0 | 0% of 30 | 3% of 34 | -0.73 | -2.18 to +0.00 |
| soft vote: mean P(answer) over mild edits | 0 | 0% of 30 | 6% of 34 | -1.46 | -3.64 to +0.00 |
| hard vote, redistributed, uniform, strong edits | 0.2 | 3% of 30 | 0% of 34 | +2.51 | +0.00 to +7.53 |
| hard vote, redistributed, KL-weighted, strong edits | 0.5 | 0% of 30 | 6% of 34 | -1.46 | -3.64 to +0.00 |
| hard vote, direct argmax, uniform, strong edits | 0.2 | 3% of 30 | 0% of 34 | +2.51 | +0.00 to +7.53 |
| soft vote: mean P(answer) over strong edits | 1 | 0% of 30 | 3% of 34 | -0.73 | -2.18 to +0.00 |
| hard vote, redistributed, uniform, all edits | 0 | 0% of 30 | 3% of 34 | -0.73 | -2.18 to +0.00 |
| hard vote, redistributed, KL-weighted, all edits | 0.5 | 0% of 30 | 6% of 34 | -1.46 | -3.64 to +0.00 |
| hard vote, direct argmax, uniform, all edits | 0 | 0% of 30 | 3% of 34 | -0.73 | -2.18 to +0.00 |
| soft vote: mean P(answer) over all edits | 0 | 0% of 30 | 9% of 34 | -2.18 | -4.37 to +0.00 |
| baseline: self-consistency, 20 samples T=0.7 | 4 | 0% of 30 | 0% of 34 | +0.00 | +0.00 to +0.00 |
| baseline: swap to runner-up when confidence < margin | 0 | 0% of 30 | 0% of 34 | +0.00 | +0.00 to +0.00 |
