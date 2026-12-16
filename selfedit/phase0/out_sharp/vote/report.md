# Follow-up A: consistency voting over attention edits

Items: Counter({('induced', 'test'): 111, ('paired_correct', 'test'): 106, ('paired_correct', 'dev'): 90, ('induced', 'dev'): 85})

## paired

- correct answer anywhere among edit candidates (selection ceiling): 80% of wrong drafts; mean clusters per item 7.9
- correct answer among the 20 samples: 42% of wrong drafts

**paired** (π = 5.5%; margin tuned on dev, reported on test)

| method | dev-chosen margin | fix rate (wrong→right) | harm rate (right→wrong) | net per 100 | 95% CI |
|---|---|---|---|---|---|
| draft (no change) | 0 | 0% of 111 | 0% of 106 | +0.00 | +0.00 to +0.00 |
| hard vote, redistributed, uniform, mild edits | 0 | 2% of 111 | 4% of 106 | -3.47 | -7.13 to -0.69 |
| hard vote, redistributed, KL-weighted, mild edits | 0.5 | 11% of 111 | 11% of 106 | -10.11 | -16.45 to -4.76 |
| hard vote, direct argmax, uniform, mild edits | 0.1 | 3% of 111 | 2% of 106 | -1.63 | -4.36 to +0.20 |
| soft vote: mean P(answer) over mild edits | 1 | 1% of 111 | 0% of 106 | +0.05 | +0.00 to +0.15 |
| hard vote, redistributed, uniform, strong edits | 0.3 | 0% of 111 | 1% of 106 | -0.89 | -3.57 to +0.00 |
| hard vote, redistributed, KL-weighted, strong edits | 0.5 | 3% of 111 | 10% of 106 | -9.66 | -15.11 to -4.36 |
| hard vote, direct argmax, uniform, strong edits | 0.3 | 0% of 111 | 4% of 106 | -3.57 | -7.13 to -0.89 |
| soft vote: mean P(answer) over strong edits | 2 | 0% of 111 | 1% of 106 | -0.89 | -2.67 to +0.00 |
| hard vote, redistributed, uniform, all edits | 0.1 | 1% of 111 | 3% of 106 | -2.63 | -6.19 to +0.05 |
| hard vote, redistributed, KL-weighted, all edits | 0.5 | 3% of 111 | 11% of 106 | -10.55 | -16.00 to -5.20 |
| hard vote, direct argmax, uniform, all edits | 0.2 | 1% of 111 | 3% of 106 | -2.63 | -6.19 to +0.05 |
| soft vote: mean P(answer) over all edits | 2 | 0% of 111 | 0% of 106 | +0.00 | +0.00 to +0.00 |
| baseline: self-consistency, 20 samples T=0.7 | 6 | 0% of 111 | 0% of 106 | +0.00 | +0.00 to +0.00 |
| baseline: swap to runner-up when confidence < margin | 0 | 0% of 111 | 0% of 106 | +0.00 | +0.00 to +0.00 |
