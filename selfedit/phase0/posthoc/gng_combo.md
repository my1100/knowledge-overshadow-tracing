
all (π = 3.6%), test

| method | (κ, thr) dev | fixes | breaks | net per 100 | 95% CI | break-even π |
|---|---|---|---|---|---|---|
| agent gate + damp the word (M1, for reference) | (0.7, 4) | 5% | 0% | +0.18 | +0.09 to +0.29 | 0% |
| agent gate + damp the other entity's whole name | (0.3, 4) | 6% | 0% | -0.19 | -0.79 to +0.23 | 7% |
| agent gate + damp all context | (0.7, 4) | 6% | 0% | +0.22 | +0.12 to +0.33 | 0% |
| perfect relevance gate + damp the other entity's whole name | (0.7, None) | 22% | 4% | -2.63 | -4.69 to -0.77 | 14% |

high popularity ratio (π = 5.8%), test

| method | (κ, thr) dev | fixes | breaks | net per 100 | 95% CI | break-even π |
|---|---|---|---|---|---|---|
| agent gate + damp the word (M1, for reference) | (0.7, 4) | 7% | 0% | +0.38 | +0.18 to +0.60 | 0% |
| agent gate + damp the other entity's whole name | (0.3, 4) | 7% | 1% | -0.15 | -1.10 to +0.46 | 8% |
| agent gate + damp all context | (0.7, 4) | 8% | 0% | +0.46 | +0.25 to +0.70 | 0% |
| perfect relevance gate + damp the other entity's whole name | (0.7, None) | 23% | 3% | -1.24 | -3.58 to +0.65 | 11% |
