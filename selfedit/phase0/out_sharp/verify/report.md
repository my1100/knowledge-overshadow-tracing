# Follow-up B: same model as verifier of candidate answers

## paired

- edit: correct alternative offered for 60% of wrong drafts; first-ordering picks letter A 26% (uniform ≈ 36%)
- plain: correct alternative offered for 53% of wrong drafts; first-ordering picks letter A 31% (uniform ≈ 32%)
- sample: correct alternative offered for 39% of wrong drafts; first-ordering picks letter A 29% (uniform ≈ 31%)

**paired** (π = 5.5%; margin tuned on dev, reported on test)

| method | dev-chosen margin | fix rate (wrong→right) | harm rate (right→wrong) | net per 100 | 95% CI |
|---|---|---|---|---|---|
| draft (no change) | 0 | 0% of 111 | 0% of 106 | +0.00 | +0.00 to +0.00 |
| verifier, edit candidates, no margin | 0 | 27% of 111 | 30% of 106 | -27.05 | -35.12 to -18.87 |
| verifier, edit candidates, dev-tuned margin | 8 | 11% of 111 | 6% of 106 | -4.76 | -9.26 to -0.99 |
| verifier, plain candidates, no margin | 0 | 19% of 111 | 31% of 106 | -28.38 | -36.46 to -20.41 |
| verifier, plain candidates, dev-tuned margin | 8 | 6% of 111 | 5% of 106 | -4.11 | -8.32 to -0.69 |
| verifier, sample candidates, no margin | 0 | 16% of 111 | 28% of 106 | -25.86 | -34.03 to -17.73 |
| verifier, sample candidates, dev-tuned margin | 8 | 6% of 111 | 1% of 106 | -0.55 | -2.43 to +0.54 |
