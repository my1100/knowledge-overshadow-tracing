# Follow-up B: same model as verifier of candidate answers

## paired

- edit: correct alternative offered for 71% of wrong drafts; first-ordering picks letter A 30% (uniform ≈ 36%)
- plain: correct alternative offered for 72% of wrong drafts; first-ordering picks letter A 29% (uniform ≈ 28%)
- sample: correct alternative offered for 62% of wrong drafts; first-ordering picks letter A 30% (uniform ≈ 30%)

**paired** (π = 23.5%; margin tuned on dev, reported on test)

| method | dev-chosen margin | fix rate (wrong→right) | harm rate (right→wrong) | net per 100 | 95% CI |
|---|---|---|---|---|---|
| draft (no change) | 0 | 0% of 69 | 0% of 69 | +0.00 | +0.00 to +0.00 |
| verifier, edit candidates, no margin | 0 | 46% of 69 | 23% of 69 | -6.81 | -14.90 to +0.87 |
| verifier, edit candidates, dev-tuned margin | 8 | 29% of 69 | 10% of 69 | -0.93 | -7.15 to +4.53 |
| verifier, plain candidates, no margin | 0 | 42% of 69 | 26% of 69 | -10.05 | -18.74 to -1.35 |
| verifier, plain candidates, dev-tuned margin | 8 | 25% of 69 | 7% of 69 | +0.26 | -5.19 to +5.12 |
| verifier, sample candidates, no margin | 0 | 39% of 69 | 17% of 69 | -4.08 | -11.93 to +2.82 |
| verifier, sample candidates, dev-tuned margin | 8 | 23% of 69 | 7% of 69 | -0.08 | -5.54 to +4.61 |

## natural

- edit: correct alternative offered for 12% of wrong drafts; first-ordering picks letter A 48% (uniform ≈ 37%)
- plain: correct alternative offered for 15% of wrong drafts; first-ordering picks letter A 45% (uniform ≈ 28%)
- sample: correct alternative offered for 10% of wrong drafts; first-ordering picks letter A 43% (uniform ≈ 30%)

**natural** (π = 75.3%; margin tuned on dev, reported on test)

| method | dev-chosen margin | fix rate (wrong→right) | harm rate (right→wrong) | net per 100 | 95% CI |
|---|---|---|---|---|---|
| draft (no change) | 0 | 0% of 30 | 0% of 34 | +0.00 | +0.00 to +0.00 |
| verifier, edit candidates, no margin | 0 | 10% of 30 | 9% of 34 | +5.34 | -2.18 to +14.32 |
| verifier, edit candidates, dev-tuned margin | 8 | 10% of 30 | 3% of 34 | +6.80 | -0.73 to +15.05 |
| verifier, plain candidates, no margin | 0 | 17% of 30 | 18% of 34 | +8.18 | -1.53 to +18.94 |
| verifier, plain candidates, dev-tuned margin | 8 | 17% of 30 | 0% of 34 | +12.54 | +2.51 to +22.58 |
| verifier, sample candidates, no margin | 0 | 10% of 30 | 6% of 34 | +6.07 | -1.46 to +14.66 |
| verifier, sample candidates, dev-tuned margin | 8 | 10% of 30 | 6% of 34 | +6.07 | -1.46 to +14.66 |
