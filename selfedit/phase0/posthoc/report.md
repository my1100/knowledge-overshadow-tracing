# Post-hoc checks (not pre-registered)

## Verifier margin, extended grid — Phase 0 set
**paired** (π = 23.5%; margin tuned on dev, reported on test)

| method | dev-chosen margin | fix rate (wrong→right) | harm rate (right→wrong) | net per 100 | 95% CI |
|---|---|---|---|---|---|
| verifier, edit candidates, extended grid | 12 | 25% of 69 | 3% of 69 | +3.59 | -0.34 to +7.17 |
| verifier, plain candidates, extended grid | 12 | 20% of 69 | 3% of 69 | +2.56 | -1.44 to +5.80 |
| verifier, sample candidates, extended grid | 12 | 10% of 69 | 6% of 69 | -2.04 | -6.73 to +1.96 |

**natural** (π = 75.3%; margin tuned on dev, reported on test)

| method | dev-chosen margin | fix rate (wrong→right) | harm rate (right→wrong) | net per 100 | 95% CI |
|---|---|---|---|---|---|
| verifier, edit candidates, extended grid | 8 | 10% of 30 | 3% of 34 | +6.80 | -0.73 to +15.05 |
| verifier, plain candidates, extended grid | 8 | 17% of 30 | 0% of 34 | +12.54 | +2.51 to +22.58 |
| verifier, sample candidates, extended grid | 16 | 10% of 30 | 0% of 34 | +7.53 | +0.00 to +15.05 |


## Verifier margin, extended grid — sharp set
**paired** (π = 5.5%; margin tuned on dev, reported on test)

| method | dev-chosen margin | fix rate (wrong→right) | harm rate (right→wrong) | net per 100 | 95% CI |
|---|---|---|---|---|---|
| verifier, edit candidates, extended grid | 24 | 0% of 111 | 0% of 106 | +0.00 | +0.00 to +0.00 |
| verifier, plain candidates, extended grid | 24 | 0% of 111 | 0% of 106 | +0.00 | +0.00 to +0.00 |
| verifier, sample candidates, extended grid | 12 | 2% of 111 | 1% of 106 | -0.79 | -2.63 to +0.20 |


## Structural rules — sharp set
roles: Counter({'Q': 4120, 'R': 1336, 'P': 865})

pi = 5.5%; all items (rules have no tuned parameter)

| rule | fix | harm | net/100 | 95% CI | breakeven pi |
| no probe: always damp a random P unit (mild) | 28% of 196 | 10% of 196 | -7.65 | -11.70 to -3.73 | 26% |
| always damp best P unit (mild) | 34% of 196 | 13% of 196 | -10.66 | -15.31 to -6.23 | 28% |
| damp top supporter iff it is in P (mild) | 19% of 196 | 2% of 196 | -0.86 | -2.99 to +0.75 | 10% |
| damp top supporter iff in P and sup>0.5 (mild) | 18% of 196 | 2% of 196 | -0.92 | -3.02 to +0.72 | 10% |
| no probe: always damp a random P unit (strong) | 40% of 196 | 14% of 196 | -10.83 | -15.65 to -6.38 | 26% |
| always damp best P unit (strong) | 43% of 196 | 14% of 196 | -11.14 | -15.88 to -6.64 | 25% |
| damp top supporter iff it is in P (strong) | 24% of 196 | 2% of 196 | -0.13 | -2.00 to +1.32 | 6% |
| damp top supporter iff in P and sup>0.5 (strong) | 22% of 196 | 2% of 196 | -0.24 | -2.14 to +1.18 | 7% |
