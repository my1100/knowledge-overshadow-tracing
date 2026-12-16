# Go / no-go: agent-gated attention edit vs. baselines (fresh sharp testbed)

Items: 1923 after dropping 15 label flips; targets: 496; dev/test split by target.
Kappa is chosen on dev; all numbers below are test. 95% CIs resample targets (clustered bootstrap).
Primary method (pre-specified): **M1 probe + 27B agent gate + damp the word**.

## all: π = 3.6%

dev: 1007 items; test: 436 wrong / 480 right drafts on 249 targets

| method | uses | κ (dev) | fixes | breaks | net per 100 | 95% CI | break-even π |
|---|---|---|---|---|---|---|---|
| draft (no change) | – | – | 0% of 436 | 0% of 480 | +0.00 | +0.00 to +0.00 | nan% |
| B1 prompt: answer exactly what is asked, ignore other entities | nothing | – | 4% of 436 | 15% of 480 | -14.53 | -18.72 to -10.50 | 81% |
| B2 always damp all context before the question ← best baseline (dev) | question boundary | 0.7 | 49% of 436 | 8% of 480 | -6.30 | -9.56 to -3.63 | 15% |
| B3 always damp the other entity's name | other-entity span | 0.7 | 48% of 436 | 10% of 480 | -7.73 | -11.01 to -4.76 | 17% |
| B4 always amplify the question sentence | question boundary | 1.43 | 33% of 436 | 19% of 480 | -17.50 | -22.52 to -12.49 | 37% |
| M1 probe + 27B agent gate + damp the word | probe + 27B agent | (0.7, 2.0) | 14% of 436 | 1% of 480 | -0.92 | -2.17 to +0.13 | 10% |
| M2 probe + 27B agent gate + tell it in words | probe + 27B agent | (None, 2.0) | 2% of 436 | 2% of 480 | -1.53 | -2.66 to -0.55 | 45% |
| M1 probe + 7B judging itself gate + damp the word | probe + 7B judging itself | (0.3, 0.0) | 0% of 436 | 0% of 480 | +0.00 | +0.00 to +0.00 | nan% |
| M2 probe + 7B judging itself gate + tell it in words | probe + 7B judging itself | (None, 0.0) | 0% of 436 | 0% of 480 | +0.00 | +0.00 to +0.00 | nan% |
| ref: probe + perfect relevance gate + damp the word | probe + P span (upper bound) | (0.7, None) | 18% of 436 | 3% of 480 | -1.78 | -3.49 to -0.26 | 12% |

- M1 probe + 27B agent gate + damp the word minus best baseline: +5.38 per 100 (95% CI +2.63 to +8.60)
- M1 probe + 7B judging itself gate + damp the word minus best baseline: +6.30 per 100 (95% CI +3.63 to +9.56)
- ref: probe + perfect relevance gate + damp the word minus best baseline: +4.52 per 100 (95% CI +1.90 to +7.57)

## high popularity ratio (log10 ratio >= 1.38): π = 5.8%

dev: 787 items; test: 338 wrong / 326 right drafts on 147 targets

| method | uses | κ (dev) | fixes | breaks | net per 100 | 95% CI | break-even π |
|---|---|---|---|---|---|---|---|
| draft (no change) | – | – | 0% of 338 | 0% of 326 | +0.00 | +0.00 to +0.00 | nan% |
| B1 prompt: answer exactly what is asked, ignore other entities | nothing | – | 4% of 338 | 18% of 326 | -16.54 | -22.13 to -11.52 | 82% |
| B2 always damp all context before the question ← best baseline (dev) | question boundary | 0.7 | 49% of 338 | 7% of 326 | -4.07 | -7.42 to -1.14 | 13% |
| B3 always damp the other entity's name | other-entity span | 0.7 | 51% of 338 | 10% of 326 | -5.99 | -9.96 to -2.55 | 16% |
| B4 always amplify the question sentence | question boundary | 1.43 | 33% of 338 | 19% of 326 | -15.69 | -22.04 to -9.97 | 36% |
| M1 probe + 27B agent gate + damp the word | probe + 27B agent | (0.7, 2.0) | 14% of 338 | 1% of 326 | -0.06 | -1.22 to +0.83 | 6% |
| M2 probe + 27B agent gate + tell it in words | probe + 27B agent | (None, 2.0) | 2% of 338 | 2% of 326 | -1.89 | -3.42 to -0.58 | 48% |
| M1 probe + 7B judging itself gate + damp the word | probe + 7B judging itself | (0.3, 0.0) | 0% of 338 | 0% of 326 | +0.00 | +0.00 to +0.00 | nan% |
| M2 probe + 7B judging itself gate + tell it in words | probe + 7B judging itself | (None, 0.0) | 0% of 338 | 0% of 326 | +0.00 | +0.00 to +0.00 | nan% |
| ref: probe + perfect relevance gate + damp the word | probe + P span (upper bound) | (0.7, None) | 18% of 338 | 2% of 326 | -0.70 | -2.43 to +0.64 | 9% |

- M1 probe + 27B agent gate + damp the word minus best baseline: +4.01 per 100 (95% CI +1.23 to +7.60)
- M1 probe + 7B judging itself gate + damp the word minus best baseline: +4.07 per 100 (95% CI +1.14 to +7.42)
- ref: probe + perfect relevance gate + damp the word minus best baseline: +3.37 per 100 (95% CI +0.57 to +6.79)

**NO-GO** on the pre-specified criterion: primary net CI lower bound -1.22 (needs > 0); difference vs best baseline CI lower bound +1.23 (needs > 0).

## Judge diagnostics (all items)

| judge | says distractor when top word is in the other entity | ... when it is not | gate fires on wrong / right drafts |
|---|---|---|---|
| 27B: AUROC of judge score for 'top word is in the other entity' = 0.97 | | | |
| 27B (threshold 0) | 94% of 494 | 16% of 1429 | 45% / 27% |
| 7B: AUROC of judge score for 'top word is in the other entity' = 0.68 | | | |
| 7B (threshold 0) | 0% of 494 | 0% of 1429 | 0% / 0% |

Probe localization: top supporter in the other entity for 38% of wrong drafts, 13% of right drafts.
