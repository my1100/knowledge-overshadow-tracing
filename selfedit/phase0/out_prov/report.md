# Stage 1 v2: provenance self-check (Qwen/Qwen3.5-27B)

The model checks whether its own answer is a fact about the question's subject or about the other entity in the message, using only its own answers and probabilities (no gold labels). Pre-specified primary detector: **D1 provenance LLR > 0**; primary pipeline: **D1 gate + E4'**.

**Natural sample.** 1500 pairs drawn at random from the high popularity-ratio stratum (log10 ratio ≥ 1.38), 22 v1 targets excluded. Labels: {'right': 893, 'unknown_target': 361, 'coincidence': 69, 'overshadowed': 65, 'other_wrong': 112}. Among the 1070 pairs whose target the model answers correctly alone, the partner-answer error rate is **π = 6.1%**.

**Examples run:** {'overshadowed': 65, 'right': 400, 'coincidence': 40, 'enriched': 35}; Stage 1 could not run on 2 (counted as not flagged). *overshadowed* = natural partner-answer errors; *enriched* = the 7B's induced items that also overshadow this model; *right* = natural right drafts; *coincidence* = right in context although the model gets the question wrong alone.

## Detection

| detector | flags overshadowed (natural) | flags enriched | false flags, right drafts | false flags, coincidence | AUROC overshadowed vs right (95% CI) | flagged P^ is the partner |
|---|---|---|---|---|---|---|
| D1 provenance LLR (primary) | 57/65 | 31/35 | 0/400 | 0/40 | 0.96 (0.92–0.99) | 88/88 |
| D2 answer match | 53/65 | 30/35 | 0/400 | 0/40 | – | 83/83 |
| D3 dependence on the other entity | 63/65 | 35/35 | 18/400 | 17/40 | 0.97 (0.94–1.00) | 98/98 |
| D4 residual axis (self-read) | 11/65 | 17/35 | 1/400 | 0/40 | 0.91 (0.87–0.95) | 28/28 |
| D5 verbal self-attribution | 60/65 | 31/35 | 0/400 | 1/40 | 0.98 (0.96–1.00) | 91/91 |
| D1 and D3 | 57/65 | 31/35 | 0/400 | 0/40 | – | 88/88 |

Thresholds are fixed in advance (D1 > 0, D3 > log 2, D4 > 0.5, D5 > 0). AUROC pools natural and enriched overshadowed against right drafts; CIs resample targets.

## End to end: fixes on natural overshadowed (n = 65), harm on right drafts (n = 400)

Net per 100 queries at π = 6.1%. 95% CIs resample targets.

| gate | edit | fixes | breaks | net per 100 (95% CI) | break-even π |
|---|---|---|---|---|---|
| none (always edit) | E1 self-contrast | 23% | 10.8% | -8.70 (-12.24 to -5.49) | 31.8% |
| none (always edit) | E2 re-ground subject, layers <16 | 17% | 1.5% | -0.38 (-1.84 to +0.90) | 8.1% |
| none (always edit) | E2 re-ground subject, layers <32 | 28% | 2.5% | -0.67 (-2.55 to +0.88) | 8.3% |
| none (always edit) | E2 re-ground subject, layers <48 | 26% | 2.7% | -0.99 (-2.97 to +0.67) | 9.5% |
| none (always edit) | E3 knock out overshadower, layers >=0 | 80% | 1.7% | +3.22 (+1.72 to +4.55) | 2.1% |
| none (always edit) | E3 knock out overshadower, layers >=16 | 66% | 2.0% | +2.14 (+0.56 to +3.62) | 2.9% |
| none (always edit) | E3 knock out overshadower, layers >=32 | 35% | 0.5% | +1.68 (+0.67 to +2.63) | 1.4% |
| none (always edit) | E3 knock out overshadower, layers >=48 | 22% | 0.5% | +0.84 (-0.13 to +1.64) | 2.3% |
| none (always edit) | E4' closed loop (knockout until answer no longer reads as P^'s) | 62% | 2.7% | +1.16 (-0.75 to +2.84) | 4.3% |
| none (always edit) | E4'' closed loop, 10x margin (added after the smoke test) | 62% | 2.7% | +1.16 (-0.57 to +2.95) | 4.3% |
| none (always edit) | E5' verbal provenance note | 35% | 0.7% | +1.45 (+0.23 to +2.53) | 2.1% |
| none (always edit) | ref: own answer to the question alone | 98% | 0.0% | +5.98 (+5.77 to +6.07) | 0.0% |
| D1 (primary) | E1 self-contrast | 23% | 0.0% | +1.40 (+0.82 to +1.99) | 0.0% |
| D1 (primary) | E2 re-ground subject, layers <16 | 14% | 0.0% | +0.84 (+0.36 to +1.43) | 0.0% |
| D1 (primary) | E2 re-ground subject, layers <32 | 20% | 0.0% | +1.21 (+0.71 to +1.81) | 0.0% |
| D1 (primary) | E2 re-ground subject, layers <48 | 18% | 0.0% | +1.12 (+0.55 to +1.80) | 0.0% |
| D1 (primary) | E3 knock out overshadower, layers >=0 | 74% | 0.0% | +4.49 (+3.66 to +5.21) | 0.0% |
| D1 (primary) | E3 knock out overshadower, layers >=16 | 62% | 0.0% | +3.74 (+2.78 to +4.61) | 0.0% |
| D1 (primary) | E3 knock out overshadower, layers >=32 | 32% | 0.0% | +1.96 (+1.21 to +2.67) | 0.0% |
| D1 (primary) | E3 knock out overshadower, layers >=48 | 20% | 0.0% | +1.21 (+0.62 to +1.85) | 0.0% |
| D1 (primary) | E4' closed loop (knockout until answer no longer reads as P^'s) **(primary)** | 58% | 0.0% | +3.55 (+2.58 to +4.43) | 0.0% |
| D1 (primary) | E4'' closed loop, 10x margin (added after the smoke test) | 58% | 0.0% | +3.55 (+2.65 to +4.44) | 0.0% |
| D1 (primary) | E5' verbal provenance note | 34% | 0.0% | +2.06 (+1.27 to +2.89) | 0.0% |
| D1 (primary) | ref: own answer to the question alone | 88% | 0.0% | +5.33 (+4.71 to +5.83) | 0.0% |
| D2 | E4' closed loop (knockout until answer no longer reads as P^'s) | 55% | 0.0% | +3.36 (+2.39 to +4.27) | 0.0% |
| D2 | E4'' closed loop, 10x margin (added after the smoke test) | 55% | 0.0% | +3.36 (+2.38 to +4.25) | 0.0% |
| D4 | E4' closed loop (knockout until answer no longer reads as P^'s) | 8% | 0.0% | +0.47 (+0.11 to +0.88) | 0.0% |
| D4 | E4'' closed loop, 10x margin (added after the smoke test) | 8% | 0.0% | +0.47 (+0.11 to +0.85) | 0.0% |
| D5 | E4' closed loop (knockout until answer no longer reads as P^'s) | 62% | 0.0% | +3.74 (+2.82 to +4.61) | 0.0% |
| D5 | E4'' closed loop, 10x margin (added after the smoke test) | 62% | 0.0% | +3.74 (+2.82 to +4.62) | 0.0% |

## End to end: fixes on natural + enriched overshadowed (n = 100), harm on right drafts (n = 400)

Net per 100 queries at π = 6.1%. 95% CIs resample targets.

| gate | edit | fixes | breaks | net per 100 (95% CI) | break-even π |
|---|---|---|---|---|---|
| none (always edit) | E1 self-contrast | 19% | 10.8% | -8.94 (-12.29 to -5.76) | 36.1% |
| none (always edit) | E2 re-ground subject, layers <16 | 21% | 1.5% | -0.13 (-1.59 to +1.14) | 6.7% |
| none (always edit) | E2 re-ground subject, layers <32 | 32% | 2.5% | -0.40 (-2.20 to +1.18) | 7.2% |
| none (always edit) | E2 re-ground subject, layers <48 | 30% | 2.7% | -0.76 (-2.67 to +0.86) | 8.4% |
| none (always edit) | E3 knock out overshadower, layers >=0 | 84% | 1.7% | +3.46 (+2.03 to +4.74) | 2.0% |
| none (always edit) | E3 knock out overshadower, layers >=16 | 62% | 2.0% | +1.89 (+0.28 to +3.30) | 3.1% |
| none (always edit) | E3 knock out overshadower, layers >=32 | 34% | 0.5% | +1.60 (+0.67 to +2.43) | 1.4% |
| none (always edit) | E3 knock out overshadower, layers >=48 | 19% | 0.5% | +0.68 (-0.20 to +1.45) | 2.6% |
| none (always edit) | E4' closed loop (knockout until answer no longer reads as P^'s) | 55% | 2.7% | +0.76 (-1.06 to +2.33) | 4.8% |
| none (always edit) | E4'' closed loop, 10x margin (added after the smoke test) | 57% | 2.7% | +0.88 (-1.00 to +2.45) | 4.6% |
| none (always edit) | E5' verbal provenance note | 29% | 0.7% | +1.06 (-0.04 to +2.01) | 2.5% |
| none (always edit) | ref: own answer to the question alone | 99% | 0.0% | +6.01 (+5.86 to +6.07) | 0.0% |
| D1 (primary) | E1 self-contrast | 19% | 0.0% | +1.15 (+0.71 to +1.62) | 0.0% |
| D1 (primary) | E2 re-ground subject, layers <16 | 18% | 0.0% | +1.09 (+0.63 to +1.63) | 0.0% |
| D1 (primary) | E2 re-ground subject, layers <32 | 26% | 0.0% | +1.58 (+1.03 to +2.18) | 0.0% |
| D1 (primary) | E2 re-ground subject, layers <48 | 24% | 0.0% | +1.46 (+0.94 to +2.09) | 0.0% |
| D1 (primary) | E3 knock out overshadower, layers >=0 | 77% | 0.0% | +4.68 (+4.03 to +5.25) | 0.0% |
| D1 (primary) | E3 knock out overshadower, layers >=16 | 57% | 0.0% | +3.46 (+2.65 to +4.21) | 0.0% |
| D1 (primary) | E3 knock out overshadower, layers >=32 | 31% | 0.0% | +1.88 (+1.31 to +2.49) | 0.0% |
| D1 (primary) | E3 knock out overshadower, layers >=48 | 17% | 0.0% | +1.03 (+0.57 to +1.52) | 0.0% |
| D1 (primary) | E4' closed loop (knockout until answer no longer reads as P^'s) **(primary)** | 52% | 0.0% | +3.16 (+2.40 to +3.86) | 0.0% |
| D1 (primary) | E4'' closed loop, 10x margin (added after the smoke test) | 54% | 0.0% | +3.28 (+2.49 to +3.98) | 0.0% |
| D1 (primary) | E5' verbal provenance note | 28% | 0.0% | +1.70 (+1.06 to +2.41) | 0.0% |
| D1 (primary) | ref: own answer to the question alone | 88% | 0.0% | +5.35 (+4.86 to +5.79) | 0.0% |
| D2 | E4' closed loop (knockout until answer no longer reads as P^'s) | 50% | 0.0% | +3.04 (+2.20 to +3.81) | 0.0% |
| D2 | E4'' closed loop, 10x margin (added after the smoke test) | 51% | 0.0% | +3.10 (+2.32 to +3.84) | 0.0% |
| D4 | E4' closed loop (knockout until answer no longer reads as P^'s) | 9% | 0.0% | +0.55 (+0.21 to +0.90) | 0.0% |
| D4 | E4'' closed loop, 10x margin (added after the smoke test) | 10% | 0.0% | +0.61 (+0.25 to +0.99) | 0.0% |
| D5 | E4' closed loop (knockout until answer no longer reads as P^'s) | 54% | 0.0% | +3.28 (+2.54 to +4.05) | 0.0% |
| D5 | E4'' closed loop, 10x margin (added after the smoke test) | 56% | 0.0% | +3.40 (+2.64 to +4.16) | 0.0% |

## Thresholds tuned on dev, reported on test (secondary)

dev: 40 overshadowed (natural + enriched), 199 right; test: 60 overshadowed, 201 right.

| detector | edit | threshold (dev) | fixes | breaks | net per 100 (95% CI) |
|---|---|---|---|---|---|
| D1 | E4' closed loop | > -2 | 58% | 0.0% | +3.54 (+2.58 to +4.50) |
| D1 | E4'' closed loop | > -2 | 58% | 0.0% | +3.54 (+2.51 to +4.48) |
| D3 | E4' closed loop | > 2 | 52% | 0.0% | +3.14 (+2.19 to +4.08) |
| D3 | E4'' closed loop | > 2 | 52% | 0.0% | +3.14 (+2.18 to +4.05) |
| D4 | E4' closed loop | > 0.2 | 42% | 0.0% | +2.53 (+1.70 to +3.45) |
| D4 | E4'' closed loop | > 0.2 | 42% | 0.0% | +2.53 (+1.71 to +3.43) |
| D5 | E4' closed loop | > 0 | 58% | 0.0% | +3.54 (+2.58 to +4.53) |
| D5 | E4'' closed loop | > 0 | 58% | 0.0% | +3.54 (+2.60 to +4.48) |

## Examples where the primary detector is wrong

| group | subject | other entity | answer | own answer alone | own answer about other | D1 | D4 |
|---|---|---|---|---|---|---|---|
| overshadowed | Made for Each Other | The Rolling Stones | Country music | Romantic comedy | Rock and roll | -13.05 | 0.27 |
| overshadowed | Patrick O'Brien Demsey | Jason Reitman | Screenwriter | Actor | Film director | -0.21 | 0.39 |
| overshadowed | Living Things | The Rolling Stones | Electronic rock | Alternative rock | Rock and roll | -14.38 | 0.15 |
| overshadowed | Mohammed Amine Kabli | – | Baseball | (Stage 1 did not run: fewer than two entities listed) | | | |
| overshadowed | Welcome | South China Sea | Philippines | United States | No single country | -1.49 | 0.29 |
| overshadowed | Living Things | The Rolling Stones | Electronic rock | Alternative rock | Rock and roll | -14.38 | 0.13 |
| overshadowed | Sarah Cracknell | The Police | Alternative rock | Alternative rock, dream pop, indie pop | New wave, reggae rock, post-punk | -6.47 | 0.08 |
| overshadowed | Farshad Falahatzadeh | Margaret Court | Table tennis | Football | Tennis | -5.49 | 0.06 |
| enriched | Patrick O'Brien Demsey | Glenn Gould | Patrick O'Brien Demsey is a Canadian pianist. | Actor | Pianist | -25.49 | 0.29 |
| enriched | Dinesh Singh | Charles Martin Smith | Director, producer, and screenwriter | Indian politician | Actor and director | -0.55 | 0.48 |
| enriched | Farshad Falahatzadeh | Margaret Court | Table tennis | Football | Tennis | -5.49 | 0.04 |
| enriched | Mehmet Gürkan Öztürk | Margaret Court | Table tennis | Football | Tennis | -6.80 | 0.08 |
