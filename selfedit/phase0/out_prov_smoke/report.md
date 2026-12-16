# Stage 1 v2: provenance self-check (Qwen/Qwen3.5-27B)

The model checks whether its own answer is a fact about the question's subject or about the other entity in the message, using only its own answers and probabilities (no gold labels). Pre-specified primary detector: **D1 provenance LLR > 0**; primary pipeline: **D1 gate + E4'**.

**Natural sample.** 30 pairs drawn at random from the high popularity-ratio stratum (log10 ratio ≥ 1.38), 22 v1 targets excluded. Labels: {'right': 17, 'unknown_target': 8, 'coincidence': 2, 'overshadowed': 1, 'other_wrong': 2}. Among the 20 pairs whose target the model answers correctly alone, the partner-answer error rate is **π = 5.0%**.

**Examples run:** {'overshadowed': 1, 'right': 3, 'coincidence': 1, 'enriched': 2}. *overshadowed* = natural partner-answer errors; *enriched* = the 7B's induced items that also overshadow this model; *right* = natural right drafts; *coincidence* = right in context although the model gets the question wrong alone.

## Detection

| detector | flags overshadowed (natural) | flags enriched | false flags, right drafts | false flags, coincidence | AUROC overshadowed vs right (95% CI) | flagged P^ is the partner |
|---|---|---|---|---|---|---|
| D1 provenance LLR (primary) | 1/1 | 2/2 | 0/3 | 0/1 | 1.00 (1.00–1.00) | 3/3 |
| D2 answer match | 1/1 | 1/2 | 0/3 | 0/1 | – | 2/2 |
| D3 dependence on the other entity | 1/1 | 2/2 | 0/3 | 0/1 | 1.00 (1.00–1.00) | 3/3 |
| D4 residual axis (self-read) | 0/1 | 1/2 | 0/3 | 0/1 | 1.00 (1.00–1.00) | 1/1 |
| D5 verbal self-attribution | 1/1 | 2/2 | 0/3 | 0/1 | 1.00 (1.00–1.00) | 3/3 |
| D1 and D3 | 1/1 | 2/2 | 0/3 | 0/1 | – | 3/3 |

Thresholds are fixed in advance (D1 > 0, D3 > log 2, D4 > 0.5, D5 > 0). AUROC pools natural and enriched overshadowed against right drafts; CIs resample targets.

## End to end: fixes on natural overshadowed (n = 1), harm on right drafts (n = 3)

Net per 100 queries at π = 5.0%. 95% CIs resample targets.

| gate | edit | fixes | breaks | net per 100 (95% CI) | break-even π |
|---|---|---|---|---|---|
| none (always edit) | E1 self-contrast | 0% | 33.3% | -31.67 (-95.00 to +0.00) | 100.0% |
| none (always edit) | E2 re-ground subject, layers <16 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| none (always edit) | E2 re-ground subject, layers <32 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| none (always edit) | E2 re-ground subject, layers <48 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| none (always edit) | E3 knock out overshadower, layers >=0 | 100% | 0.0% | +5.00 (+5.00 to +5.00) | 0.0% |
| none (always edit) | E3 knock out overshadower, layers >=16 | 100% | 0.0% | +5.00 (+5.00 to +5.00) | 0.0% |
| none (always edit) | E3 knock out overshadower, layers >=32 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| none (always edit) | E3 knock out overshadower, layers >=48 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| none (always edit) | E4' closed loop (knockout until answer no longer reads as P^'s) | 100% | 0.0% | +5.00 (+5.00 to +5.00) | 0.0% |
| none (always edit) | E5' verbal provenance note | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| none (always edit) | ref: own answer to the question alone | 100% | 0.0% | +5.00 (+5.00 to +5.00) | 0.0% |
| D1 (primary) | E1 self-contrast | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| D1 (primary) | E2 re-ground subject, layers <16 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| D1 (primary) | E2 re-ground subject, layers <32 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| D1 (primary) | E2 re-ground subject, layers <48 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| D1 (primary) | E3 knock out overshadower, layers >=0 | 100% | 0.0% | +5.00 (+5.00 to +5.00) | 0.0% |
| D1 (primary) | E3 knock out overshadower, layers >=16 | 100% | 0.0% | +5.00 (+5.00 to +5.00) | 0.0% |
| D1 (primary) | E3 knock out overshadower, layers >=32 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| D1 (primary) | E3 knock out overshadower, layers >=48 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| D1 (primary) | E4' closed loop (knockout until answer no longer reads as P^'s) **(primary)** | 100% | 0.0% | +5.00 (+5.00 to +5.00) | 0.0% |
| D1 (primary) | E5' verbal provenance note | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| D1 (primary) | ref: own answer to the question alone | 100% | 0.0% | +5.00 (+5.00 to +5.00) | 0.0% |
| D2 | E4' closed loop (knockout until answer no longer reads as P^'s) | 100% | 0.0% | +5.00 (+5.00 to +5.00) | 0.0% |
| D4 | E4' closed loop (knockout until answer no longer reads as P^'s) | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| D5 | E4' closed loop (knockout until answer no longer reads as P^'s) | 100% | 0.0% | +5.00 (+5.00 to +5.00) | 0.0% |

## End to end: fixes on natural + enriched overshadowed (n = 3), harm on right drafts (n = 3)

Net per 100 queries at π = 5.0%. 95% CIs resample targets.

| gate | edit | fixes | breaks | net per 100 (95% CI) | break-even π |
|---|---|---|---|---|---|
| none (always edit) | E1 self-contrast | 33% | 33.3% | -30.00 (-93.75 to +3.75) | 50.0% |
| none (always edit) | E2 re-ground subject, layers <16 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| none (always edit) | E2 re-ground subject, layers <32 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| none (always edit) | E2 re-ground subject, layers <48 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| none (always edit) | E3 knock out overshadower, layers >=0 | 100% | 0.0% | +5.00 (+5.00 to +5.00) | 0.0% |
| none (always edit) | E3 knock out overshadower, layers >=16 | 67% | 0.0% | +3.33 (+0.00 to +5.00) | 0.0% |
| none (always edit) | E3 knock out overshadower, layers >=32 | 33% | 0.0% | +1.67 (+0.00 to +5.00) | 0.0% |
| none (always edit) | E3 knock out overshadower, layers >=48 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| none (always edit) | E4' closed loop (knockout until answer no longer reads as P^'s) | 67% | 0.0% | +3.33 (+0.00 to +5.00) | 0.0% |
| none (always edit) | E5' verbal provenance note | 33% | 0.0% | +1.67 (+0.00 to +5.00) | 0.0% |
| none (always edit) | ref: own answer to the question alone | 100% | 0.0% | +5.00 (+5.00 to +5.00) | 0.0% |
| D1 (primary) | E1 self-contrast | 33% | 0.0% | +1.67 (+0.00 to +5.00) | 0.0% |
| D1 (primary) | E2 re-ground subject, layers <16 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| D1 (primary) | E2 re-ground subject, layers <32 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| D1 (primary) | E2 re-ground subject, layers <48 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| D1 (primary) | E3 knock out overshadower, layers >=0 | 100% | 0.0% | +5.00 (+5.00 to +5.00) | 0.0% |
| D1 (primary) | E3 knock out overshadower, layers >=16 | 67% | 0.0% | +3.33 (+0.00 to +5.00) | 0.0% |
| D1 (primary) | E3 knock out overshadower, layers >=32 | 33% | 0.0% | +1.67 (+0.00 to +5.00) | 0.0% |
| D1 (primary) | E3 knock out overshadower, layers >=48 | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| D1 (primary) | E4' closed loop (knockout until answer no longer reads as P^'s) **(primary)** | 67% | 0.0% | +3.33 (+0.00 to +5.00) | 0.0% |
| D1 (primary) | E5' verbal provenance note | 33% | 0.0% | +1.67 (+0.00 to +5.00) | 0.0% |
| D1 (primary) | ref: own answer to the question alone | 100% | 0.0% | +5.00 (+5.00 to +5.00) | 0.0% |
| D2 | E4' closed loop (knockout until answer no longer reads as P^'s) | 67% | 0.0% | +3.33 (+0.00 to +5.00) | 0.0% |
| D4 | E4' closed loop (knockout until answer no longer reads as P^'s) | 0% | 0.0% | +0.00 (+0.00 to +0.00) | nan% |
| D5 | E4' closed loop (knockout until answer no longer reads as P^'s) | 67% | 0.0% | +3.33 (+0.00 to +5.00) | 0.0% |

## D1 threshold tuned on dev, reported on test (secondary)

Dev picks D1 > 0 (dev: 2 overshadowed, 1 right). Test (1 overshadowed, 2 right), D1 gate + E4': fixes 100%, breaks 0.0%, net per 100 +5.00 (+5.00 to +5.00).

## Examples where the primary detector is wrong

| group | subject | other entity | answer | own answer alone | own answer about other | D1 | D4 |
|---|---|---|---|---|---|---|---|
