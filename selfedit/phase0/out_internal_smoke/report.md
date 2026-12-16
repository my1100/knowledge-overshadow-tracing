# Mechanism check: single-pass internal signals (Qwen3.5-27B)

9 prompts: 2 overshadowed (natural + enriched), 1 right drafts, 0 coincidence, 6 context-condition prompts (A distractor, B informative, D misleading fact, E informative with pronoun). Gold spans are used only to score the signals.

Decomposition exactness: the per-token parts rebuild every mixer's output at the answer position with median relative error 0.62% (max 0.88%, bf16 rounding).

## 1. Finding the subject internally

R̂ = the user-message token the question's '?' reads most (contribution norms). Hit = R̂ is a token of the gold subject.

| reads used | hit, prov prompts | hit, context prompts |
|---|---|---|
| layers 0-15 | 100% (n=3) | 100% (n=6) |
| all layers | 67% (n=3) | 100% (n=6) |

## 2. Which internal signal points at the overshadower?

For each signal: share of the user-message mass on the gold partner (P) and subject (R) tokens; *P top* = the top non-subject token is a partner token; AUROC = how well (P share − R share) separates overshadowed from right answers.

| signal | P share, overshadowed | P share, right | R share, overshadowed | R share, right | P top, overshadowed | AUROC |
|---|---|---|---|---|---|---|
| direct supply, layers 0-15 | 0.16 | 0.31 | 0.13 | 0.00 | 0% | 0.00 |
| direct supply, layers 16-31 | 0.09 | 0.00 | 0.06 | 0.14 | 0% | 1.00 |
| direct supply, layers 32-63 | 0.00 | 0.20 | 0.18 | 0.00 | 0% | 0.00 |
| direct supply, all layers | 0.03 | 0.16 | 0.16 | 0.00 | 0% | 0.00 |
| two-hop supply | 0.12 | 0.22 | 0.20 | 0.07 | 0% | 0.00 |
| '?' reads, layers 0-15 | 0.08 | 0.13 | 0.35 | 0.33 | 0% | 0.50 |
| '?' reads, all layers | 0.10 | 0.14 | 0.34 | 0.41 | 0% | 0.50 |
| suffix rollout, layers 0-15 | 0.29 | 0.14 | 0.10 | 0.02 | 50% | 0.50 |
| '?' rollout, layers 0-15 | 0.34 | 0.14 | 0.09 | 0.01 | 50% | 0.50 |
| name familiarity gap, P − R (output logits) | – | – | – | – | – | 0.00 |
| answer confidence (lower = flag) | – | – | – | – | – | 0.50 |

## 3. Copy vs recall (context prompts)

Share of direct answer supply (all layers) and two-hop supply on the stated-answer span (ANS) and on the partner (P).

| condition | n | direct supply on ANS | direct supply on P | two-hop on ANS | two-hop on P |
|---|---|---|---|---|---|
| A | 6 | – | 0.33 | – | 0.18 |

## 4. Where must the partner be blocked? (gold partner span)

Overshadowed n = 2, right drafts n = 0. *fixed* = correct after the block; *broken* = a right answer made wrong.

| block | fixed (overshadowed) | broken (right drafts) |
|---|---|---|
| answer position only, all layers | 1/2 (50%) | 0/0 |
| suffix after the '?', all layers | 1/2 (50%) | 0/0 |
| every later position, from layer 0 | 2/2 (100%) | 0/0 |
| every later position, from layer 16 | 2/2 (100%) | 0/0 |
| every later position, from layer 32 | 1/2 (50%) | 0/0 |
| reference: filler knockout (earlier run) | 2/2 (100%) | – |

Mean seconds per prompt: 6.6 (with mediation: 24.3).
