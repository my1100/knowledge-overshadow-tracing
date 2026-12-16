# Backward question likelihood as an arbiter (OLMo-3.1-32B-Instruct, MuSiQue dev)

Pre-registration: PREREG_MUSIQUE.md, "Backward question likelihood as an arbiter between candidate answers". Items 2 (1 right, 1 wrong). s(a) = sum of log p(question tokens | documents, a). Unedited model, stored candidates only. Numbers only.

## 1. Pairwise accuracy on decisive draft-vs-alternative pairs

A pair: alternative differs from the draft, is not a refusal, exactly one of the two is right. Accuracy = share where the right one has the higher s (ties 0.5); 95% cluster bootstrap (final-hop clusters).

| pairs | n | accuracy | 95% interval | accuracy when alternative right / when draft right |
|---|---|---|---|---|
| **primary: a_dec and power pooled** | 1 (1 alternative right) | 1.000 | 1.000 to 1.000 | 1.00 / nan |
| a_dec only | 0 | | | |
| power only | 1 (1 alternative right) | 1.000 | 1.000 to 1.000 | 1.00 / nan |
| pooled, alternative <= 8 words | 1 (1 alternative right) | 1.000 | 1.000 to 1.000 | 1.00 / nan |
| pooled, alternative > 8 words | 0 | | | |
| pooled, refusals included | 1 (1 alternative right) | 1.000 | 1.000 to 1.000 | 1.00 / nan |

Refusal alternatives on decisive pairs: 0; s prefers the refusal on 0.

By cause label (pooled primary pairs; right items listed as 'right'):

| group | pairs | accuracy |
|---|---|---|
| cannot use the evidence | 1 | 1.00 |

Pre-registered verdict on the primary: **pass** (pass: >= 0.80 with lower bound >= 0.65; partial 0.65-0.80; fail < 0.65).

## 2. Gold vs wrong draft

s(gold) > s(draft) on 0.000 of 1 wrong items (95% 0.000 to 0.000).

## 3. Switch rules (final = draft unless stated; scored against the stored draft)

| rule | switches on right | broken | switches on wrong | fixed | net | per-item net (95%) | paired vs m17 primary | paired vs always-a_dec |
|---|---|---|---|---|---|---|---|---|
| (a) a_dec if s(a_dec) > s(draft) | 1 | 0 | 1 | 1 | +1 | +0.500 (+0.000 to +1.000) | +0.500 (+0.000 to +1.000) | +0.500 (+0.000 to +1.000) |
| (b) power if s(power) > s(draft) | 0 | 0 | 1 | 1 | +1 | +0.500 (+0.000 to +1.000) | +0.500 (+0.000 to +1.000) | +0.500 (+0.000 to +1.000) |
| **(c) arbiter: argmax s over {draft, a_dec, power}** | 1 | 0 | 1 | 1 | +1 | +0.500 (+0.000 to +1.000) | +0.500 (+0.000 to +1.000) | +0.500 (+0.000 to +1.000) |
| m17 primary (reference) | 0 | 0 | 0 | 0 | +0 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| always a_dec when it differs (reference) | 0 | 0 | 0 | 0 | +0 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| short non-refusal a_dec (post hoc reference) | 0 | 0 | 0 | 0 | +0 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |

## 4. Draft-only signal

AUC (wrong above right) of s(null) - s(draft): 0.000; per question token: 0.000. Median s(draft) - s(null): right -0.20, wrong -0.03; s(gold) - s(null) on wrong items -0.19.

## 5. Localisation: question tokens with the largest log p gain for the right candidate over the wrong one

### a_dec pairs (0)


### power pairs (1)

- OK  Q: Who led the military expedition to where now Min dialects are spoken on border with Zhejiang? | right: Chen Zheng and his son Chen Yuanguang | wrong: Wang Chao and Wang Shenzhi | s(right) - s(wrong) +0.13 | top tokens: 'Who' +0.10, 'led' +0.05, 'now' +0.04

Compute: 0.2 s per item, 1.0 prefills per item.
