# Phase 0 report: label-free attention-scaling probe (PopQA), kappa pair mild = (0.7, 1.43)

## 1. Noise floor and calibration

- tracer sign rule (classify_token, w.r.t. the draft) labels as overshadower/overshadowee: nan% of units in garbage prompts, 51% of irrelevant filler words, 55% of units in real prompts
- filler null: 150 prompts, 1588 filler units; |sup| 95th pct by confidence tertile (edges 0.55, 0.93): 0.853, 0.625, 0.625 nats
- calibrated rule (empirical filler null + BH q=0.1), split-half check: 0.28 significant filler units per held-out null prompt (8% of null prompts with any)
- real prompts: 2.44 significant units per prompt on average (of 16.1 units)

Valid items: Counter({'induced': 196, 'paired_correct': 196}); dropped: {'induced:label_flip': 4, 'paired_correct:label_flip': 4}

## 2. Detection: does the probe separate wrong from right drafts?

AUROC (higher score = predicted wrong; direction fixed in advance), 95% bootstrap CI.

**paired (induced vs paired_correct)**: n=392 (wrong=196)

| feature | AUROC | 95% CI |
|---|---|---|
| conf | 0.482 | 0.425–0.537 |
| margin | 0.500 | 0.444–0.557 |
| entropy | 0.479 | 0.421–0.535 |
| S_frag | 0.560 | 0.503–0.616 |
| S_comp | 0.618 | 0.559–0.671 |
| n_sig | 0.543 | 0.493–0.600 |
| max_sup | 0.496 | 0.435–0.555 |
| min_sup | 0.609 | 0.557–0.672 |
| flip | 0.536 | 0.507–0.566 |
| n_signrule | 0.518 | 0.460–0.573 |

Cross-validated logistic models: confidence-only 0.537, probe-only 0.613, confidence+probe 0.615; gain from adding probe = +0.078 (95% CI +0.013 to +0.139)

**natural solo (wrong vs correct)**: not enough items

## 3. Localization: does the top draft-supporter sit on the partner name?

| group | n | top unit in P | chance (P share of units) | top unit in R | mean sup: P / R / other | draft = partner's answer |
|---|---|---|---|---|---|---|
| induced | 196 | 44% | 15% | 26% | +0.539 / -0.451 / -0.040 | 99% |
| paired_correct | 196 | 13% | 13% | 51% | -0.240 / +0.226 / -0.008 | 3% |

## 4. Recovery: is the gold answer among the probe's flagged alternatives? (first token)

| group | n | gold in base top-10 | gold = base runner-up | gold = probe's top competitor (S_comp) |
|---|---|---|---|---|
| induced | 196 | 73% | 24% | 36% |

## 5. Headroom: edits at the commit token (contrastive redistribution, α=1, τ=0.2)

Natural prevalence of substantive wrong answers among paired queries: π = 5.5%

Outcome if the edit is applied to every item (no gate). An item with no rule edit keeps its draft.

| edit | group | n | edit run | answer changed | fixed (wrong→right) | broken (right→wrong) |
|---|---|---|---|---|---|---|
| oracle | induced | 196 | 121 | 110 | 106 (54%) | 0 (0%) |
| rule | induced | 196 | 102 | 91 | 47 (24%) | 0 (0%) |
| rule | paired_correct | 196 | 92 | 78 | 0 (0%) | 65 (33%) |
| random | induced | 196 | 102 | 32 | 12 (6%) | 0 (0%) |
| random | paired_correct | 196 | 92 | 28 | 0 (0%) | 24 (12%) |
| rule_uncal | induced | 196 | 196 | 170 | 67 (34%) | 0 (0%) |
| rule_uncal | paired_correct | 196 | 196 | 154 | 0 (0%) | 117 (60%) |

**Gated rule on paired queries, net accuracy change per 100 queries at prevalence π.** Gate = cross-validated P(wrong); edit only above threshold.

| gate | threshold | edited (wrong / right) | fix rate | harm rate | net per 100 |
|---|---|---|---|---|---|
| oracle gate (edit only wrong drafts) | – | 196 / 0 | 24% | 0% | +1.32 |
| no gate | – | 196 / 196 | 24% | 33% | -30.02 |
| confidence gate (best threshold, in-sample) | 0.57 | 10 / 10 | 1% | 2% | -1.90 |
| confidence+probe gate (best threshold, in-sample) | 0.72 | 11 / 9 | 3% | 4% | -3.21 |

## 6. Go / no-go

- Detection, paired set: probe-only AUROC 0.613; confidence+probe 0.615 vs confidence-only 0.537 (gain +0.078, CI +0.013 to +0.139)
- Localization: top supporter on partner in 44% of induced items (chance 15%; correct items 13%)
