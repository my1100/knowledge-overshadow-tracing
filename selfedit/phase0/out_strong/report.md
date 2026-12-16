# Phase 0 report: label-free attention-scaling probe (PopQA), kappa pair strong = (0.3, 3.0)

## 1. Noise floor and calibration

- tracer sign rule (classify_token, w.r.t. the draft) labels as overshadower/overshadowee: 41% of units in garbage prompts, 44% of irrelevant filler words, 33% of units in real prompts
- filler null: 150 prompts, 1565 filler units; |sup| 95th pct by confidence tertile (edges 0.37, 0.84): 2.406, 2.489, 2.641 nats
- calibrated rule (empirical filler null + BH q=0.1), split-half check: 0.40 significant filler units per held-out null prompt (11% of null prompts with any)
- real prompts: 1.10 significant units per prompt on average (of 13.3 units)

Valid items: Counter({'induced': 119, 'paired_correct': 117, 'natural_wrong': 60, 'natural_correct': 58}); dropped: {'induced:label_flip': 1, 'paired_correct:label_flip': 3, 'natural_correct:label_flip': 2}

## 2. Detection: does the probe separate wrong from right drafts?

AUROC (higher score = predicted wrong; direction fixed in advance), 95% bootstrap CI.

**paired (induced vs paired_correct)**: n=236 (wrong=119)

| feature | AUROC | 95% CI |
|---|---|---|
| conf | 0.685 | 0.614–0.751 |
| margin | 0.710 | 0.641–0.773 |
| entropy | 0.662 | 0.592–0.729 |
| S_frag | 0.430 | 0.362–0.508 |
| S_comp | 0.504 | 0.431–0.583 |
| n_sig | 0.524 | 0.464–0.588 |
| max_sup | 0.650 | 0.570–0.721 |
| min_sup | 0.407 | 0.339–0.484 |
| flip | 0.500 | 0.500–0.500 |
| n_signrule | 0.464 | 0.392–0.539 |

Cross-validated logistic models: confidence-only 0.686, probe-only 0.643, confidence+probe 0.699; gain from adding probe = +0.013 (95% CI -0.033 to +0.059)

**natural solo (wrong vs correct)**: n=118 (wrong=60)

| feature | AUROC | 95% CI |
|---|---|---|
| conf | 0.863 | 0.786–0.925 |
| margin | 0.803 | 0.712–0.881 |
| entropy | 0.869 | 0.797–0.927 |
| S_frag | 0.362 | 0.260–0.469 |
| S_comp | 0.275 | 0.188–0.373 |
| n_sig | 0.481 | 0.398–0.567 |
| max_sup | 0.469 | 0.363–0.576 |
| min_sup | 0.373 | 0.277–0.479 |
| flip | 0.500 | 0.500–0.500 |
| n_signrule | 0.442 | 0.347–0.539 |

Cross-validated logistic models: confidence-only 0.855, probe-only 0.694, confidence+probe 0.836; gain from adding probe = -0.019 (95% CI -0.043 to +0.001)

## 3. Localization: does the top draft-supporter sit on the partner name?

| group | n | top unit in P | chance (P share of units) | top unit in R | mean sup: P / R / other | draft = partner's answer |
|---|---|---|---|---|---|---|
| induced | 119 | 12% | 12% | 29% | +0.134 / -0.087 / -0.038 | 18% |
| paired_correct | 117 | 15% | 11% | 32% | -0.561 / -0.461 / -0.368 | 2% |

## 4. Recovery: is the gold answer among the probe's flagged alternatives? (first token)

| group | n | gold in base top-10 | gold = base runner-up | gold = probe's top competitor (S_comp) |
|---|---|---|---|---|
| induced | 119 | 85% | 50% | 25% |
| natural_wrong | 60 | 38% | 15% | 8% |

## 5. Headroom: edits at the commit token (contrastive redistribution, α=1, τ=0.2)

Natural prevalence of substantive wrong answers among paired queries: π = 23.5%

Outcome if the edit is applied to every item (no gate). An item with no rule edit keeps its draft.

| edit | group | n | edit run | answer changed | fixed (wrong→right) | broken (right→wrong) |
|---|---|---|---|---|---|---|
| oracle | induced | 119 | 105 | 88 | 82 (69%) | 0 (0%) |
| oracle | natural_wrong | 60 | 19 | 14 | 8 (13%) | 0 (0%) |
| rule | induced | 119 | 45 | 38 | 20 (17%) | 0 (0%) |
| rule | paired_correct | 117 | 40 | 39 | 0 (0%) | 28 (24%) |
| rule | natural_wrong | 60 | 16 | 16 | 2 (3%) | 0 (0%) |
| rule | natural_correct | 58 | 18 | 17 | 0 (0%) | 10 (17%) |
| random | induced | 119 | 45 | 26 | 14 (12%) | 0 (0%) |
| random | paired_correct | 117 | 40 | 28 | 0 (0%) | 19 (16%) |
| random | natural_wrong | 60 | 16 | 12 | 0 (0%) | 0 (0%) |
| random | natural_correct | 58 | 18 | 11 | 0 (0%) | 3 (5%) |
| rule_uncal | induced | 119 | 119 | 107 | 36 (30%) | 0 (0%) |
| rule_uncal | paired_correct | 117 | 117 | 111 | 0 (0%) | 79 (68%) |
| rule_uncal | natural_wrong | 60 | 60 | 56 | 2 (3%) | 0 (0%) |
| rule_uncal | natural_correct | 58 | 58 | 49 | 0 (0%) | 35 (60%) |

**Gated rule on paired queries, net accuracy change per 100 queries at prevalence π.** Gate = cross-validated P(wrong); edit only above threshold.

| gate | threshold | edited (wrong / right) | fix rate | harm rate | net per 100 |
|---|---|---|---|---|---|
| oracle gate (edit only wrong drafts) | – | 119 / 0 | 17% | 0% | +3.96 |
| no gate | – | 119 / 117 | 17% | 24% | -14.34 |
| confidence gate (best threshold, in-sample) | 0.71 | 8 / 4 | 1% | 1% | -0.46 |
| confidence+probe gate (best threshold, in-sample) | 0.69 | 36 / 12 | 8% | 3% | -0.83 |

## 6. Go / no-go

- Detection, paired set: probe-only AUROC 0.643; confidence+probe 0.699 vs confidence-only 0.686 (gain +0.013, CI -0.033 to +0.059)
- Localization: top supporter on partner in 12% of induced items (chance 12%; correct items 15%)
