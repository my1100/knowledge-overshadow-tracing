# Phase 0 report: label-free attention-scaling probe (PopQA), kappa pair mild = (0.7, 1.43)

## 1. Noise floor and calibration

- tracer sign rule (classify_token, w.r.t. the draft) labels as overshadower/overshadowee: 59% of units in garbage prompts, 52% of irrelevant filler words, 54% of units in real prompts
- filler null: 150 prompts, 1565 filler units; |sup| 95th pct by confidence tertile (edges 0.37, 0.84): 0.844, 0.802, 0.687 nats
- calibrated rule (empirical filler null + BH q=0.1), split-half check: 0.01 significant filler units per held-out null prompt (1% of null prompts with any)
- real prompts: 2.50 significant units per prompt on average (of 13.3 units)

Valid items: Counter({'induced': 119, 'paired_correct': 117, 'natural_wrong': 60, 'natural_correct': 58}); dropped: {'induced:label_flip': 1, 'paired_correct:label_flip': 3, 'natural_correct:label_flip': 2}

## 2. Detection: does the probe separate wrong from right drafts?

AUROC (higher score = predicted wrong; direction fixed in advance), 95% bootstrap CI.

**paired (induced vs paired_correct)**: n=236 (wrong=119)

| feature | AUROC | 95% CI |
|---|---|---|
| conf | 0.685 | 0.614–0.751 |
| margin | 0.710 | 0.641–0.773 |
| entropy | 0.662 | 0.592–0.729 |
| S_frag | 0.558 | 0.485–0.631 |
| S_comp | 0.567 | 0.496–0.642 |
| n_sig | 0.554 | 0.478–0.623 |
| max_sup | 0.536 | 0.460–0.607 |
| min_sup | 0.566 | 0.492–0.642 |
| flip | 0.569 | 0.533–0.606 |
| n_signrule | 0.459 | 0.387–0.533 |

Cross-validated logistic models: confidence-only 0.686, probe-only 0.510, confidence+probe 0.702; gain from adding probe = +0.016 (95% CI -0.027 to +0.055)

**natural solo (wrong vs correct)**: n=118 (wrong=60)

| feature | AUROC | 95% CI |
|---|---|---|
| conf | 0.863 | 0.786–0.925 |
| margin | 0.803 | 0.712–0.881 |
| entropy | 0.869 | 0.797–0.927 |
| S_frag | 0.459 | 0.353–0.566 |
| S_comp | 0.370 | 0.272–0.475 |
| n_sig | 0.378 | 0.274–0.475 |
| max_sup | 0.397 | 0.286–0.501 |
| min_sup | 0.369 | 0.264–0.472 |
| flip | 0.647 | 0.582–0.718 |
| n_signrule | 0.475 | 0.371–0.574 |

Cross-validated logistic models: confidence-only 0.855, probe-only 0.602, confidence+probe 0.840; gain from adding probe = -0.015 (95% CI -0.035 to +0.005)

## 3. Localization: does the top draft-supporter sit on the partner name?

| group | n | top unit in P | chance (P share of units) | top unit in R | mean sup: P / R / other | draft = partner's answer |
|---|---|---|---|---|---|---|
| induced | 119 | 22% | 12% | 36% | +0.150 / -0.112 / -0.006 | 18% |
| paired_correct | 117 | 15% | 11% | 50% | -0.145 / +0.132 / -0.017 | 2% |

## 4. Recovery: is the gold answer among the probe's flagged alternatives? (first token)

| group | n | gold in base top-10 | gold = base runner-up | gold = probe's top competitor (S_comp) |
|---|---|---|---|---|
| induced | 119 | 85% | 50% | 27% |
| natural_wrong | 60 | 38% | 15% | 5% |

## 5. Headroom: edits at the commit token (contrastive redistribution, α=1, τ=0.2)

Natural prevalence of substantive wrong answers among paired queries: π = 23.5%

Outcome if the edit is applied to every item (no gate). An item with no rule edit keeps its draft.

| edit | group | n | edit run | answer changed | fixed (wrong→right) | broken (right→wrong) |
|---|---|---|---|---|---|---|
| oracle | induced | 119 | 99 | 78 | 74 (62%) | 0 (0%) |
| oracle | natural_wrong | 60 | 14 | 9 | 7 (12%) | 0 (0%) |
| rule | induced | 119 | 82 | 70 | 35 (29%) | 0 (0%) |
| rule | paired_correct | 117 | 72 | 53 | 0 (0%) | 41 (35%) |
| rule | natural_wrong | 60 | 31 | 29 | 3 (5%) | 0 (0%) |
| rule | natural_correct | 58 | 42 | 28 | 0 (0%) | 20 (34%) |
| random | induced | 119 | 82 | 25 | 13 (11%) | 0 (0%) |
| random | paired_correct | 117 | 72 | 11 | 0 (0%) | 8 (7%) |
| random | natural_wrong | 60 | 31 | 15 | 1 (2%) | 0 (0%) |
| random | natural_correct | 58 | 42 | 5 | 0 (0%) | 4 (7%) |
| rule_uncal | induced | 119 | 119 | 102 | 44 (37%) | 0 (0%) |
| rule_uncal | paired_correct | 117 | 117 | 87 | 0 (0%) | 70 (60%) |
| rule_uncal | natural_wrong | 60 | 60 | 51 | 5 (8%) | 0 (0%) |
| rule_uncal | natural_correct | 58 | 58 | 35 | 0 (0%) | 26 (45%) |

**Gated rule on paired queries, net accuracy change per 100 queries at prevalence π.** Gate = cross-validated P(wrong); edit only above threshold.

| gate | threshold | edited (wrong / right) | fix rate | harm rate | net per 100 |
|---|---|---|---|---|---|
| oracle gate (edit only wrong drafts) | – | 119 / 0 | 29% | 0% | +6.93 |
| no gate | – | 119 / 117 | 29% | 35% | -19.87 |
| confidence gate (best threshold, in-sample) | 0.68 | 18 / 6 | 3% | 1% | -0.06 |
| confidence+probe gate (best threshold, in-sample) | 0.71 | 29 / 7 | 8% | 5% | -1.94 |

## 6. Go / no-go

- Detection, paired set: probe-only AUROC 0.510; confidence+probe 0.702 vs confidence-only 0.686 (gain +0.016, CI -0.027 to +0.055)
- Localization: top supporter on partner in 22% of induced items (chance 12%; correct items 15%)
