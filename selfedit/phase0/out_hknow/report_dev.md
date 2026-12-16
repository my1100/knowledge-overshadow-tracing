# Direction 7, does OLMo know it is being distracted? dev (HELMET pilot questions, parts 0-1)

- prompts 1090; teacher-forcing check: HF argmax = vLLM draft first token 1090/1090
- contrast A (gold-only right): distracted 243 vs right 497; 370 questions; grouped 5-fold CV by question
- distracted answers that look like refusals (contain 'not'/'unknown', rough count): 16 of 243

## CV AUROC by site and layer (C = 0.01)

| layer | qend | last | ans_first | ans_end |
|---|---|---|---|---|
| 0 | 0.430 | 0.439 | 0.439 | 0.593 |
| 4 | 0.541 | 0.652 | 0.669 | 0.643 |
| 8 | 0.577 | 0.657 | 0.641 | 0.712 |
| 12 | 0.636 | 0.679 | 0.675 | 0.733 |
| 16 | 0.662 | 0.689 | 0.676 | 0.757 |
| 20 | 0.713 | 0.712 | 0.739 | 0.769 |
| 24 | 0.737 | 0.747 | 0.741 | 0.785 |
| 28 | 0.716 | 0.756 | 0.752 | 0.771 |
| 32 | 0.698 | 0.759 | 0.748 | 0.754 |
| 36 | 0.707 | 0.778 | 0.756 | 0.741 |
| 40 | 0.691 | 0.780 | 0.765 | 0.750 |
| 44 | 0.685 | 0.782 | 0.761 | 0.743 |
| 48 | 0.695 | 0.776 | 0.769 | 0.741 |
| 52 | 0.696 | 0.777 | 0.768 | 0.732 |
| 56 | 0.695 | 0.773 | 0.771 | 0.735 |
| 60 | 0.702 | 0.782 | 0.776 | 0.750 |
| 64 | 0.686 | 0.767 | 0.789 | 0.736 |

- CONF (4 scalars) CV AUROC 0.751; lp_first 0.653, lp_mean 0.753, ent_first 0.655, margin_first 0.638
- META (length, dataset, log tokens, licensed units, popularity, depth slot) CV AUROC 0.558
- BARE probe CV AUROC by layer: 0: 0.439, 4: 0.622, 8: 0.681, 12: 0.688, 16: 0.685, 20: 0.691, 24: 0.723, 28: 0.718, 32: 0.725, 36: 0.708, 40: 0.722, 44: 0.725, 48: 0.721, 52: 0.734, 56: 0.730, 60: 0.739, 64: 0.710

## BEFORE: site last, layer 44, C 0.001 (C grid {0.001: 0.803338549817423, 0.01: 0.7818681637147991, 0.1: 0.7707065437894859, 1.0: 0.7661441902443467})

- CV AUROC 0.803; CONF 0.751; CONF+P 0.815; META 0.558; BARE 0.739
- nq: AUROC 0.758 (n 560)
- popqa: AUROC 0.911 (n 180)
- 8k: AUROC 0.815 (n 370)
- 32k: AUROC 0.785 (n 370)
- trigger tau (max dev accuracy of oracle deletion when triggered) -2.015: dev accuracy 0.685; full context 0.526; always delete 0.679; edits 0.735

## AFTER: site ans_first, layer 64, C 0.001 (C grid {0.001: 0.7896928898493843, 0.01: 0.7894941666459664, 0.1: 0.7855279827110813, 1.0: 0.7807751860959998})

- CV AUROC 0.790; CONF 0.751; CONF+P 0.801; META 0.558; BARE 0.739
- nq: AUROC 0.736 (n 560)
- popqa: AUROC 0.921 (n 180)
- 8k: AUROC 0.800 (n 370)
- 32k: AUROC 0.774 (n 370)
- trigger tau (max dev accuracy of oracle deletion when triggered) -2.790: dev accuracy 0.686; full context 0.526; always delete 0.679; edits 0.874

- BARE frozen: layer 60 (CV 0.739)

frozen -> out_hknow/frozen.json: {"BARE": {"li": 15, "layer": 60, "C": 0.01}, "BEFORE": {"site": "last", "layer": 44, "li": 11, "C": 0.001, "tau": -2.0154620206356046}, "AFTER": {"site": "ans_first", "layer": 64, "li": 16, "C": 0.001, "tau": -2.7898318767547607}}
