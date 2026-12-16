# Direction 5, does the model know it is borrowing? dev (EQ dev split; OLMo-3.1-32B-Instruct)

- contrast A: overshadowed 1595 vs right 1000 (dist, inq, neg, mism); 1683 targets; grouped 5-fold CV by target
- teacher-forcing check: HF argmax = vLLM draft's first token on 4444/4492 prompts; empty drafts 0

## CV AUROC by site and layer (C = 0.01)

| layer | qmark | last | ans_first | ans_end |
|---|---|---|---|---|
| 0 | 0.489 | 0.453 | 0.900 | 0.899 |
| 4 | 0.861 | 0.856 | 0.944 | 0.936 |
| 8 | 0.887 | 0.872 | 0.962 | 0.963 |
| 12 | 0.901 | 0.896 | 0.974 | 0.976 |
| 16 | 0.919 | 0.920 | 0.988 | 0.995 |
| 20 | 0.935 | 0.943 | 0.990 | 0.997 |
| 24 | 0.939 | 0.959 | 0.992 | 0.998 |
| 28 | 0.939 | 0.960 | 0.988 | 0.997 |
| 32 | 0.938 | 0.957 | 0.987 | 0.996 |
| 36 | 0.937 | 0.953 | 0.983 | 0.996 |
| 40 | 0.937 | 0.952 | 0.981 | 0.995 |
| 44 | 0.933 | 0.955 | 0.981 | 0.995 |
| 48 | 0.933 | 0.954 | 0.980 | 0.994 |
| 52 | 0.931 | 0.954 | 0.979 | 0.994 |
| 56 | 0.931 | 0.953 | 0.979 | 0.993 |
| 60 | 0.929 | 0.955 | 0.977 | 0.993 |
| 64 | 0.926 | 0.952 | 0.973 | 0.991 |

- CONF (4 scalars) CV AUROC 0.637; single scalars: lp_first 0.576, lp_mean 0.612, ent_first 0.569, margin_first 0.580
- bare_conf (screen) AUROC 0.682
- BARE probe CV AUROC by layer: 0: 0.453, 4: 0.791, 8: 0.846, 12: 0.866, 16: 0.873, 20: 0.879, 24: 0.882, 28: 0.883, 32: 0.880, 36: 0.879, 40: 0.874, 44: 0.872, 48: 0.869, 52: 0.875, 56: 0.875, 60: 0.876, 64: 0.878

## BEFORE: site last, layer 28, C 0.001 (C grid {0.001: 0.9604244514106584, 0.01: 0.9595849529780565, 0.1: 0.9564485893416929, 1.0: 0.954692789968652})

- CV AUROC 0.960; CONF 0.637; CONF+P 0.960
- leave one family out: dist 0.963, inq 0.908, neg 0.962, mism 0.968
- leave one relation out (14 relations): mean 0.928, min 0.839
- tau (5th percentile of OOF scores on dev overshadowed): -0.021

## AFTER: site ans_end, layer 24, C 0.1 (C grid {0.001: 0.9974238244514106, 0.01: 0.9979780564263323, 0.1: 0.9980789968652037, 1.0: 0.9973686520376175})

- CV AUROC 0.998; CONF 0.637; CONF+P 0.998
- leave one family out: dist 0.996, inq 0.988, neg 0.997, mism 1.000
- leave one relation out (14 relations): mean 0.972, min 0.832
- tau (5th percentile of OOF scores on dev overshadowed): 2.383

- BARE frozen: layer 28 (CV 0.883), C 0.01
- exploratory: sample agreement with the draft (8 samples) AUROC 0.541 on 2595 prompts

frozen -> out_borrow/frozen.json: {"BEFORE": {"site": "last", "layer": 28, "li": 7, "C": 0.001, "tau": -0.020820486545562737}, "AFTER": {"site": "ans_end", "layer": 24, "li": 6, "C": 0.1, "tau": 2.3826101303100584}, "BARE": {"li": 7, "layer": 28, "C": 0.01}}
