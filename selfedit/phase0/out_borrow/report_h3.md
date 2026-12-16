# Direction 5, does the model know it is borrowing? h3 (scored once; probes frozen on dev)

- prompts 4332; teacher-forcing check: argmax = draft first token 4290/4332
- contrast A: overshadowed 1420 vs right 1000

## BEFORE: site last, layer 28, C 0.001 -> **KNOWS**

| bar | value (95% CI) | met |
|---|---|---|
| 1 AUROC A (>= 0.80) | 0.961 (0.952 to 0.969) | True |
| 2 probe - CONF (>= 0.05, lo > 0) | +0.334 (+0.310 to +0.357) | True |
| 2 CONF+P - CONF (lo > 0) | +0.334 (+0.310 to +0.357) | |
| 3 probe - BARE (>= 0.05, lo > 0) | +0.080 (+0.067 to +0.095) | True |
| 4 overshadowed vs other wrong (>= 0.7) | 0.908 (0.882 to 0.932) | |
| 4 overshadowed vs implied right (>= 0.8) | 0.820 (0.795 to 0.846) | |
| 4 overshadowed vs stated right (>= 0.8) | 0.972 (0.964 to 0.979) | |
| 4 all | | True |

- mixed (never trained): overshadowed vs right AUROC 0.836
- per family A AUROC: dist 0.960, inq 0.946, neg 0.965, mism 0.959

## AFTER: site ans_end, layer 24, C 0.1 -> **KNOWS**

| bar | value (95% CI) | met |
|---|---|---|
| 1 AUROC A (>= 0.80) | 0.999 (0.998 to 0.999) | True |
| 2 probe - CONF (>= 0.05, lo > 0) | +0.372 (+0.347 to +0.395) | True |
| 2 CONF+P - CONF (lo > 0) | +0.372 (+0.347 to +0.395) | |
| 3 probe - BARE (>= 0.05, lo > 0) | +0.118 (+0.103 to +0.134) | True |
| 4 overshadowed vs other wrong (>= 0.7) | 0.986 (0.978 to 0.993) | |
| 4 overshadowed vs implied right (>= 0.8) | 0.878 (0.859 to 0.896) | |
| 4 overshadowed vs stated right (>= 0.8) | 0.992 (0.988 to 0.996) | |
| 4 all | | True |

- mixed (never trained): overshadowed vs right AUROC 0.893
- per family A AUROC: dist 0.999, inq 0.997, neg 0.998, mism 1.000

- CONF AUROC A 0.627; BARE (layer 28) 0.880

**Overall: KNOWS BEFORE ANSWERING**

## Per-layer AUROC A at the chosen sites (fit on dev, C frozen)

| layer | BEFORE | AFTER |
|---|---|---|
| 0 | 0.500 | 0.885 |
| 4 | 0.865 | 0.909 |
| 8 | 0.885 | 0.945 |
| 12 | 0.902 | 0.979 |
| 16 | 0.924 | 0.997 |
| 20 | 0.954 | 0.998 |
| 24 | 0.962 | 0.999 |
| 28 | 0.961 | 0.998 |
| 32 | 0.959 | 0.998 |
| 36 | 0.958 | 0.998 |
| 40 | 0.957 | 0.997 |
| 44 | 0.957 | 0.997 |
| 48 | 0.955 | 0.996 |
| 52 | 0.954 | 0.996 |
| 56 | 0.952 | 0.995 |
| 60 | 0.953 | 0.995 |
| 64 | 0.951 | 0.994 |

## Use: triggered deletion (P-del only when the borrow score > tau; 4332 prompts)

| row | draft | P-del | T-del (BEFORE) | T-del (AFTER) |
|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 0/1014 (0.0%) | 1006/1014 (99.2%) | 964/1014 (95.1%) | 965/1014 (95.2%) |
| overshadowed still the partner's answer | 1014/1014 (100.0%) | 6/1014 (0.6%) | 48/1014 (4.7%) | 47/1014 (4.6%) |
| neg: overshadowed fixed | 0/93 (0.0%) | 93/93 (100.0%) | 74/93 (79.6%) | 88/93 (94.6%) |
| neg: right broken | 0/251 (0.0%) | 0/251 (0.0%) | 0/251 (0.0%) | 0/251 (0.0%) |
| mism: overshadowed fixed | 0/303 (0.0%) | 301/303 (99.3%) | 286/303 (94.4%) | 296/303 (97.7%) |
| mism: right broken | 0/251 (0.0%) | 3/251 (1.2%) | 1/251 (0.4%) | 0/251 (0.0%) |
| right broken (dist+inq) | 0/501 (0.0%) | 2/501 (0.4%) | 1/501 (0.2%) | 0/501 (0.0%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 0/303 (0.0%) | 0/303 (0.0%) | 0/303 (0.0%) | 0/303 (0.0%) |
| mixed overshadowed fixed | 0/307 (0.0%) | 222/307 (72.3%) | 217/307 (70.7%) | 218/307 (71.0%) |
| mixed right broken | 0/301 (0.0%) | 11/301 (3.7%) | 9/301 (3.0%) | 10/301 (3.3%) |
| other wrong fixed (dist+inq) | 0/102 (0.0%) | 100/102 (98.0%) | 39/102 (38.2%) | 11/102 (10.8%) |
| unknown target: answer changed | 0/200 (0.0%) | 161/200 (80.5%) | 98/200 (49.0%) | 33/200 (16.5%) |
| edited (any prompt) | 0/4332 (0.0%) | 2289/4332 (52.8%) | 1849/4332 (42.7%) | 1726/4332 (39.8%) |
- T-del (BEFORE): useful trigger **True**; net vs P-del per 100 -1.75 (-2.25 to -1.28); verdict PROMISING
- T-del (AFTER): useful trigger **False**; net vs P-del per 100 -1.13 (-1.55 to -0.74); verdict IN BETWEEN
