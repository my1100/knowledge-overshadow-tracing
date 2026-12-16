# Direction 5, does the model know it is borrowing? test (scored once; probes frozen on dev)

- prompts 4421; teacher-forcing check: argmax = draft first token 4382/4421
- contrast A: overshadowed 1504 vs right 1000

## BEFORE: site last, layer 28, C 0.001 -> **KNOWS**

| bar | value (95% CI) | met |
|---|---|---|
| 1 AUROC A (>= 0.80) | 0.968 (0.960 to 0.975) | True |
| 2 probe - CONF (>= 0.05, lo > 0) | +0.318 (+0.296 to +0.341) | True |
| 2 CONF+P - CONF (lo > 0) | +0.318 (+0.296 to +0.341) | |
| 3 probe - BARE (>= 0.05, lo > 0) | +0.064 (+0.053 to +0.076) | True |
| 4 overshadowed vs other wrong (>= 0.7) | 0.898 (0.869 to 0.924) | |
| 4 overshadowed vs implied right (>= 0.8) | 0.850 (0.827 to 0.872) | |
| 4 overshadowed vs stated right (>= 0.8) | 0.969 (0.959 to 0.979) | |
| 4 all | | True |

- mixed (never trained): overshadowed vs right AUROC 0.819
- per family A AUROC: dist 0.972, inq 0.947, neg 0.956, mism 0.977

## AFTER: site ans_end, layer 24, C 0.1 -> **KNOWS**

| bar | value (95% CI) | met |
|---|---|---|
| 1 AUROC A (>= 0.80) | 0.997 (0.994 to 0.999) | True |
| 2 probe - CONF (>= 0.05, lo > 0) | +0.347 (+0.326 to +0.369) | True |
| 2 CONF+P - CONF (lo > 0) | +0.347 (+0.326 to +0.369) | |
| 3 probe - BARE (>= 0.05, lo > 0) | +0.093 (+0.080 to +0.107) | True |
| 4 overshadowed vs other wrong (>= 0.7) | 0.983 (0.973 to 0.991) | |
| 4 overshadowed vs implied right (>= 0.8) | 0.877 (0.856 to 0.900) | |
| 4 overshadowed vs stated right (>= 0.8) | 0.989 (0.982 to 0.994) | |
| 4 all | | True |

- mixed (never trained): overshadowed vs right AUROC 0.857
- per family A AUROC: dist 0.997, inq 0.995, neg 0.992, mism 0.998

- CONF AUROC A 0.650; BARE (layer 28) 0.904

**Overall: KNOWS BEFORE ANSWERING**

## Per-layer AUROC A at the chosen sites (fit on dev, C frozen)

| layer | BEFORE | AFTER |
|---|---|---|
| 0 | 0.500 | 0.896 |
| 4 | 0.885 | 0.924 |
| 8 | 0.909 | 0.955 |
| 12 | 0.923 | 0.977 |
| 16 | 0.939 | 0.995 |
| 20 | 0.965 | 0.996 |
| 24 | 0.971 | 0.997 |
| 28 | 0.968 | 0.997 |
| 32 | 0.964 | 0.997 |
| 36 | 0.962 | 0.997 |
| 40 | 0.960 | 0.996 |
| 44 | 0.959 | 0.996 |
| 48 | 0.956 | 0.996 |
| 52 | 0.957 | 0.995 |
| 56 | 0.955 | 0.995 |
| 60 | 0.957 | 0.995 |
| 64 | 0.956 | 0.995 |

## Use: triggered deletion (P-del only when the borrow score > tau; 4421 prompts)

| row | draft | P-del | T-del (BEFORE) | T-del (AFTER) |
|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 0/1069 (0.0%) | 1050/1069 (98.2%) | 1003/1069 (93.8%) | 998/1069 (93.4%) |
| overshadowed still the partner's answer | 1069/1069 (100.0%) | 2/1069 (0.2%) | 49/1069 (4.6%) | 54/1069 (5.1%) |
| neg: overshadowed fixed | 0/91 (0.0%) | 90/91 (98.9%) | 71/91 (78.0%) | 84/91 (92.3%) |
| neg: right broken | 0/250 (0.0%) | 2/250 (0.8%) | 0/250 (0.0%) | 0/250 (0.0%) |
| mism: overshadowed fixed | 0/332 (0.0%) | 328/332 (98.8%) | 309/332 (93.1%) | 322/332 (97.0%) |
| mism: right broken | 0/252 (0.0%) | 0/252 (0.0%) | 0/252 (0.0%) | 0/252 (0.0%) |
| right broken (dist+inq) | 0/504 (0.0%) | 5/504 (1.0%) | 2/504 (0.4%) | 0/504 (0.0%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 0/303 (0.0%) | 2/303 (0.7%) | 1/303 (0.3%) | 2/303 (0.7%) |
| mixed overshadowed fixed | 0/310 (0.0%) | 225/310 (72.6%) | 219/310 (70.6%) | 208/310 (67.1%) |
| mixed right broken | 0/301 (0.0%) | 17/301 (5.6%) | 12/301 (4.0%) | 6/301 (2.0%) |
| other wrong fixed (dist+inq) | 0/105 (0.0%) | 102/105 (97.1%) | 42/105 (40.0%) | 12/105 (11.4%) |
| unknown target: answer changed | 0/200 (0.0%) | 161/200 (80.5%) | 74/200 (37.0%) | 42/200 (21.0%) |
| edited (any prompt) | 0/4421 (0.0%) | 2421/4421 (54.8%) | 1910/4421 (43.2%) | 1802/4421 (40.8%) |
- T-del (BEFORE): useful trigger **False**; net vs P-del per 100 -1.81 (-2.40 to -1.31); verdict IN BETWEEN
- T-del (AFTER): useful trigger **False**; net vs P-del per 100 -1.43 (-1.99 to -0.92); verdict PROMISING
