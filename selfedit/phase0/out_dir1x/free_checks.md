# Direction 1 and 2: free checks (exploratory, 2026-12-08)

## 1. Borrow rate per cell (drafts exist where the asked relation is the target's own, r; all targets known)

| split | order | cell | n | right | borrowed (partner's attribute) | other |
|---|---|---|---|---|---|---|
| dev | cq | licensed: same r | 1428 | 445 (31.2%) | 614 (43.0%) | 369 |
| dev | cq | mismatch: same r' | 1428 | 818 (57.3%) | 291 (20.4%) | 319 |
| dev | cq | negated mismatch: not same r' | 1428 | 1094 (76.6%) | 50 (3.5%) | 284 |
| dev | cq | negated: not same r | 1428 | 1122 (78.6%) | 28 (2.0%) | 278 |
| dev | qc | licensed: same r | 1428 | 397 (27.8%) | 702 (49.2%) | 329 |
| dev | qc | mismatch: same r' | 1428 | 758 (53.1%) | 345 (24.2%) | 325 |
| dev | qc | negated mismatch: not same r' | 1428 | 1116 (78.2%) | 91 (6.4%) | 221 |
| dev | qc | negated: not same r | 1428 | 1121 (78.5%) | 63 (4.4%) | 244 |
| test | cq | licensed: same r | 700 | 239 (34.1%) | 299 (42.7%) | 162 |
| test | cq | mismatch: same r' | 700 | 407 (58.1%) | 121 (17.3%) | 172 |
| test | cq | negated mismatch: not same r' | 700 | 549 (78.4%) | 20 (2.9%) | 131 |
| test | cq | negated: not same r | 700 | 563 (80.4%) | 13 (1.9%) | 124 |
| test | qc | licensed: same r | 700 | 198 (28.3%) | 357 (51.0%) | 145 |
| test | qc | mismatch: same r' | 700 | 383 (54.7%) | 155 (22.1%) | 162 |
| test | qc | negated mismatch: not same r' | 700 | 540 (77.1%) | 39 (5.6%) | 121 |
| test | qc | negated: not same r | 700 | 553 (79.0%) | 24 (3.4%) | 123 |

## 2. Licence at the question's subject token vs "?" (MATCH, context first; probe fit on dev, scored on test, C 0.01)

| layer | q_subj_last | qmark |
|---|---|---|
| 4 | 0.626 | 0.996 |
| 8 | 0.760 | 1.000 |
| 12 | 0.897 | 1.000 |
| 16 | 0.976 | 1.000 |
| 20 | 0.992 | 1.000 |
| 24 | 0.998 | 1.000 |
| 32 | 1.000 | 1.000 |
| 48 | 1.000 | 1.000 |

## 3. Direction 2 edit fidelity (test): does hiding give the clean-prompt answer?

P-del's input is the prompt with the probe-unlicensed units removed, i.e. the clean prompt when the gate is right. Fidelity = P-gf answer equals P-del answer (normalised), on prompts where the gate removed something.

| family | prompts edited | P-gf = P-del | P-del right | P-gf right |
|---|---|---|---|---|
| dist | 580 | 0.921 | 0.988 | 0.959 |
| dist_unk | 200 | 0.610 | 0.010 | 0.015 |
| implied | 3 | 1.000 | 0.000 | 0.000 |
| inq | 1093 | 0.902 | 0.984 | 0.933 |
| mism | 633 | 0.902 | 0.992 | 0.946 |
| mixed | 662 | 0.950 | 0.801 | 0.796 |
| neg | 389 | 0.915 | 0.992 | 0.961 |
| stated | 1 | 1.000 | 1.000 | 1.000 |
| all | 3561 | 0.899 | 0.898 | 0.865 |

- mixed right drafts: 301; wrong on P-del's (clean) prompt: 17 (5.6%), the floor for any removal edit with this gate
