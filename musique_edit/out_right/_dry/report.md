# Clause outlier rule on the right items (OLMo-3.1-32B-Instruct, MuSiQue dev)

Pre-registration: PREREG_MUSIQUE.md, "Clause outlier rule on the right items". Right items run 1 of 126 (no clause units: 2hop__734057_88628, 4hop3__387712_132409_223216_35031). Plain = baseline on 0. All arms at 64 heads. Numbers only.

Selection on right items: prompts with an O clause 0, with an E clause 0; O clauses 0 (in a supporting paragraph 0%), E clauses 0 (supporting 0%).

## Right items

| arm | prompts edited | broken | changed, still right | unchanged | margin change (95% CI) |
|---|---|---|---|---|---|
| power | 0 / 1 | 1 | 0 | 0 | +0.00 (+0.00 to +0.00) |
| additive | 0 / 1 | 1 | 0 | 0 | +0.00 (+0.00 to +0.00) |
| suppress only | 0 / 1 | 1 | 0 | 0 | +0.00 (+0.00 to +0.00) |

## With the stored wrong-item results

| arm | wrong: fixed (of 128) | right: broken (of 1) | net | mean per-item net (95% CI) |
|---|---|---|---|---|
| power | 23 | 1 | +22 | +0.171 (+0.106 to +0.240) |
| additive | 22 | 1 | +21 | +0.163 (+0.101 to +0.228) |
| suppress only | 14 | 1 | +13 | +0.101 (+0.048 to +0.162) |

## Breaks under power: what was edited

Broken prompts 1: with O only 0, E only 0, both 0. Broken by suppress only (O part alone): 1.

- "What company is Zena Tsarfin's school a part of?": 'City University of New York' -> 'trag trag(pg Kg Kg fortified fortified f' (O 0, E 0)
