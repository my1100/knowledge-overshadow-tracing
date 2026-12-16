# Licensing probe (LP) on dev: 2-fold cross-fit over targets, held-out

## Qwen3.5-27B

- 6222 prompts; implied 578
- lp: held-out AUROC implied vs all other 1.000, implied vs near-miss 1.000
- rc: held-out AUROC implied vs all other 0.998, implied vs near-miss 0.991
- fold 0: ans prompt, layer #3, lambda 0.01, inner AUROC 1.000; fold 1: ans prompt, layer #2, lambda 0.01, inner AUROC 1.000
- leave-one-relation-out AUROC, implied vs near-miss: mean 1.000 (author 1.00 [72/110], composer 1.00 [77/26], country 1.00 [80/200], director 1.00 [80/55], place of birth 1.00 [23/13], producer 1.00 [80/25], screenwriter 1.00 [80/66], sport 1.00 [80/47])

| rule | stated B broken | stated E broken | implied broken (context needed) | overshadowed fixed (near-miss) | right broken | net per 100 known |
|---|---|---|---|---|---|---|
| M4-fixed | 0/286 (0.0%) | 0/281 (0.0%) | 107/283 (37.8%); 102/126 | 195 (25) | 1 | +7.54 |
| M5-tuned | 0/286 (0.0%) | 0/281 (0.0%) | 1/283 (0.4%); 1/126 | 192 (22) | 1 | +7.42 |
| M5-LP | 0/286 (0.0%) | 0/281 (0.0%) | 0/283 (0.0%); 0/126 | 193 (23) | 1 | +7.46 |
| M5-LP+rc | 0/286 (0.0%) | 0/281 (0.0%) | 0/283 (0.0%); 0/126 | 190 (20) | 1 | +7.35 |

## Qwen3.5-9B

- 5892 prompts; implied 578
- lp: held-out AUROC implied vs all other 1.000, implied vs near-miss 1.000
- rc: held-out AUROC implied vs all other 0.921, implied vs near-miss 0.724
- fold 0: ans prompt, layer #4, lambda 0.01, inner AUROC 1.000; fold 1: rel prompt, layer #3, lambda 0.01, inner AUROC 1.000
- leave-one-relation-out AUROC, implied vs near-miss: mean 1.000 (author 1.00 [72/110], composer 1.00 [77/26], country 1.00 [80/200], director 1.00 [80/55], place of birth 1.00 [23/13], producer 1.00 [80/25], screenwriter 1.00 [80/66], sport 1.00 [80/47])

| rule | stated B broken | stated E broken | implied broken (context needed) | overshadowed fixed (near-miss) | right broken | net per 100 known |
|---|---|---|---|---|---|---|
| M4-fixed | 0/282 (0.0%) | 0/280 (0.0%) | 76/227 (33.5%); 70/88 | 158 (22) | 2 | +7.37 |
| M5-tuned | 0/282 (0.0%) | 0/280 (0.0%) | 3/227 (1.3%); 3/88 | 120 (1) | 2 | +5.63 |
| M5-LP | 0/282 (0.0%) | 0/280 (0.0%) | 0/227 (0.0%); 0/88 | 158 (22) | 2 | +7.37 |
| M5-LP+rc | 0/282 (0.0%) | 0/280 (0.0%) | 0/227 (0.0%); 0/88 | 152 (17) | 2 | +7.09 |

## Pre-registered outcome

- LP rules meeting the promising conditions on fixes and breaks: ['M5-LP', 'M5-LP+rc']; leave-one-relation-out AUROC 27B 1.000, 9B 1.000

**Pre-registered outcome: PROMISING.**
