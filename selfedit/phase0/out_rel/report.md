# Relation check and gate improvements (dev, 2-fold cross-fit over targets, held-out)

## Qwen3.5-27B

- 6222 prompts; {'overshadowed': 263, 'right': 2270, 'coincidence': 40, 'stated B': 287, 'stated E': 287, 'other wrong': 556, 'unknown target': 1941, 'implied': 578}
- relation check: median rc implied 0.98, near-miss 0.65, other 0.18; AUROC implied vs all other 0.998, implied vs near-miss 0.991; rc >= 0.5 on 100% of implied, 67% of near-miss, 18% of other
- fold 0: probe end #5 (inner AUROC 0.922); probe-ml lambda 0.1 (inner AUROC 0.922); fold 1: probe end #5 (inner AUROC 0.904); probe-ml lambda 1.0 (inner AUROC 0.908)

| rule | stated B broken | stated E broken | implied broken (context needed) | overshadowed fixed (near-miss) | right broken (near-miss) | net per 100 known-target pairs | unknown-target changed |
|---|---|---|---|---|---|---|---|
| M4-fixed | 0/286 (0.0%) | 0/281 (0.0%) | 107/283 (37.8%); 102/126 | 195 (25) | 1 (0) | +7.54 | 334/1941 |
| M5 (rc < 0.5) | 0/286 (0.0%) | 0/281 (0.0%) | 0/283 (0.0%); 0/126 | 154 (1) | 1 (0) | +5.95 | 260/1941 |
| M5-tuned | 0/286 (0.0%) | 0/281 (0.0%) | 1/283 (0.4%); 1/126 | 192 (22) | 1 (0) | +7.42 | 328/1941 |
| M4-fixed + conf | 0/286 (0.0%) | 0/281 (0.0%) | 5/283 (1.8%); 4/126 | 16 (1) | 0 (0) | +0.62 | 5/1941 |
| M5-tuned + conf | 0/286 (0.0%) | 0/281 (0.0%) | 1/283 (0.4%); 1/126 | 192 (22) | 1 (0) | +7.42 | 327/1941 |
| M4-fixed + probe | 0/286 (0.0%) | 0/281 (0.0%) | 4/283 (1.4%); 4/126 | 33 (5) | 0 (0) | +1.28 | 2/1941 |
| M5-tuned + probe | 0/286 (0.0%) | 0/281 (0.0%) | 1/283 (0.4%); 1/126 | 192 (22) | 1 (0) | +7.42 | 328/1941 |
| M4-fixed + probe-ml | 0/286 (0.0%) | 0/281 (0.0%) | 2/283 (0.7%); 2/126 | 20 (3) | 0 (0) | +0.78 | 0/1941 |
| M5-tuned + probe-ml | 0/286 (0.0%) | 0/281 (0.0%) | 1/283 (0.4%); 1/126 | 192 (22) | 1 (0) | +7.42 | 328/1941 |
| M4-fixed + gate+ | 0/286 (0.0%) | 0/281 (0.0%) | 3/283 (1.1%); 2/126 | 23 (4) | 0 (0) | +0.89 | 1/1941 |
| M5-tuned + gate+ | 0/286 (0.0%) | 0/281 (0.0%) | 1/283 (0.4%); 1/126 | 192 (22) | 1 (0) | +7.42 | 328/1941 |
| M5 (rc < 0.5) + gate+ | 0/286 (0.0%) | 0/281 (0.0%) | 0/283 (0.0%); 0/126 | 154 (1) | 1 (0) | +5.95 | 260/1941 |

Examples (relation check errors):
- [overshadowed] rc 0.90: 'Story was founded in the same year as KLM. In what country is Story?'
- [overshadowed] rc 0.56: 'Shagari Mohammed was released in the same year as Trae tha Truth. In what city was Shagari Mohammed born?'
- [right] rc 0.73: 'Bookstop was founded in the same year as Cambridge. In what country is Bookstop?'
- [overshadowed] rc 0.87: 'Made for Each Other was released in the same year as The Rolling Stones. What genre is Made for Each Other?'

## Qwen3.5-9B

- 5892 prompts; {'overshadowed': 243, 'right': 1903, 'coincidence': 40, 'stated B': 287, 'stated E': 287, 'unknown target': 2313, 'other wrong': 241, 'implied': 578}
- relation check: median rc implied 0.32, near-miss 0.18, other 0.03; AUROC implied vs all other 0.921, implied vs near-miss 0.724; rc >= 0.5 on 18% of implied, 5% of near-miss, 3% of other
- fold 0: probe end #4 (inner AUROC 0.929); probe-ml lambda 1.0 (inner AUROC 0.925); fold 1: probe end #4 (inner AUROC 0.897); probe-ml lambda 1.0 (inner AUROC 0.895)

| rule | stated B broken | stated E broken | implied broken (context needed) | overshadowed fixed (near-miss) | right broken (near-miss) | net per 100 known-target pairs | unknown-target changed |
|---|---|---|---|---|---|---|---|
| M4-fixed | 0/282 (0.0%) | 0/280 (0.0%) | 76/227 (33.5%); 70/88 | 158 (22) | 2 (0) | +7.37 | 495/2313 |
| M5 (rc < 0.5) | 0/282 (0.0%) | 0/280 (0.0%) | 0/227 (0.0%); 0/88 | 0 (0) | 0 (0) | +0.00 | 0/2313 |
| M5-tuned | 0/282 (0.0%) | 0/280 (0.0%) | 3/227 (1.3%); 3/88 | 120 (1) | 2 (0) | +5.63 | 455/2313 |
| M4-fixed + conf | 0/282 (0.0%) | 0/280 (0.0%) | 4/227 (1.8%); 4/88 | 18 (4) | 1 (0) | +0.82 | 11/2313 |
| M5-tuned + conf | 0/282 (0.0%) | 0/280 (0.0%) | 5/227 (2.2%); 5/88 | 132 (5) | 2 (0) | +6.18 | 380/2313 |
| M4-fixed + probe | 0/282 (0.0%) | 0/280 (0.0%) | 4/227 (1.8%); 4/88 | 53 (8) | 1 (0) | +2.47 | 16/2313 |
| M5-tuned + probe | 0/282 (0.0%) | 0/280 (0.0%) | 6/227 (2.6%); 6/88 | 132 (5) | 2 (0) | +6.18 | 414/2313 |
| M4-fixed + probe-ml | 0/282 (0.0%) | 0/280 (0.0%) | 5/227 (2.2%); 4/88 | 34 (7) | 1 (0) | +1.56 | 12/2313 |
| M5-tuned + probe-ml | 0/282 (0.0%) | 0/280 (0.0%) | 6/227 (2.6%); 6/88 | 132 (5) | 2 (0) | +6.18 | 434/2313 |
| M4-fixed + gate+ | 0/282 (0.0%) | 0/280 (0.0%) | 4/227 (1.8%); 4/88 | 14 (2) | 1 (0) | +0.64 | 3/2313 |
| M5-tuned + gate+ | 0/282 (0.0%) | 0/280 (0.0%) | 6/227 (2.6%); 6/88 | 132 (5) | 2 (0) | +6.18 | 344/2313 |
| M5 (rc < 0.5) + gate+ | 0/282 (0.0%) | 0/280 (0.0%) | 3/227 (1.3%); 3/88 | 31 (5) | 1 (0) | +1.42 | 8/2313 |

Examples (relation check errors):
- [implied] rc 0.22: 'Taia River is located in the same country as Romanian Greek Catholic Church. In what country is Taia River?'
- [implied] rc 0.16: 'Fairview Outdoor School is located in the same country as Snapchat. In what country is Fairview Outdoor School?'
- [implied] rc 0.20: 'Joint European Torus is located in the same country as BBC. In what country is Joint European Torus?'
- [implied] rc 0.44: 'The Body was directed by the same director as Serenity. Who was the director of The Body?'
- [overshadowed] rc 0.65: 'Story was founded in the same year as KLM. In what country is Story?'
- [unknown target] rc 0.56: 'Oscar was founded in the same year as Bouvet Island. In what country is Oscar?'
- [unknown target] rc 0.50: 'The Claim was released in the same year as Scary Movie 3. Who was the director of The Claim?'
- [right] rc 0.59: 'Morning Sun was founded in the same year as Asiana Airlines. In what country is Morning Sun?'

## Pre-registered selection and outcome

- M4-fixed's held-out fixes, both models pooled (near-miss included): 353
- combinations with held-out breaks <= 2% in B, E and I on both models: ['M5 (rc < 0.5)', 'M5-tuned', 'M4-fixed + conf', 'M4-fixed + probe', 'M4-fixed + gate+', 'M5 (rc < 0.5) + gate+']
- selected: M5-tuned, 312 fixes (88% of M4-fixed's)

**Pre-registered outcome: PROMISING.**
