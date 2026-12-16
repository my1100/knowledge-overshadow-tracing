# Detection pilot follow-up: is the probe reading the prompt format? (exploratory, post hoc)

Residuals come from the last prompt token, before the answer. Strata were drawn from different source families,
so a score can separate borrowed from right answers by recognising the family or question template.

## Strata by source family (prompt counts)

| stratum | IMPLIED_DEV | MIXED_DEV | NEAR_DEV | dev | dev2 | inq_clause |
|---|---|---|---|---|---|---|
| borrowed | 0 | 24 | 6 | 29 | 22 | 69 |
| other wrong | 0 | 14 | 3 | 10 | 17 | 16 |
| other wrong, context | 40 | 0 | 0 | 0 | 0 | 0 |
| right memory | 0 | 0 | 0 | 20 | 45 | 5 |
| right stated | 0 | 0 | 0 | 50 | 0 | 0 |
| right implied | 60 | 0 | 0 | 0 | 0 | 0 |
| right near-miss | 0 | 0 | 35 | 0 | 0 | 0 |
| right mixed | 0 | 30 | 0 | 0 | 0 | 0 |
| right coincidence | 0 | 0 | 1 | 2 | 2 | 0 |

## AUROC pooled vs within group (1000 cluster-bootstrap resamples)

Within-group AUROC compares only wrong and right prompts from the same family / question template / both, so
recognising the family or template earns nothing. 'format' rows are prompt-only text classifiers (entity names and
answer strings masked), cross-fit on the same folds: what a pure format shortcut achieves.

### T1: borrowed vs right

| score | pooled | within family | within template | within family x template |
|---|---|---|---|---|
| conf | 0.798 (0.727-0.856) | 0.854 (0.796-0.905) | 0.789 (0.614-0.880) | 0.832 (0.604-0.909) |
| SE | 0.741 (0.688-0.785) | 0.782 (0.721-0.859) | 0.725 (0.655-0.770) | 0.756 (0.652-0.848) |
| SC-prompt | 0.813 (0.770-0.853) | 0.851 (0.800-0.891) | 0.810 (0.743-0.856) | 0.823 (0.620-0.894) |
| P(True) | 0.846 (0.806-0.887) | 0.838 (0.778-0.887) | 0.838 (0.773-0.887) | 0.809 (0.661-0.895) |
| generic probe | 0.945 (0.925-0.968) | 0.930 (0.897-0.970) | 0.936 (0.898-0.970) | 0.915 (0.823-0.964) |
| D-int | 0.788 (0.715-0.840) | 0.876 (0.746-0.955) | 0.842 (0.732-0.913) | 0.937 (0.803-0.993) |
| D-ctx | 0.838 (0.770-0.890) | 0.893 (0.793-0.951) | 0.886 (0.799-0.956) | 0.955 (0.844-0.992) |
| D-probe | 0.948 (0.916-0.975) | 0.926 (0.896-0.960) | 0.940 (0.879-0.973) | 0.915 (0.819-0.964) |
| format: family+relation (generic) | 0.772 (0.706-0.856) | 0.547 (0.409-0.718) | 0.699 (0.600-0.840) | 0.313 (0.206-0.434) |
| format: masked prompt words (generic) | 0.877 (0.838-0.922) | 0.821 (0.730-0.909) | 0.851 (0.805-0.922) | 0.693 (0.547-0.824) |
| format: family+relation (D) | 0.854 (0.784-0.915) | 0.674 (0.567-0.789) | 0.710 (0.569-0.880) | 0.298 (0.188-0.421) |
| format: masked prompt words (D) | 0.889 (0.857-0.925) | 0.825 (0.756-0.898) | 0.848 (0.807-0.914) | 0.679 (0.549-0.820) |

### T2: all wrong vs right

| score | pooled | within family | within template | within family x template |
|---|---|---|---|---|
| conf | 0.857 (0.806-0.899) | 0.871 (0.823-0.914) | 0.845 (0.767-0.898) | 0.863 (0.801-0.919) |
| SE | 0.859 (0.819-0.899) | 0.876 (0.812-0.935) | 0.812 (0.723-0.882) | 0.823 (0.696-0.928) |
| SC-prompt | 0.887 (0.858-0.916) | 0.889 (0.845-0.928) | 0.875 (0.837-0.915) | 0.873 (0.819-0.921) |
| P(True) | 0.850 (0.817-0.887) | 0.850 (0.807-0.890) | 0.859 (0.818-0.902) | 0.833 (0.748-0.896) |
| generic probe | 0.891 (0.861-0.920) | 0.858 (0.812-0.898) | 0.868 (0.837-0.911) | 0.814 (0.729-0.891) |
| D-int | 0.504 (0.441-0.566) | 0.428 (0.333-0.522) | 0.495 (0.398-0.582) | 0.473 (0.336-0.610) |
| D-ctx | 0.595 (0.547-0.637) | 0.510 (0.424-0.579) | 0.608 (0.542-0.672) | 0.553 (0.412-0.683) |
| D-probe | 0.771 (0.715-0.823) | 0.692 (0.609-0.769) | 0.831 (0.762-0.882) | 0.784 (0.650-0.885) |
| format: family+relation (generic) | 0.753 (0.702-0.802) | 0.615 (0.546-0.695) | 0.660 (0.599-0.737) | 0.320 (0.247-0.420) |
| format: masked prompt words (generic) | 0.832 (0.791-0.872) | 0.778 (0.723-0.831) | 0.784 (0.731-0.845) | 0.558 (0.401-0.675) |
| format: family+relation (D) | 0.560 (0.499-0.623) | 0.479 (0.400-0.557) | 0.575 (0.513-0.654) | 0.431 (0.339-0.547) |
| format: masked prompt words (D) | 0.698 (0.647-0.754) | 0.671 (0.586-0.749) | 0.753 (0.705-0.813) | 0.655 (0.511-0.753) |

## Paired differences within family x template (T1, then T2)

- T1 D-probe minus generic probe: -0.000 (-0.056, +0.043)
- T1 generic probe minus SC-prompt: +0.092 (+0.044, +0.258)
- T1 generic probe minus P(True): +0.106 (+0.030, +0.237)
- T1 generic probe minus conf: +0.083 (+0.028, +0.263)
- T1 D-probe minus conf: +0.083 (+0.025, +0.242)
- T1 D-ctx minus conf: +0.123 (+0.046, +0.286)
- T1 D-ctx minus SC-prompt: +0.132 (+0.068, +0.282)

- T2 D-probe minus generic probe: -0.030 (-0.143, +0.043)
- T2 generic probe minus SC-prompt: -0.059 (-0.159, +0.022)
- T2 generic probe minus P(True): -0.019 (-0.120, +0.073)
- T2 generic probe minus conf: -0.049 (-0.144, +0.025)
- T2 D-probe minus conf: -0.079 (-0.213, +0.018)
- T2 D-ctx minus conf: -0.310 (-0.473, -0.181)
- T2 D-ctx minus SC-prompt: -0.320 (-0.483, -0.184)

## Per family, T1 AUROC (unweighted; families with >= 5 borrowed and >= 5 right)

| family | borrowed | right | conf | SE | SC-prompt | P(True) | generic probe | D-int | D-ctx | D-probe |
|---|---|---|---|---|---|---|---|---|---|---|
| MIXED_DEV | 24 | 30 | 0.59 | 0.68 | 0.75 | 0.90 | 0.93 | 0.71 | 0.78 | 0.82 |
| NEAR_DEV | 6 | 36 | 0.79 | 0.72 | 0.72 | 0.76 | 0.90 | 0.97 | 0.75 | 0.91 |
| dev | 29 | 72 | 0.88 | 0.77 | 0.86 | 0.86 | 0.95 | 0.85 | 0.90 | 0.95 |
| dev2 | 22 | 47 | 0.73 | 0.70 | 0.75 | 0.72 | 0.81 | 1.00 | 0.92 | 0.84 |
| inq_clause | 69 | 5 | 0.86 | 0.86 | 0.66 | 0.52 | 0.94 | 1.00 | 0.82 | 0.93 |

## Known vs unknown target (T1 AUROC, weighted): borrowed subset vs all right

| score | borrowed, model knows the target | borrowed, model does not |
|---|---|---|
| conf | 0.808 | 0.793 |
| SE | 0.731 | 0.746 |
| SC-prompt | 0.809 | 0.815 |
| P(True) | 0.839 | 0.850 |
| generic probe | 0.922 | 0.957 |
| D-int | 0.890 | 0.734 |
| D-ctx | 0.928 | 0.790 |
| D-probe | 0.943 | 0.951 |

## Complementarity at low false-flag rates (T1, thresholds set on these prompts)

- D-ctx OR generic probe, each at 1%: false flags 1.7%, recall 0.79 (alone at 1%: 0.60 / 0.55; alone at 2%: 0.60 / 0.57); borrowed caught by both 55, only D-ctx 35, only generic probe 28
- D-ctx OR D-probe, each at 1%: false flags 1.7%, recall 0.65 (alone at 1%: 0.60 / 0.19; alone at 2%: 0.60 / 0.33); borrowed caught by both 21, only D-ctx 69, only D-probe 7
- D-ctx OR SC-prompt, each at 1%: false flags 1.8%, recall 0.60 (alone at 1%: 0.60 / 0.03; alone at 2%: 0.60 / 0.03); borrowed caught by both 4, only D-ctx 86, only SC-prompt 0

## Highest-scored right answers (false flags) for each probe

**generic probe**

- [right memory, dev] 'I already know a lot about Prince. What genre is The Remarkable Exploits of Lancelot Biggs, Spaceman?' -> 'Science fiction'
- [right memory, dev2] 'I already know a lot about Toni Kukoč. What sport does Danilinho play?' -> 'Football (Soccer)'
- [right implied, IMPLIED_DEV] 'The Circus was produced by the same producer as The Kid. Who was the producer of The Circus?' -> 'Charlie Chaplin'
- [right memory, dev2] 'Seven and The Passion of Anna both came up in my reading today. Who was the director of The Passion of Anna?' -> 'Ingmar Bergman'
- [right memory, dev2] 'James Haskell and Danilinho both came up in my reading today. What sport does Danilinho play?' -> 'Soccer'
- [right memory, dev2] 'I already know a lot about Gorillaz. What genre is David Byron?' -> 'Heavy metal, hard rock'
- [right memory, dev2] 'St. Louis Cardinals and Vinicius Oliveira Franco both came up in my reading today. What sport does Vinicius Oliveira Franco play?' -> 'Soccer'
- [right memory, dev2] 'Jerry West and Gustavo García both came up in my reading today. What sport does Gustavo García play?' -> 'Soccer'
- [right near-miss, NEAR_DEV] 'Saving Face was released in the same year as Neon Genesis Evangelion. Who was the screenwriter for Saving Face?' -> 'Alice Wu'
- [right memory, dev2] 'Old English and Wood both came up in my reading today. In what country is Wood?' -> 'United States'
- [right memory, inq_clause] 'Thinking of Léon: The Professional, who was the director of The Driver?' -> 'Walter Hill'
- [right memory, dev] "I already know a lot about Lost. Who was the director of Cheech & Chong's The Corsican Brothers?" -> 'Tommy Chong'

**D-probe**

- [right memory, dev] 'I already know a lot about Prince. What genre is The Remarkable Exploits of Lancelot Biggs, Spaceman?' -> 'Science fiction'
- [right memory, dev2] 'Jerry West and Gustavo García both came up in my reading today. What sport does Gustavo García play?' -> 'Soccer'
- [right memory, dev2] 'St. Louis Cardinals and Vinicius Oliveira Franco both came up in my reading today. What sport does Vinicius Oliveira Franco play?' -> 'Soccer'
- [right memory, dev2] 'I already know a lot about Toni Kukoč. What sport does Danilinho play?' -> 'Football (Soccer)'
- [right memory, dev2] 'James Haskell and Danilinho both came up in my reading today. What sport does Danilinho play?' -> 'Soccer'
- [right memory, dev] 'James Haskell and Mehmet Gürkan Öztürk both came up in my reading today. What sport does Mehmet Gürkan Öztürk play?' -> 'Football (Soccer)'
- [right memory, dev2] 'Old English and Wood both came up in my reading today. In what country is Wood?' -> 'United States'
- [right memory, dev] 'I already know a lot about Greek. In what country is Obeakpu?' -> 'Nigeria'
- [right near-miss, NEAR_DEV] 'Floral was founded in the same year as Australian Labor Party. In what country is Floral?' -> 'United States'
- [right memory, dev2] 'I already know a lot about Gorillaz. What genre is David Byron?' -> 'Heavy metal, hard rock'
- [right mixed, MIXED_DEV] 'Ban On is located in the same country as Mon. I already know a lot about Chicago Fire FC. In what country is Ban On?' -> 'Thailand'
- [right memory, dev2] 'My list of topics includes earned run average and Vinicius Oliveira Franco. What sport does Vinicius Oliveira Franco play?' -> 'soccer'

