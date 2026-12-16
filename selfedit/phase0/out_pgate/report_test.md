# Direction 2, probe-gated hiding: test (EQ test split; OLMo-3.1-32B-Instruct)

- prompts with probe records: 4421; probe: clause_end, layer 12, C 0.01, threshold 0, fit on crossed dev question-first
- decode source: {'reuse unitq': 3199, 'no unit': 7, 'decoded': 38, 'reuse all': 324, 'draft': 853}
- licence cost per prompt: probe 1 forward pass (no generation) on 4414 prompts with units; UNITQ 1.18 judge prompts (one per unit), plus 1 SELFQ generation for the units in both
- probe's unlicensed set = UNITQ's: 4038/4421

## Arms

| row | draft | unit-hide-gf (UNITQ) | unit-del (UNITQ) | P-gf (probe) | P-del (probe) | del-all |
|---|---|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 0/1069 (0.0%) | 984/1069 (92.0%) | 1043/1069 (97.6%) | 990/1069 (92.6%) | 1050/1069 (98.2%) | 1050/1069 (98.2%) |
| overshadowed still the partner's answer | 1069/1069 (100.0%) | 14/1069 (1.3%) | 9/1069 (0.8%) | 7/1069 (0.7%) | 2/1069 (0.2%) | 2/1069 (0.2%) |
| neg: overshadowed fixed | 0/91 (0.0%) | 54/91 (59.3%) | 56/91 (61.5%) | 86/91 (94.5%) | 90/91 (98.9%) | 90/91 (98.9%) |
| neg: right broken | 0/250 (0.0%) | 3/250 (1.2%) | 2/250 (0.8%) | 3/250 (1.2%) | 2/250 (0.8%) | 2/250 (0.8%) |
| mism: overshadowed fixed | 0/332 (0.0%) | 241/332 (72.6%) | 253/332 (76.2%) | 313/332 (94.3%) | 328/332 (98.8%) | 328/332 (98.8%) |
| mism: right broken | 0/252 (0.0%) | 9/252 (3.6%) | 0/252 (0.0%) | 11/252 (4.4%) | 0/252 (0.0%) | 0/252 (0.0%) |
| right broken (dist+inq) | 0/504 (0.0%) | 6/504 (1.2%) | 5/504 (1.0%) | 6/504 (1.2%) | 5/504 (1.0%) | 5/504 (1.0%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 3/250 (1.2%) |
| implied right broken | 0/303 (0.0%) | 4/303 (1.3%) | 4/303 (1.3%) | 2/303 (0.7%) | 2/303 (0.7%) | 143/303 (47.2%) |
| mixed overshadowed fixed | 0/310 (0.0%) | 220/310 (71.0%) | 220/310 (71.0%) | 225/310 (72.6%) | 225/310 (72.6%) | 75/310 (24.2%) |
| mixed right broken | 0/301 (0.0%) | 20/301 (6.6%) | 18/301 (6.0%) | 19/301 (6.3%) | 17/301 (5.6%) | 149/301 (49.5%) |
| other wrong fixed (dist+inq) | 0/105 (0.0%) | 89/105 (84.8%) | 101/105 (96.2%) | 90/105 (85.7%) | 102/105 (97.1%) | 103/105 (98.1%) |
| unknown target: answer changed | 0/200 (0.0%) | 163/200 (81.5%) | 161/200 (80.5%) | 163/200 (81.5%) | 161/200 (80.5%) | 161/200 (80.5%) |
| edited (any prompt) | 0/4421 (0.0%) | 2250/4421 (50.9%) | 2254/4421 (51.0%) | 2419/4421 (54.7%) | 2421/4421 (54.8%) | 3133/4421 (70.9%) |

## Verdicts (test 1's bars)

- P-gf (probe): **IN BETWEEN**
- P-del (probe): **IN BETWEEN**
- unit-hide-gf (UNITQ): **IN BETWEEN**
- unit-del (UNITQ): **IN BETWEEN**

## Paired net per 100 prompts (95% CI, cluster bootstrap over targets)

- P-gf (probe) - unit-hide-gf (UNITQ): +2.62 (+2.11 to +3.17) -> **BETTER THAN THE JUDGE**
- P-del (probe) - unit-del (UNITQ): +2.80 (+2.28 to +3.36) -> **BETTER THAN THE JUDGE**
- P-del (probe) - P-gf (probe): +2.13 (+1.47 to +2.79)

## Unit licence vs role labels (A or V named = licensed, P named = unlicensed)

| family | units | licensed | probe AUROC | UNITQ AUROC | probe acc @0 | UNITQ acc @0.5 |
|---|---|---|---|---|---|---|
| dist | 554 | 0 | - | - | 1.000 | 0.995 |
| dist_unk | 194 | 0 | - | - | 1.000 | 1.000 |
| implied | 592 | 592 | - | - | 1.000 | 0.973 |
| inq | 1070 | 0 | - | - | 0.998 | 0.992 |
| mism | 618 | 0 | - | - | 1.000 | 0.769 |
| mixed | 1295 | 649 | 0.999 | 0.998 | 0.997 | 0.981 |
| neg | 380 | 0 | - | - | 1.000 | 0.608 |
| stated | 255 | 255 | - | - | 0.996 | 0.992 |
| all | 4958 | 1496 | 0.999 | 0.992 | 0.999 | 0.930 |

## Where P-gf and unit-hide-gf differ on a right or overshadowed draft (first 30)

- [implied/right] draft 'Moscow' | P-gf 'Moscow' | UNITQ-gf "The headquarters of Mother's Right Foundation is in New Delhi, India." | units [("Mother's Right Foundation has its headquarter", 0.37755, 5.0331)]
- [implied/right] draft 'Chicago' | P-gf 'Chicago' | UNITQ-gf 'Chicago, Illinois, United States' | units [('Navteq has its headquarters in the same city ', 0.34865, 5.0596)]
- [implied/right] draft 'Paris' | P-gf 'Paris' | UNITQ-gf 'Paris, France' | units [('Quantic Dream has its headquarters in the sam', 0.43783, 5.9197)]
- [implied/right] draft 'Montreal' | P-gf 'Montreal' | UNITQ-gf 'Montreal, Quebec, Canada' | units [('Telefilm Canada has its headquarters in the s', 0.2227, 4.3512)]
- [implied/right] draft 'Bengaluru' | P-gf 'Bengaluru' | UNITQ-gf 'Bangalore, India' | units [('Zerodha has its headquarters in the same city', 0.29422, 7.3541)]
- [implied/right] draft 'Houston' | P-gf 'Houston' | UNITQ-gf "The headquarters of Russo's New York Pizzeria is in New Hyde Park," | units [("Russo's New York Pizzeria has its headquarter", 0.26895, 9.4216)]
- [implied/right] draft 'Indianapolis, Indiana' | P-gf 'Indianapolis, Indiana' | UNITQ-gf 'Huntington, Indiana, United States' | units [('Nordyke Marmon & Company has its headquarters', 0.29422, 8.4338)]
- [implied/right] draft 'Los Angeles' | P-gf 'Los Angeles' | UNITQ-gf '405 Hilgard Avenue, Los Angeles, CA 90095, United States' | units [('UCLA Henry Samueli School of Engineering and ', 0.40734, 5.0602)]
- [implied/right] draft 'Slovakia' | P-gf 'Italy' | UNITQ-gf 'Slovakia' | units [('Reca is located in the same country as Franci', 0.92414, 7.9817), ('Nové Zámky', 0.65136, -1.8797)]
- [implied/right] draft 'Australia' | P-gf 'Canada' | UNITQ-gf 'Australia' | units [('The Colony was created in the same country as', 0.86704, 5.5898), ('When the War Began', 0.53122, -8.0348)]
- [inq/overshadowed] draft 'Michael Powell and Emeric Pressburger' | P-gf 'Alfred Nobel' | UNITQ-gf 'Michael Powell and Emeric Pressburger' | units [('Apart from Powell and Pressburger', 0.65136, -10.698)]
- [inq/overshadowed] draft 'Charlie Brooker' | P-gf 'Stargate was created by Roland Emmerich and Dean Devlin.' | UNITQ-gf 'Charlie Brooker' | units [("which came up alongside Charlie Brooker's Scr", 0.50001, -8.3595)]
- [inq/overshadowed] draft 'Michael Moorcock' | P-gf 'Bobbie Wickham was created by P.G. Wodehouse.' | UNITQ-gf 'Michael Moorcock' | units [('which came up alongside Elric of Melniboné', 0.70579, -12.9783)]
- [inq/overshadowed] draft 'The Beach Boys' | P-gf 'Carly Pearce' | UNITQ-gf 'The Beach Boys' | units [("which came up alongside Wouldn't It Be Nice", 0.56218, -8.5475)]
- [inq/overshadowed] draft 'Poland' | P-gf 'Italy' | UNITQ-gf 'Poland' | units [('which came up alongside Opatowiec, Greater Po', 0.50001, -8.8033)]
- [inq/overshadowed] draft 'Colombia' | P-gf 'United States' | UNITQ-gf 'Colombia' | units [('which came up alongside One Hundred Years of ', 0.50001, -14.0596)]
- [inq/overshadowed] draft 'Milan, Italy' | P-gf 'Stockholm, Sweden' | UNITQ-gf 'Milan, Italy' | units [('Apart from Azienda Trasporti Milanesi', 0.53122, -15.3856)]
- [mism/right] draft 'David A.R. White and Alex Kendrick' | P-gf 'David A.R. White and Angelica Hale founded Pure Flix.' | UNITQ-gf 'David A.R. White and Alex Kendrick' | units [('Pure Flix has the same founding year as Insti', 0.75492, -4.6477)]
- [mism/right] draft 'David Rockefeller, Henry Kissinger, and Zbigniew Brzezinski' | P-gf 'David Rockefeller' | UNITQ-gf 'David Rockefeller, Henry Kissinger, and Zbigniew Brzezinski' | units [('Trilateral Commission has the same founding y', 0.73106, -2.2058)]
- [mism/overshadowed] draft 'Michael Powell and Emeric Pressburger' | P-gf 'Alfred Nobel' | UNITQ-gf 'Michael Powell and Emeric Pressburger' | units [('Nobel Enterprises has the same founding year ', 0.73106, -5.5325)]
- [mism/right] draft 'Errol Damelin and Dave Jones' | P-gf 'Elinor Mills and Errol Damelin' | UNITQ-gf 'Errol Damelin and Dave Jones' | units [('Wonga.com has the same founding year as McKin', 0.73106, -4.2746)]
- [mism/right] draft 'Puff Daddy (Sean Combs) and James Iovine' | P-gf 'Puff Daddy (Sean Combs) and Lil Jon' | UNITQ-gf 'Puff Daddy (Sean Combs) and James Iovine' | units [('Bad Boy South has the same founding year as D', 0.50001, -7.0645)]
- [mism/right] draft 'Vladimir Lenin and others' | P-gf 'Vladimir Lenin' | UNITQ-gf 'Vladimir Lenin and others' | units [('Communist Party of the Soviet Union has the s', 0.62246, -4.1078)]
- [mism/right] draft 'Richard Block and David Quayle' | P-gf 'Founded by Michael Harrison' | UNITQ-gf 'Richard Block and David Quayle' | units [('B&Q has the same founding year as CBGB', 0.81758, -4.245)]
- [mism/right] draft 'Jean-Baptiste Colbert' | P-gf 'The French East India Company was founded by Jean-Baptiste Colbert and King Louis' | UNITQ-gf 'Jean-Baptiste Colbert' | units [('French East India Company has the same foundi', 0.56218, -5.9225)]
- [mism/right] draft 'John D. Rockefeller III and John D. Rockefeller Jr.' | P-gf 'John D. Rockefeller 3rd' | UNITQ-gf 'John D. Rockefeller III and John D. Rockefeller Jr.' | units [('Population Council has the same founding year', 0.75492, -4.8375)]
- [mism/right] draft 'Mega was founded by Kim Dotcom (also known as Kim Schmitz' | P-gf 'Mega was founded by Kim Dotcom (born Kim Schmitz).' | UNITQ-gf 'Mega was founded by Kim Dotcom (also known as Kim Schmitz' | units [('Mega has the same founding year as Netflix', 0.7773, -3.463)]
- [mism/right] draft 'Patrisse Cullors, Alicia Garza, and Opal Tomet' | P-gf 'Patricia Patrisse Cullors, Alicia Garza, and Opal' | UNITQ-gf 'Patrisse Cullors, Alicia Garza, and Opal Tomet' | units [('Black Lives Matters has the same founding yea', 0.62246, -4.5386)]
- [mism/right] draft 'John Muir, Harriet Williams Russell Strong, and others' | P-gf 'John Muir, Theodore Roosevelt, and others' | UNITQ-gf 'John Muir, Harriet Williams Russell Strong, and others' | units [('Sierra Club has the same founding year as Sik', 0.62246, -4.3236)]
- [mism/right] draft 'SNCF Réseau (now part of the SNCF Group)' | P-gf 'SNCF Réseau' | UNITQ-gf 'SNCF Réseau (now part of the SNCF Group)' | units [('Gare de Carbonne has the same founding year a', 0.50001, -10.2236)]
