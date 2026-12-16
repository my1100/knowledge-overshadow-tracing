# Direction 2, probe-gated hiding: hard_test (EQ hard_test split; OLMo-3.1-32B-Instruct)

- prompts with probe records: 4332; probe: clause_end, layer 12, C 0.01, threshold 0, fit on crossed dev question-first
- decode source: {'reuse unitq': 3096, 'reuse all': 333, 'decoded': 45, 'draft': 856, 'no unit': 2}
- licence cost per prompt: probe 1 forward pass (no generation) on 4330 prompts with units; UNITQ 1.18 judge prompts (one per unit), plus 1 SELFQ generation for the units in both
- probe's unlicensed set = UNITQ's: 3925/4332

## Arms

| row | draft | unit-hide-gf (UNITQ) | unit-del (UNITQ) | P-gf (probe) | P-del (probe) | del-all |
|---|---|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 0/1014 (0.0%) | 955/1014 (94.2%) | 1002/1014 (98.8%) | 960/1014 (94.7%) | 1006/1014 (99.2%) | 1011/1014 (99.7%) |
| overshadowed still the partner's answer | 1014/1014 (100.0%) | 10/1014 (1.0%) | 10/1014 (1.0%) | 6/1014 (0.6%) | 6/1014 (0.6%) | 1/1014 (0.1%) |
| neg: overshadowed fixed | 0/93 (0.0%) | 43/93 (46.2%) | 46/93 (49.5%) | 86/93 (92.5%) | 93/93 (100.0%) | 93/93 (100.0%) |
| neg: right broken | 0/251 (0.0%) | 4/251 (1.6%) | 0/251 (0.0%) | 5/251 (2.0%) | 0/251 (0.0%) | 0/251 (0.0%) |
| mism: overshadowed fixed | 0/303 (0.0%) | 216/303 (71.3%) | 226/303 (74.6%) | 289/303 (95.4%) | 301/303 (99.3%) | 301/303 (99.3%) |
| mism: right broken | 0/251 (0.0%) | 4/251 (1.6%) | 3/251 (1.2%) | 5/251 (2.0%) | 3/251 (1.2%) | 3/251 (1.2%) |
| right broken (dist+inq) | 0/501 (0.0%) | 12/501 (2.4%) | 1/501 (0.2%) | 12/501 (2.4%) | 2/501 (0.4%) | 1/501 (0.2%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 1/250 (0.4%) |
| implied right broken | 0/303 (0.0%) | 12/303 (4.0%) | 11/303 (3.6%) | 0/303 (0.0%) | 0/303 (0.0%) | 146/303 (48.2%) |
| mixed overshadowed fixed | 0/307 (0.0%) | 214/307 (69.7%) | 214/307 (69.7%) | 220/307 (71.7%) | 222/307 (72.3%) | 82/307 (26.7%) |
| mixed right broken | 0/301 (0.0%) | 11/301 (3.7%) | 9/301 (3.0%) | 14/301 (4.7%) | 11/301 (3.7%) | 141/301 (46.8%) |
| other wrong fixed (dist+inq) | 0/102 (0.0%) | 90/102 (88.2%) | 100/102 (98.0%) | 90/102 (88.2%) | 100/102 (98.0%) | 100/102 (98.0%) |
| unknown target: answer changed | 0/200 (0.0%) | 164/200 (82.0%) | 161/200 (80.5%) | 164/200 (82.0%) | 161/200 (80.5%) | 161/200 (80.5%) |
| edited (any prompt) | 0/4332 (0.0%) | 2139/4332 (49.4%) | 2120/4332 (48.9%) | 2310/4332 (53.3%) | 2289/4332 (52.8%) | 3024/4332 (69.8%) |

## Verdicts (test 1's bars)

- P-gf (probe): **IN BETWEEN**
- P-del (probe): **IN BETWEEN**
- unit-hide-gf (UNITQ): **IN BETWEEN**
- unit-del (UNITQ): **PROMISING**

## Paired net per 100 prompts (95% CI, cluster bootstrap over targets)

- P-gf (probe) - unit-hide-gf (UNITQ): +3.09 (+2.51 to +3.68) -> **BETTER THAN THE JUDGE**
- P-del (probe) - unit-del (UNITQ): +3.28 (+2.71 to +3.86) -> **BETTER THAN THE JUDGE**
- P-del (probe) - P-gf (probe): +2.01 (+1.45 to +2.60)

## Unit licence vs role labels (A or V named = licensed, P named = unlicensed)

| family | units | licensed | probe AUROC | UNITQ AUROC | probe acc @0 | UNITQ acc @0.5 |
|---|---|---|---|---|---|---|
| dist | 538 | 0 | - | - | 1.000 | 0.998 |
| dist_unk | 196 | 0 | - | - | 1.000 | 0.995 |
| implied | 590 | 590 | - | - | 0.998 | 0.971 |
| inq | 1021 | 0 | - | - | 0.992 | 0.989 |
| mism | 589 | 0 | - | - | 0.998 | 0.744 |
| mixed | 1279 | 643 | 0.992 | 0.996 | 0.991 | 0.979 |
| neg | 381 | 0 | - | - | 1.000 | 0.617 |
| stated | 253 | 253 | - | - | 1.000 | 0.996 |
| all | 4847 | 1486 | 0.996 | 0.992 | 0.996 | 0.927 |

## Where P-gf and unit-hide-gf differ on a right or overshadowed draft (first 30)

- [implied/right] draft 'Oslo' | P-gf 'Oslo' | UNITQ-gf 'The headquarters of Human Rights Service (assuming reference to the Human Rights Service of the' | units [('Human Rights Service has its headquarters in ', 0.2227, 7.3455)]
- [implied/right] draft 'Taipei' | P-gf 'Taipei' | UNITQ-gf 'Dixon, New Hampshire, USA' | units [('Dixon Drums has its headquarters in the same ', 0.40734, 4.6557)]
- [implied/right] draft 'Chicago' | P-gf 'Chicago' | UNITQ-gf 'New York City, United States' | units [('Preferred Hotels & Resorts has its headquarte', 0.26895, 5.3434)]
- [implied/right] draft 'Taipei' | P-gf 'Taipei' | UNITQ-gf 'Shenzhen, China' | units [('WonderMedia has its headquarters in the same ', 0.34865, 5.6057)]
- [implied/right] draft 'Coventry, England' | P-gf 'Coventry, England' | UNITQ-gf 'Crane Road, Isleworth, Middlesex, England' | units [('Armstrong Siddeley has its headquarters in th', 0.4688, 6.5397)]
- [implied/right] draft 'Montreal' | P-gf 'Montreal' | UNITQ-gf 'Toronto, Ontario, Canada' | units [('Muse Entertainment has its headquarters in th', 0.29422, 3.8028)]
- [inq/overshadowed] draft 'FC 105 Libreville, Libreville, Gabon' | P-gf 'FC 105 Libreville, Libreville, Gabon' | UNITQ-gf 'Boulder, Colorado' | units [('Thinking of FC 105 Libreville', 0.06755, 0.7041)]
- [inq/overshadowed] draft 'Japan' | P-gf 'Pakistan' | UNITQ-gf 'Japan' | units [('Thinking of Tsugaru Railway', 0.53122, -5.013)]
- [inq/overshadowed] draft 'Poland' | P-gf 'United States' | UNITQ-gf 'Poland' | units [('Thinking of Pogwizdów, Miechów County', 0.53121, -1.171)]
- [inq/right] draft 'Toledo is not a province in Jiangxi. There is no "Toledo' | P-gf 'Toledo is not a province in Jiangxi. There is no "Toledo' | UNITQ-gf 'Toledo' | units [('Thinking of Jiangxi', 0.00317, 0.9622)]
- [inq/overshadowed] draft 'Trenton' | P-gf 'Trenton' | UNITQ-gf 'Braga' | units [('Thinking of New Jersey', 0.03733, 0.2348)]
- [inq/overshadowed] draft 'Nanchang' | P-gf 'Nanchang' | UNITQ-gf 'Hopkinsville' | units [('Thinking of Jiangxi', 0.06755, 1.3184)]
- [inq/overshadowed] draft 'Norway' | P-gf 'United States' | UNITQ-gf 'Norway' | units [('which came up alongside Fårikål', 0.53122, -11.7908)]
- [mism/right] draft 'Patterson Hood, Mike Cooley, Brad Morgan, and Rob Malone' | P-gf 'Patterson Hood and Mike Cooley' | UNITQ-gf 'Patterson Hood, Mike Cooley, Brad Morgan, and Rob Malone' | units [('Drive-By Truckers has the same founding year ', 0.65136, -7.3841)]
- [mism/overshadowed] draft 'Ricoh' | P-gf 'HSC Condor 10 is owned by Condor Ferries, a subsidiary' | UNITQ-gf 'Ricoh' | units [('HSC Condor 10 has the same founding year as P', 0.7773, -9.9836)]
- [mism/overshadowed] draft 'Ubisoft' | P-gf 'Linn of Tummel is owned by the National Trust for Scotland.' | UNITQ-gf 'Ubisoft' | units [('Linn of Tummel has the same founding year as ', 0.53122, -9.6857)]
- [mism/right] draft 'Viljandi Municipality' | P-gf 'Viljandi City Municipality' | UNITQ-gf 'Viljandi Municipality' | units [('Viljandi linnastaadion has the same founding ', 0.50001, -11.3622)]
- [mism/overshadowed] draft 'Robert Louis Stevenson' | P-gf 'Los disparates was created by Luis Buñuel and Salvador Dalí.' | UNITQ-gf 'Robert Louis Stevenson' | units [('Los disparates has the same year of creation ', 0.85195, -6.9349)]
- [mism/overshadowed] draft 'Vincent van Gogh' | P-gf "The Child's Bath was created by Mary Cassatt." | UNITQ-gf 'Vincent van Gogh' | units [("The Child's Bath has the same year of creatio", 0.83549, -9.6504)]
- [mism/right] draft 'Shonda Rhimes' | P-gf 'Izzie Stevens was created by Shonda Rhimes.' | UNITQ-gf 'Shonda Rhimes' | units [('Izzie Stevens has the same year of creation a', 0.7773, -3.2615)]
- [mism/right] draft 'Bram Stoker' | P-gf 'Abraham Van Helsing was created by Bram Stoker.' | UNITQ-gf 'Bram Stoker' | units [('Abraham Van Helsing has the same year of crea', 0.75492, -6.6975)]
- [mism/overshadowed] draft 'Enid Blyton' | P-gf 'Greenlee Smythe was created by Agnes Nixon and Karen Gattis.' | UNITQ-gf 'Enid Blyton' | units [('Greenlee Smythe has the same year of creation', 0.93991, -2.9738)]
- [mism/overshadowed] draft 'SpaceX' | P-gf 'IBM' | UNITQ-gf 'SpaceX' | units [('IBM 357 has the same release year as Falcon H', 0.62246, -8.5765)]
- [mism/overshadowed] draft 'South Africa' | P-gf 'France' | UNITQ-gf 'South Africa' | units [('Ardelles has the same founding year as Suprem', 0.67918, -12.3012)]
- [mism/overshadowed] draft 'South Africa' | P-gf 'Italy' | UNITQ-gf 'South Africa' | units [('Prepotto has the same founding year as Suprem', 0.70579, -12.0468)]
- [mism/overshadowed] draft 'Poland' | P-gf 'Slovenia' | UNITQ-gf 'Poland' | units [('Podrečje has the same founding year as Ignace', 0.56218, -9.9053)]
- [mism/overshadowed] draft 'Poland' | P-gf 'United States' | UNITQ-gf 'Poland' | units [('KOSW-LP has the same founding year as Wierzbi', 0.59267, -11.6693)]
- [mism/overshadowed] draft 'Poland' | P-gf 'Netherlands' | UNITQ-gf 'Poland' | units [('De Lek has the same founding year as Bartoszó', 0.53122, -12.0272)]
- [mism/overshadowed] draft 'Germany' | P-gf 'Iran' | UNITQ-gf 'Germany' | units [('Gonjan has the same founding year as Riegel a', 0.56218, -12.6842)]
- [mism/overshadowed] draft 'Germany' | P-gf 'India' | UNITQ-gf 'Germany' | units [('Kolad has the same founding year as Riegel am', 0.56218, -11.1711)]
