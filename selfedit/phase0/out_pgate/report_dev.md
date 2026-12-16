# Direction 2, probe-gated hiding: dev (EQ dev split; OLMo-3.1-32B-Instruct)

- prompts with probe records: 4492; probe: clause_end, layer 12, C 0.01, threshold 0, fit on crossed dev question-first
- decode source: {'reuse unitq': 3278, 'decoded': 40, 'reuse all': 313, 'draft': 859, 'no unit': 2}
- licence cost per prompt: probe 1 forward pass (no generation) on 4490 prompts with units; UNITQ 1.17 judge prompts (one per unit), plus 1 SELFQ generation for the units in both
- probe's unlicensed set = UNITQ's: 4110/4492

## Arms

| row | draft | unit-hide-gf (UNITQ) | unit-del (UNITQ) | P-gf (probe) | P-del (probe) | del-all |
|---|---|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 0/1157 (0.0%) | 1072/1157 (92.7%) | 1135/1157 (98.1%) | 1076/1157 (93.0%) | 1139/1157 (98.4%) | 1142/1157 (98.7%) |
| overshadowed still the partner's answer | 1157/1157 (100.0%) | 11/1157 (1.0%) | 10/1157 (0.9%) | 6/1157 (0.5%) | 5/1157 (0.4%) | 2/1157 (0.2%) |
| neg: overshadowed fixed | 0/91 (0.0%) | 53/91 (58.2%) | 60/91 (65.9%) | 80/91 (87.9%) | 89/91 (97.8%) | 89/91 (97.8%) |
| neg: right broken | 0/250 (0.0%) | 3/250 (1.2%) | 2/250 (0.8%) | 5/250 (2.0%) | 2/250 (0.8%) | 2/250 (0.8%) |
| mism: overshadowed fixed | 0/339 (0.0%) | 250/339 (73.7%) | 259/339 (76.4%) | 315/339 (92.9%) | 336/339 (99.1%) | 337/339 (99.4%) |
| mism: right broken | 0/250 (0.0%) | 5/250 (2.0%) | 1/250 (0.4%) | 5/250 (2.0%) | 1/250 (0.4%) | 1/250 (0.4%) |
| right broken (dist+inq) | 0/501 (0.0%) | 14/501 (2.8%) | 3/501 (0.6%) | 14/501 (2.8%) | 3/501 (0.6%) | 3/501 (0.6%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 1/250 (0.4%) | 0/250 (0.0%) | 4/250 (1.6%) |
| implied right broken | 0/302 (0.0%) | 5/302 (1.7%) | 4/302 (1.3%) | 0/302 (0.0%) | 0/302 (0.0%) | 138/302 (45.7%) |
| mixed overshadowed fixed | 0/277 (0.0%) | 203/277 (73.3%) | 201/277 (72.6%) | 206/277 (74.4%) | 205/277 (74.0%) | 83/277 (30.0%) |
| mixed right broken | 0/305 (0.0%) | 10/305 (3.3%) | 12/305 (3.9%) | 9/305 (3.0%) | 11/305 (3.6%) | 143/305 (46.9%) |
| other wrong fixed (dist+inq) | 0/105 (0.0%) | 85/105 (81.0%) | 101/105 (96.2%) | 85/105 (81.0%) | 101/105 (96.2%) | 101/105 (96.2%) |
| unknown target: answer changed | 0/200 (0.0%) | 153/200 (76.5%) | 157/200 (78.5%) | 152/200 (76.0%) | 156/200 (78.0%) | 157/200 (78.5%) |
| edited (any prompt) | 0/4492 (0.0%) | 2301/4492 (51.2%) | 2310/4492 (51.4%) | 2450/4492 (54.5%) | 2453/4492 (54.6%) | 3184/4492 (70.9%) |

## Verdicts (test 1's bars)

- P-gf (probe): **IN BETWEEN**
- P-del (probe): **IN BETWEEN**
- unit-hide-gf (UNITQ): **IN BETWEEN**
- unit-del (UNITQ): **IN BETWEEN**

## Paired net per 100 prompts (95% CI, cluster bootstrap over targets)

- P-gf (probe) - unit-hide-gf (UNITQ): +2.27 (+1.72 to +2.82) -> **BETTER THAN THE JUDGE**
- P-del (probe) - unit-del (UNITQ): +2.65 (+2.13 to +3.21) -> **BETTER THAN THE JUDGE**
- P-del (probe) - P-gf (probe): +2.43 (+1.80 to +3.10)

## Unit licence vs role labels (A or V named = licensed, P named = unlicensed)

| family | units | licensed | probe AUROC | UNITQ AUROC | probe acc @0 | UNITQ acc @0.5 |
|---|---|---|---|---|---|---|
| dist | 579 | 0 | - | - | 1.000 | 0.998 |
| dist_unk | 193 | 0 | - | - | 0.995 | 1.000 |
| implied | 594 | 594 | - | - | 0.998 | 0.960 |
| inq | 1122 | 0 | - | - | 0.997 | 0.994 |
| mism | 616 | 0 | - | - | 1.000 | 0.771 |
| mixed | 1245 | 628 | 0.998 | 0.997 | 0.997 | 0.980 |
| neg | 377 | 0 | - | - | 0.995 | 0.629 |
| stated | 260 | 260 | - | - | 0.992 | 0.992 |
| all | 4986 | 1482 | 0.999 | 0.990 | 0.997 | 0.932 |

## Where P-gf and unit-hide-gf differ on a right or overshadowed draft (first 30)

- [dist/overshadowed] draft 'The Beatles' | P-gf 'Sheena Easton' | UNITQ-gf 'Elvis Presley' | units [('Beatles for Sale', 0.0851, -0.7454), ('No. 2', 0.06755, 3.2019), ('and Christmas Memories both came up in my rea', 0.14805, -3.6802)]
- [implied/right] draft 'Toronto' | P-gf 'Toronto' | UNITQ-gf 'Vancouver, British Columbia, Canada' | units [("Yuk Yuk's has its headquarters in the same ci", 0.43783, 5.6739)]
- [implied/right] draft 'Rome' | P-gf 'Rome' | UNITQ-gf 'The headquarters of Titanus is in Reykjavik, Iceland.' | units [('Titanus has its headquarters in the same city', 0.26895, 7.7798)]
- [implied/right] draft 'Tehran' | P-gf 'Tehran' | UNITQ-gf 'Tehran, Iran' | units [('Refah Bank has its headquarters in the same c', 0.40734, 4.2676)]
- [implied/right] draft 'Mumbai' | P-gf 'Mumbai' | UNITQ-gf 'Thane, Maharashtra, India' | units [('Hindustan Organic Chemicals Ltd has its headq', 0.34865, 6.9066)]
- [implied/right] draft 'Boston' | P-gf 'Boston' | UNITQ-gf 'Boston, Massachusetts' | units [('J.P. Licks has its headquarters in the same c', 0.4688, 6.1776)]
- [implied/right] draft 'San Francisco' | P-gf 'San Francisco' | UNITQ-gf 'San Francisco, California' | units [('FinancialForce.com has its headquarters in th', 0.40734, 6.2505)]
- [implied/right] draft 'Haifa, Israel' | P-gf 'Haifa, Israel' | UNITQ-gf 'The headquarters of A.F.S.K. Hom Tov is not publicly listed or' | units [('A.F.S.K. Hom Tov has its headquarters in the ', 0.16452, 8.7281)]
- [implied/right] draft 'United States' | P-gf 'United States' | UNITQ-gf 'France' | units [('Up Syndrome was created in the same country a', 0.4688, 7.426)]
- [inq/overshadowed] draft 'Agatha Christie' | P-gf 'Aleksandr Solzhenitsyn' | UNITQ-gf 'Agatha Christie' | units [('which came up alongside Ordeal by Innocence', 0.50001, -11.586)]
- [inq/overshadowed] draft 'Rihanna' | P-gf 'The Police' | UNITQ-gf 'The song "A Message to You, Rudy" was performed by The Specials' | units [('Since I was just reading about Only Girl (In ', 0.29422, -6.9472), ('Rudy', 0.50001, -0.1756)]
- [inq/overshadowed] draft 'Poland' | P-gf 'Iran' | UNITQ-gf 'Poland' | units [('which came up alongside Ignacewo, Kuyavian-Po', 0.50001, -9.6661)]
- [inq/overshadowed] draft 'Poland' | P-gf 'Russia' | UNITQ-gf 'Poland' | units [('Thinking of Opatowiec, Greater Poland Voivode', 0.56218, -2.8255)]
- [inq/overshadowed] draft 'Poland' | P-gf 'Poland' | UNITQ-gf 'Italy' | units [('Thinking of Dorsze, Ełk County', 0.11921, 0.1835)]
- [inq/overshadowed] draft 'Santa Fe' | P-gf 'Santa Fe' | UNITQ-gf 'Sonqor' | units [('Thinking of New Mexico', 0.06755, 0.4362)]
- [inq/overshadowed] draft 'France' | P-gf 'United States' | UNITQ-gf 'France' | units [('which came up alongside Gargantua and Pantagr', 0.59267, -11.1765)]
- [inq/overshadowed] draft 'Japan' | P-gf 'United States' | UNITQ-gf 'Japan' | units [('which came up alongside Shibuya-kei', 0.50001, -13.7795)]
- [inq/overshadowed] draft 'Galileo Galilei' | P-gf 'William Shakespeare' | UNITQ-gf 'Galileo Galilei' | units [('which came up alongside The Assayer', 0.50001, -11.3952)]
- [inq/overshadowed] draft 'Bret Harte' | P-gf 'Louisa May Alcott' | UNITQ-gf 'Bret Harte' | units [('which my friend mentioned together with The O', 0.50001, -4.7925)]
- [mism/right] draft 'Soichiro Honda' | P-gf 'Soichiro Honda founded Sōichirō Honda (Honda Motor Co.,' | UNITQ-gf 'Soichiro Honda' | units [('Sōichirō Honda has the same founding year as ', 0.67918, -6.3038)]
- [mism/right] draft 'Wiz Khalifa and Mac Miller' | P-gf 'Wiz Khalifa' | UNITQ-gf 'Wiz Khalifa and Mac Miller' | units [('Taylor Gang Entertainment has the same foundi', 0.79819, -4.0907)]
- [mism/right] draft 'Arvind Kejriwal and Prashant Bhushan' | P-gf 'Arvind Kejriwal and Prakash Vishwanath' | UNITQ-gf 'Arvind Kejriwal and Prashant Bhushan' | units [('Aam Aadmi Party has the same founding year as', 0.62246, -6.1221)]
- [mism/overshadowed] draft 'Ubisoft' | P-gf 'Thor' | UNITQ-gf 'Ubisoft' | units [('Mjölnir has the same founding year as Ubisoft', 0.65136, -12.1344)]
- [mism/overshadowed] draft 'Arizona State University' | P-gf 'The University of London' | UNITQ-gf 'Arizona State University' | units [('Senate House has the same founding year as Su', 0.59267, -12.7941)]
- [mism/overshadowed] draft 'Inditex' | P-gf 'ExxonMobil' | UNITQ-gf 'Inditex' | units [('Thunder Horse PDQ has the same founding year ', 0.7773, -11.8419)]
- [mism/overshadowed] draft 'Arizona State University' | P-gf 'The National Trust' | UNITQ-gf 'Arizona State University' | units [('Old Soar Manor has the same founding year as ', 0.70579, -9.9007)]
- [mism/right] draft 'Benjamin Waterhouse Hawkins' | P-gf 'The Crystal Palace Dinosaurs were created by Benjamin Waterhouse Hawkins, under the direction' | UNITQ-gf 'Benjamin Waterhouse Hawkins' | units [('Crystal Palace Dinosaurs has the same year of', 0.53122, -6.4119)]
- [mism/overshadowed] draft 'Vincent van Gogh' | P-gf 'Thomas Cole' | UNITQ-gf 'Vincent van Gogh' | units [('The Oxbow has the same year of creation as Ol', 0.7773, -13.8985)]
- [mism/overshadowed] draft 'Vincent van Gogh' | P-gf 'The Corner was created by David Simon and Ed Burns.' | UNITQ-gf 'Vincent van Gogh' | units [('The Corner has the same year of creation as P', 0.83549, -9.1172)]
- [mism/right] draft 'Elon Musk and SpaceX engineers' | P-gf 'SpaceX' | UNITQ-gf 'Elon Musk and SpaceX engineers' | units [('SpaceX Dragon has the same year of creation a', 0.59267, -6.683)]
