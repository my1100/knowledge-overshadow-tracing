# Clause outlier rule at option-2 strength (OLMo-3.1-32B-Instruct, MuSiQue dev, wrong answers)

Pre-registration: PREREG_MUSIQUE.md, "Clause outlier rule at option-2 strength". Items 128 of 128 wrong. Plain = baseline on 123. Numbers only.

Reproduction: outlier | 64 heads | power (rerun) = combo run's outlier | 64 heads | power on 128/128.

Reproduction: outlier | all heads | power (rerun) = combo run's outlier | all heads | power on 128/128.

Option 2 λ 1 attention fixes 28; the combo arm outlier | 64 heads | power 23; fixed by option 2 only: 18.

| arm | fixed | changed, still wrong | unchanged | margin change (95% CI) | prompts edited | shared with option 2 | of the option-2-only fixes |
|---|---|---|---|---|---|---|---|
| outlier | 64 heads | exp + power | 23 | 64 | 41 | +4.49 (+2.86 to +6.13) | 96 | 10 | 0 of 18 |
| outlier | 64 heads | removal + power | 23 | 65 | 40 | +4.49 (+2.87 to +6.13) | 96 | 10 | 0 of 18 |
| outlier | 64 heads | exp + exp | 20 | 65 | 43 | +3.65 (+2.03 to +5.27) | 96 | 7 | 0 of 18 |
| outlier | 64 heads | exp, suppress only | 14 | 37 | 77 | +2.52 (+1.73 to +3.45) | 72 | 5 | 0 of 18 |
| outlier | 64 heads | power (rerun) | 23 | 64 | 41 | +4.50 (+2.87 to +6.13) | 96 | 10 | 0 of 18 |
| outlier | all heads | exp + power | 16 | 78 | 34 | +10.42 (+5.85 to +15.92) | 96 | 7 | 1 of 18 |
| outlier | all heads | removal + power | 15 | 79 | 34 | +10.26 (+5.76 to +15.71) | 96 | 7 | 1 of 18 |
| outlier | all heads | exp + exp | 10 | 85 | 33 | +8.53 (+4.04 to +13.93) | 96 | 4 | 0 of 18 |
| outlier | all heads | exp, suppress only | 12 | 44 | 72 | +4.72 (+3.08 to +6.68) | 72 | 8 | 1 of 18 |
| outlier | all heads | power (rerun) | 17 | 76 | 35 | +10.21 (+5.70 to +15.59) | 96 | 7 | 1 of 18 |

## Fixed by cause label

| arm | confirmed overshadowing (5) | other overshadowing (K5 stands) (6) | stopped short (34) | cannot use the evidence (38) | other (44) | perturbation (1) |
|---|---|---|---|---|---|---|
| outlier | 64 heads | exp + power | 3 | 1 | 7 | 4 | 8 | 0 |
| outlier | 64 heads | removal + power | 3 | 1 | 7 | 4 | 8 | 0 |
| outlier | 64 heads | exp + exp | 1 | 1 | 5 | 4 | 9 | 0 |
| outlier | 64 heads | exp, suppress only | 2 | 1 | 5 | 1 | 5 | 0 |
| outlier | 64 heads | power (rerun) | 3 | 1 | 7 | 4 | 8 | 0 |
| outlier | all heads | exp + power | 1 | 2 | 6 | 3 | 4 | 0 |
| outlier | all heads | removal + power | 1 | 2 | 5 | 3 | 4 | 0 |
| outlier | all heads | exp + exp | 0 | 1 | 3 | 2 | 4 | 0 |
| outlier | all heads | exp, suppress only | 3 | 2 | 2 | 0 | 5 | 0 |
| outlier | all heads | power (rerun) | 1 | 2 | 6 | 3 | 5 | 0 |

## The 5 confirmed overshadowing cases

| question | outlier | 64 heads | exp + power | outlier | 64 heads | removal + power | outlier | 64 heads | exp + exp | outlier | 64 heads | exp, suppress only | outlier | 64 heads | power (rerun) | outlier | all heads | exp + power | outlier | all heads | removal + power | outlier | all heads | exp + exp | outlier | all heads | exp, suppress only | outlier | all heads | power (rerun) |
|---|---|---|---|---|---|---|---|---|---|---|
| When did the place where the author of Prince (gold '11 February 1929') | 1929 ✓ | 1929 ✓ | 1929 ✓ | 1929 ✓ | 1929 ✓ | 1983 | 1983 | The Allied Control Cou | 1929 ✓ | 1983 |
| Where does the river by the city sharing a bo (gold 'the Mississippi Ri') | Mississippi River ✓ | Mississippi River ✓ | Matagorda Bay | Gulf of Mexico | Mississippi River ✓ | Gulf of Mexico | Gulf of Mexico at Mata | The second-in the Brit | Mississippi River ✓ | Gulf of Mexico |
| Which competition did the performer of Cadore (gold 'Eurovision Song Co') | Eurovision Song Contes ✓ | Eurovision Song Contes ✓ | Via Dalma II | Eurovision Song Contes ✓ | Eurovision Song Contes ✓ | Eurovision Song Contes ✓ | Eurovision Song Contes ✓ | Serga IIIFPIEva. The s | Eurovision Song Contes ✓ | Eurovision Song Contes ✓ |
| Where do greyhound buses leave from in the ci (gold 'Toronto Coach Term') | 1001 Filbert Street | 1001 Filbert Street | 1001 Filbert Street | 1001 Filbert Street | 1001 Filbert Street | Center City Philadelph | Center City Philadelph | 1001( "A 1001( 1001 s  | Center City Philadelph | 1001 Filbert Street in |
| What is the symbol of the Saints from the hea (gold 'fleur - de-lis') | The Trapper | The Trapper | The Trapper | Trapper | The Trapper | The Lilies | The Lilies | The Trapper (Trapper) | Trapper | The Lilies |
