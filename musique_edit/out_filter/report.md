# Entity-filtered amplification and a self-check (OLMo-3.1-32B-Instruct, MuSiQue dev, wrong answers)

Pre-registration: PREREG_MUSIQUE.md, "Entity-filtered amplification and a self-check". Items 128 of 128 wrong. Plain = baseline on 123. All arms at 64 heads. Numbers only.

Reproduction: additive (rerun) = combo run's outlier | 64 heads | additive on 128/128.

Entity available on 121 items. Amplified clauses: 235 unfiltered, 68 kept by the filter; in a supporting paragraph 42% unfiltered, 75% kept, 28% dropped. Prompts with an amplified clause: 85 unfiltered, 42 filtered.

| arm | fixed | changed, still wrong | unchanged | precision | margin change (95% CI) | prompts edited | gained / lost vs additive (rerun) | gained / lost vs current arm (23) |
|---|---|---|---|---|---|---|---|---|
| additive (rerun) | 22 | 46 | 60 | 32% | +2.13 (+1.55 to +2.80) | 96 | 0 / 0 | 5 / 6 |
| additive, filtered | 17 | 38 | 73 | 31% | +1.94 (+1.36 to +2.62) | 82 | 1 / 6 | 4 / 10 |
| power, filtered | 17 | 47 | 64 | 27% | +3.84 (+2.52 to +5.39) | 82 | 4 / 9 | 1 / 7 |
| additive, filtered + self-check | 9 | 10 | 109 | 47% | +0.45 (+0.13 to +0.89) | 82 | 1 / 14 | 3 / 17 |

## Self-check on changed answers (accepted = edited answer chosen in both orders)

| arm checked | changed vs plain | accepted, right | accepted, wrong | rejected, right | rejected, wrong | both orders consistent | unparseable replies |
|---|---|---|---|---|---|---|---|
| additive (rerun) (diagnostic) | 66 | 9 | 14 | 12 | 31 | 46 | 0 |
| additive, filtered (pre-registered) | 55 | 8 | 8 | 8 | 31 | 34 | 0 |
| power, filtered (diagnostic) | 66 | 7 | 16 | 10 | 33 | 44 | 0 |

## Fixed by cause label

| arm | confirmed overshadowing (5) | other overshadowing (K5 stands) (6) | stopped short (34) | cannot use the evidence (38) | other (44) | perturbation (1) |
|---|---|---|---|---|---|---|
| additive (rerun) | 2 | 1 | 5 | 3 | 11 | 0 |
| additive, filtered | 3 | 1 | 3 | 2 | 8 | 0 |
| power, filtered | 3 | 1 | 5 | 3 | 5 | 0 |
| additive, filtered + self-check | 3 | 1 | 0 | 0 | 5 | 0 |

## The 5 confirmed overshadowing cases

| question | entity | additive (rerun) | additive, filtered | power, filtered | additive, filtered + self-check |
|---|---|---|---|---|---|
| When did the place where the author of Prince (gold '11 February 1929') | 'John XXIII' | 1929 ✓ | 1929 ✓ | 1929 ✓ | 1929 ✓ |
| Where does the river by the city sharing a bo (gold 'the Mississippi Ri') | 'Mississippi River' | Gulf of Mexico | Mississippi River ✓ | Mississippi River ✓ | Mississippi River ✓ |
| Which competition did the performer of Cadore (gold 'Eurovision Song Co') | 'Sergio Dalma' | Eurovision Song Contes ✓ | Eurovision Song Contes ✓ | Eurovision Song Contes ✓ | Eurovision Song Contes ✓ |
| Where do greyhound buses leave from in the ci (gold 'Toronto Coach Term') | 'Toronto' | 1001 Filbert Street | 1001 Filbert Street | 1001 Filbert Street | Philadelphia Greyhound |
| What is the symbol of the Saints from the hea (gold 'fleur - de-lis') | 'Ten High' | The Trapper | Trapper | Trapper | Trapper |
