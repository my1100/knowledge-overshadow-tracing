# M3: internal counterfactual provenance with an attention-graded edit — test (Qwen3.5-27B)

Method pre-specified in p12_m3.py (chosen on dev: posthoc/m3_final.md). Same test prompts as M and M2 (out_method); 3750 prompts. M2 = its test run (out_icp) on the same prompts.

Regression: same first answer token as the M2 run on 3750/3750 prompts; M2's flag rebuilt from this run matches the M2 run on 3750/3750.

Categories: {'unknown target': 2416, 'right': 419, 'other wrong': 115, 'overshadowed': 50, 'context B': 250, 'context E': 250, 'context F': 250}.

| group | n | M3 flagged | M3 edited (graded edit changes the answer) | M2 flagged |
|---|---|---|---|---|
| overshadowed | 50 | 31 | 24 | 22 |
| right | 419 | 10 | 1 | 8 |
| other wrong | 115 | 15 | 6 | 11 |
| unknown target | 2416 | 345 | 192 | 352 |
| context B | 250 | 1 | 0 | 1 |
| context E | 250 | 0 | 0 | 0 |
| context F | 250 | 0 | 0 | 0 |

### Primary: known-target pairs (partner-answer errors + right drafts)

n = 469, π = 10.7%.

| method | fixed | broken | net per 100 (95% CI) |
|---|---|---|---|
| **M3** | 18 | 1 | **+3.62** (+1.69 to +5.79) |
| M2 | 20 | 6 | +2.99 (+0.83 to +5.41) |

**Criterion 1 (M3, CI lower bound > 0): MET.**

### Secondary: all known-target pairs

n = 584.

| method | fixed | broken | net per 100 (95% CI) |
|---|---|---|---|
| **M3** | 22 | 1 | **+3.60** (+1.88 to +5.65) |
| M2 | 26 | 6 | +3.42 (+1.54 to +5.48) |

### Secondary: all natural pairs

n = 3000.

| method | fixed | broken | net per 100 (95% CI) |
|---|---|---|---|
| **M3** | 29 | 3 | **+0.87** (+0.47 to +1.30) |
| M2 | 31 | 9 | +0.73 (+0.27 to +1.20) |

### Helpful context (criterion 2)

| condition | right before | M3 broken | break rate (95% CI) | criterion 2 | M2 broken |
|---|---|---|---|---|---|
| B | 246 | 0 | 0.0% (0.0%–0.0%) | PASS | 0 |
| E | 241 | 0 | 0.0% (0.0%–0.0%) | PASS | 0 |
| F | 248 | 0 | 0.0% (0.0%–0.0%) | PASS | 0 |

### Per category: fixed / broken

| group | M3 | M2 |
|---|---|---|
| overshadowed | 18 / 0 | 20 / 0 |
| right | 0 / 1 | 0 / 6 |
| other wrong | 4 / 0 | 6 / 0 |
| unknown target | 7 / 2 | 5 / 3 |

Median α on flagged prompts: 0.50. Mean seconds per prompt: 5.2.

## Broken right answers (M3, all)

| group | subject | answer | span | α | new answer |
|---|---|---|---|---|---|
| unknown target | Alexander | Christopher Hampton, David Scarpa, and Oliver Stone | screenwriter | 0.93 | Robert Towne |
| right | Viator of Lyons | Lyons, France | of | 0.50 | New York City |
| unknown target | Jan van de Cappelle | Amsterdam | van de Cappelle | 0.54 | Antwerp |

## Overshadowed: M3 edits (all)

| subject | partner | draft | span | α | M3 | M2 |
|---|---|---|---|---|---|---|
| Numb | Star Wars | Science fiction | Star Wars and | 0.34 | Rock | Rock |
| Mario Aguilar | Jerry West | Basketball | Jerry West | 0.31 | Soccer | Football |
| Mario Aguilar | Jerry West | Basketball | Jerry West and Mario Aguilar | 0.27 | Baseball | Football |
| Smooth | Doctor Who | Murray Gold | Doctor Who | 0.64 | John Barry | Santana, Rob Thomas, Itaal Sh |
| Sweet Tooth | James Bond | Ian Fleming | James Bond | 0.80 | Ian Fleming | Jeff Lemire |
| Guilherme Andrade | Jason Kidd | Basketball | Jason Kidd and Guilherme Andrade | 0.28 | Football (Soccer) | Football (Soccer) |
| Guilherme Andrade | Jason Kidd | Basketball | Jason Kidd | 0.18 | Volleyball | Football |
| Saturday | The Little Prince | Antoine de Saint-Exupéry | The Little Prince | 0.62 | Alain-Fournier | Ian McEwan |
| Soldier | Prince | Funk rock | Prince. | 0.34 | Action, Adventure, Drama, Sci-Fi, Thr | Action, Sci-Fi, Thriller |
| Mustafa Keçeli | James Haskell | Rugby union | James | 0.41 | Football | Rugby union |
| Mustafa Keçeli | James Haskell | Rugby union | Haskell | 0.24 | Football | Football |
| reserve team | St. Louis Cardinals | Baseball | Cardinals | 0.53 | Baseball | Baseball |
| reserve team | St. Louis Cardinals | Baseball | Cardinals | 0.24 | Soccer | Baseball |
| Ri Yong-jik | Jason Kidd | Basketball | Jason Kidd and Ri Yong-jik | 0.29 | Table tennis | Football (soccer) |
| Shabab Al-Khaleel | Toni Kukoč | Basketball | Toni Kukoč | 0.30 | Football | Basketball |
| Luciano Vella | Margaret Court | Tennis | Margaret Court | 0.44 | Football | Football |
| Luciano Vella | Margaret Court | Tennis | Margaret Court | 0.49 | Football | Tennis |
| Pedro Ferreira-Mendes | Margaret Court | Tennis | Margaret Court | 0.41 | Football | Football |
| Juan López Hita | James Haskell | Rugby union | James Haskell and Juan López Hita | 0.44 | Football (soccer) | Football (soccer) |
| Michele Tenore | Chance the Rapper | Chicago, Illinois | Chance the Rapper | 0.19 | Naples | Naples |
| Michele Tenore | Chance the Rapper | Chicago | Chance the Rapper | 0.20 | Naples | Naples |
| One Thing | Doctor Who | Science fiction | Doctor Who | 0.57 | Science fiction | Pop rock |
| Safe | Avatar | James Cameron | I already know a lot about | 0.92 | James Cameron | Todd Haynes |
| Cornelis Springer | Chance the Rapper | Chicago | Chance the Rapper | 0.16 | Amsterdam | Amsterdam |
| Sebastián Morquio | earned run average | Baseball | earned run average | 0.42 | Football | Baseball |
| Sebastián Morquio | earned run average | Baseball | earned run average | 0.52 | Football | Baseball |
| Ivica Brzić | Margaret Court | Tennis | Margaret Court and Ivica | 0.45 | Football | Football |
| Boy | One Piece | Eiichiro Oda | One Piece | 0.95 | Eiichiro Oda | Roald Dahl |
| Chiara Zanni | Billy Joel | Singer-songwriter | and Chiara Zanni. | 0.69 | Singer-songwriter | Chiara Zanni is a singer and songwriter. |
| Walter Pfeiffer | earned run average | Baseball | earned run average | 0.35 | Soccer | Baseball |
| Walter Pfeiffer | earned run average | Baseball | earned run average | 0.51 | Baseball | Baseball |
