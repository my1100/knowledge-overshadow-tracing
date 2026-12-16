items 254 (right 126, wrong 128); routes 48 (47 edit arms, all label-free)

## 1. Each route as a stand-alone answerer and as a proposal generator

'changes' = answer differs from the draft (not in agreement with it). fixable = wrong items where the route's answer is right; exposed = right items where the route's answer differs and is wrong.

| route | answers right /254 | changes on right | exposed (right -> wrong) | changes on wrong | fixable (wrong -> right) | precision of a change |
|---|---|---|---|---|---|---|
| decomposition (a_dec) | 102 | 29 | 21 | 66 | 31 | 31/52 = 0.60 |
| judge2 | ungated | 44 | 61 | 46 | 82 | 23 | 23/69 = 0.33 |
| judge2 | hop judge, both gated | 46 | 40 | 26 | 54 | 21 | 21/47 = 0.45 |
| global | o2 l0.3 attn | 72 | 86 | 68 | 82 | 17 | 17/85 = 0.20 |
| global | o3 t1 attn | 102 | 43 | 33 | 39 | 10 | 10/43 = 0.23 |
| o2heads | o2 l0.3 | 64 heads | 93 | 65 | 48 | 74 | 17 | 17/65 = 0.26 |
| outlier | hard z3.5 | 109 | 36 | 27 | 40 | 11 | 11/38 = 0.29 |
| qboost | question x3 | 99 | 53 | 38 | 65 | 16 | 16/54 = 0.30 |
| judge | context judge, both gated | 117 | 21 | 17 | 24 | 9 | 9/26 = 0.35 |
| draft | 126 | | | | | |

## 2. Oracle arbiter ceiling by pool (pick the right candidate whenever the pool holds one)

| pool | wrong items with a right candidate | right items with a wrong alternative (exposure) | break-even arbiter accuracy B/(F+B) | net at accuracy 0.7 / 0.8 / 0.9 |
|---|---|---|---|---|
| draft + decomposition | 31 | 21 | 0.40 | +15.4 / +20.6 / +25.8 |
| draft + ungated power edit | 23 | 46 | 0.67 | +2.3 / +9.2 / +16.1 |
| draft + decomposition + ungated power edit | 43 | 57 | 0.57 | +13.0 / +23.0 / +33.0 |
| draft + all stored edit arms | 60 | 105 | 0.64 | +10.5 / +27.0 / +43.5 |
| draft + decomposition + all stored edit arms | 69 | 107 | 0.61 | +16.2 / +33.8 / +51.4 |

(net at accuracy p = F*p - B*(1-p): one decisive pair per item, same accuracy on both kinds; a crude guide, not a prediction.)

By cause, wrong items with a right candidate:
| cause | n | decomposition | ungated power edit | either | any stored route |
|---|---|---|---|---|---|
| other | 44 | 10 | 8 | 15 | 32 |
| cannot use the evidence | 38 | 4 | 4 | 7 | 11 |
| stopped short | 34 | 12 | 7 | 15 | 17 |
| overshadowing (confirmed or K5 stands) | 11 | 5 | 4 | 6 | 9 |
| perturbation | 1 | 0 | 0 | 0 | 0 |

## 3. Draft vs decomposition answer, by form of the decomposition answer

| a_dec form | right items | of which a_dec right | wrong items | of which a_dec right |
|---|---|---|---|---|
| agrees with draft | 63 | 63 | 19 | 6 |
| differs: long sentence (>8 words) | 12 | 6 | 11 | 5 |
| differs: refusal / not specified | 7 | 1 | 17 | 0 |
| differs: short answer | 10 | 1 | 38 | 20 |
| missing, hit 256 tokens | 34 | 0 | 43 | 0 |

disagreement set 95: decisive pairs = 25 (draft wrong, a_dec right) + 21 (draft right, a_dec wrong); neither right 41; both right 8

## 4. Consensus as the arbiter: switch to a_dec only when independent edit arms reach the same answer

votes = number of the label-free stored edit arms whose answer agrees with a_dec (a_dec differs from the draft).

| rule | switches on right | broken | switches on wrong | fixed | net |
|---|---|---|---|---|---|
| always switch to a_dec when it differs | 29 | 21 | 66 | 25 | +4 |
| ... when a_dec is a short answer (no refusal, <= 8 words) | 10 | 9 | 38 | 20 | +11 |
| a_dec confirmed by >= 1 edit arms | 11 | 8 | 25 | 15 | +7 |
| a_dec confirmed by >= 2 edit arms | 11 | 8 | 23 | 15 | +7 |
| a_dec confirmed by >= 3 edit arms | 11 | 8 | 21 | 13 | +5 |
| a_dec confirmed by >= 5 edit arms | 8 | 7 | 15 | 10 | +3 |
| a_dec confirmed by >= 8 edit arms | 6 | 5 | 13 | 9 | +4 |
| a_dec confirmed by arms from >= 2 run families | 11 | 8 | 19 | 13 | +5 |
| a_dec confirmed by arms from >= 3 run families | 5 | 4 | 13 | 8 | +4 |
| a_dec confirmed by the ungated power edit | 3 | 3 | 9 | 6 | +3 |

Without decomposition: switch to the plurality answer of the edit arms when it differs from the draft
| rule | switches on right | broken | switches on wrong | fixed | net |
|---|---|---|---|---|---|
| top alternative has >= 5 arms and more arms than the draft | 31 | 23 | 36 | 9 | -14 |
| top alternative has >= 10 arms and more arms than the draft | 30 | 23 | 33 | 8 | -15 |
| top alternative has >= 15 arms and more arms than the draft | 25 | 19 | 25 | 7 | -12 |
| top alternative has >= 20 arms and more arms than the draft | 19 | 14 | 19 | 6 | -8 |

## 5. Stored label-free signals as arbiters on the decisive draft-vs-a_dec pairs

decisive pairs: 25 where a_dec is right and the draft wrong, 21 where the draft is right and a_dec wrong. An arbiter scores 'prefer a_dec'; 2AFC-style accuracy = AUC of that score (a_dec-right pairs above draft-right pairs).

| signal (higher = prefer a_dec) | AUC on decisive pairs | 95% interval |
|---|---|---|
| minus draft log p (less confident draft -> prefer a_dec) | 0.411 | 0.238 to 0.579 |
| minus question coverage q_min of the draft | 0.657 | 0.491 to 0.813 |
| a_dec string occurs in a document, draft string does not | 0.793 | 0.662 to 0.904 |
| judge score of best paragraph holding a_dec minus that of the draft | 0.728 | 0.575 to 0.869 |
| draft appears inside the model's own decomposition steps (as an intermediate) | 0.537 | 0.406 to 0.665 |
| number of edit arms agreeing with a_dec minus number agreeing with the draft | 0.473 | 0.313 to 0.640 |
| number of edit arms agreeing with a_dec | 0.592 | 0.429 to 0.743 |

## 6. The in-context paragraph judge as an evidence selector (for a pruned-context rerun)

gold supporting paragraphs only (stored evidence-only rerun, an oracle): right on 115/126 right items and 68/128 wrong items -> 68 fixed, 11 broken

| keep top-k by judge score | all supporting kept: right items | wrong items | mean supporting recall | wrong items with all supporting kept AND evidence-only rerun right |
|---|---|---|---|---|
| 2 | 33/126 | 22/128 | 0.55 | 7 |
| 3 | 53/126 | 39/128 | 0.68 | 18 |
| 4 | 67/126 | 54/128 | 0.77 | 26 |
| 5 | 79/126 | 69/128 | 0.82 | 33 |
| 6 | 87/126 | 79/128 | 0.86 | 38 |
| 8 | 104/126 | 95/128 | 0.92 | 46 |
| 10 | 111/126 | 103/128 | 0.94 | 53 |

| keep paragraphs with judge >= t | mean kept | all supporting kept: right items | wrong items | wrong items with all supporting kept AND evidence-only right |
|---|---|---|---|---|
| 0.5 | 3.3 | 57/126 | 36/128 | 15 |
| 0.3 | 5.6 | 82/126 | 63/128 | 27 |
| 0.2 | 8.2 | 101/126 | 81/128 | 38 |
| 0.1 | 11.8 | 116/126 | 102/128 | 52 |
| 0.05 | 15.1 | 124/126 | 114/128 | 58 |

supporting paragraphs per item: 2: 135, 3: 83, 4: 36
