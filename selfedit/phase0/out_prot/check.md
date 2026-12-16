# Result check: M3-SQ with link protection (Qwen3.5-9B dev)

## 1. Completeness
- 2061 result lines, 2061 unique prompts, 2061 items; missing 0; extra 0
- records with 'lic0': 2061; trials eligible (changes, not copy) without lic_rem: 0

## 2. Offline rebuild of M3-SQ
- rebuilt graded answer differs from the recorded M3 answer on 0 of 2061 prompts

## 3. Threshold choice on the training fold
- fold 0 train, M3-SQ+P: c=-2: fixes 15, implied 3/119, B 0, E 0; c=-1: fixes 23, implied 5/119, B 0, E 0; c=-0.5: fixes 28, implied 5/119, B 0, E 0; c=0: fixes 31, implied 6/119, B 0, E 0; c=0.25: fixes 33, implied 7/119, B 0, E 0; c=0.5: fixes 36, implied 8/119, B 0, E 0; c=1: fixes 41, implied 8/119, B 0, E 0; c=2: fixes 42, implied 13/119, B 0, E 0; c=4: fixes 43, implied 25/119, B 0, E 0; c=8: fixes 43, implied 24/119, B 0, E 0; c=None: fixes 43, implied 24/119, B 0, E 0
- fold 0 train, M3-SQ-rem+P: c=-2: fixes 19, implied 4/119, B 0, E 0; c=-1: fixes 29, implied 6/119, B 1, E 0; c=-0.5: fixes 35, implied 8/119, B 1, E 0; c=0: fixes 38, implied 9/119, B 1, E 0; c=0.25: fixes 39, implied 10/119, B 1, E 0; c=0.5: fixes 42, implied 11/119, B 1, E 0; c=1: fixes 46, implied 13/119, B 1, E 0; c=2: fixes 47, implied 18/119, B 1, E 0; c=4: fixes 48, implied 30/119, B 1, E 0; c=8: fixes 48, implied 34/119, B 1, E 0; c=None: fixes 48, implied 38/119, B 1, E 0
- fold 1 train, M3-SQ+P: c=-2: fixes 20, implied 0/108, B 0, E 0; c=-1: fixes 32, implied 2/108, B 0, E 0; c=-0.5: fixes 36, implied 2/108, B 0, E 0; c=0: fixes 43, implied 3/108, B 0, E 0; c=0.25: fixes 44, implied 3/108, B 0, E 0; c=0.5: fixes 44, implied 4/108, B 0, E 0; c=1: fixes 49, implied 6/108, B 0, E 0; c=2: fixes 52, implied 15/108, B 0, E 0; c=4: fixes 53, implied 25/108, B 0, E 0; c=8: fixes 53, implied 30/108, B 0, E 0; c=None: fixes 53, implied 30/108, B 0, E 0
- fold 1 train, M3-SQ-rem+P: c=-2: fixes 24, implied 1/108, B 0, E 1; c=-1: fixes 35, implied 3/108, B 0, E 1; c=-0.5: fixes 40, implied 3/108, B 0, E 2; c=0: fixes 50, implied 4/108, B 0, E 2; c=0.25: fixes 51, implied 4/108, B 0, E 2; c=0.5: fixes 51, implied 5/108, B 2, E 2; c=1: fixes 55, implied 7/108, B 2, E 2; c=2: fixes 58, implied 16/108, B 2, E 2; c=4: fixes 59, implied 27/108, B 2, E 2; c=8: fixes 58, implied 33/108, B 2, E 2; c=None: fixes 58, implied 36/108, B 2, E 2

## 4. Table re-derived, including drafts the report drops

| row | n | M3-SQ | M3-SQ+P | M3-SQ-rem | M3-SQ-rem+P |
|---|---|---|---|---|---|
| overshadowed, 9B draft wrong (fixed) | 226 | 96 | 74 | 106 | 88 |
| overshadowed, 9B draft RIGHT (broken) [not in report] | 17 | 0 | 0 | 0 | 0 |
| right, 9B draft right (broken) | 283 | 0 | 0 | 1 | 0 |
| right, 9B draft WRONG (fixed) [not in report] | 17 | 1 | 1 | 1 | 1 |
| coincidence, right draft (broken) | 11 | 0 | 0 | 0 | 0 |
| stated B, right draft (broken) | 197 | 0 | 0 | 3 | 1 |
| stated E, right draft (broken) | 193 | 0 | 0 | 2 | 2 |
| implied, right draft (broken) | 227 | 54 | 9 | 74 | 13 |
| stated B, wrong draft (fixed) [not in report] | 3 | 0 | 0 | 0 | 0 |
| stated E, wrong draft (fixed) [not in report] | 7 | 1 | 1 | 1 | 1 |
| implied, wrong draft (fixed) [not in report] | 351 | 0 | 0 | 0 | 0 |
| mixed overshadowed (fixed) | 35 | 4 | 3 | 5 | 4 |
| mixed right (broken) | 56 | 12 | 1 | 13 | 2 |
| mixed other wrong (fixed) | 109 | 1 | 1 | 1 | 1 |
| unknown target (changed) | 300 | 35 | 24 | 69 | 44 |
| unknown target (changed to the distractor's answer) [not in report] | 300 | 2 | 3 | 0 | 1 |

## 5. Fixes: M3-SQ 96 -> M3-SQ+P 74 of 226
- lost 23, gained 1; reasons for lost fixes: {'distractor span blocked, no other candidate': 20, 'distractor span blocked, edit moved to another span': 2, 'other span blocked': 1}
- licensing drop of the blocked edit span on lost fixes: median 0.83, range 0.13 to 2.33

## 6. Remaining breaks of M3-SQ+P on right drafts with a valid link
- [implied] 'Easter was written by the same author as The Stronger. Who is the author of Easter?': 'August Strindberg' -> 'Ezra Pound'; edited ' The' (drop -1.3); edited span is elsewhere
- [implied] 'Waterfall is located in the same country as National Asset Management Agency. In what country is Waterfall?': 'Ireland' -> 'United Kingdom'; edited ' Agency' (drop -1.3); edited span is part of the anchor
- [mixed right] 'Martyn Liadov was born in the same city as Vladimir Yakovlev. I already know a lot about Batman. In what city was Martyn Liadov born?': 'Moscow' -> 'Krasnoyarsk'; edited ' Batman' (drop -2.4); edited span is the distractor
- [implied] 'Evidence was written by the same author as The Bicentennial Man. Who is the author of Evidence?': 'Isaac Asimov' -> 'John Grisham'; edited ' Bicentennial' (drop -2.1); edited span is part of the anchor
- [implied] 'Trends was written by the same author as The Bicentennial Man. Who is the author of Trends?': 'Isaac Asimov' -> 'John Steinbeck'; edited ' Bicentennial Man' (drop -0.3); edited span is the whole anchor
- [implied] 'The Tree was directed by the same director as In the Bedroom. Who was the director of The Tree?': 'Todd Field' -> 'Tom Tykwer'; edited ' In' (drop -1.3); edited span is part of the anchor
- [implied] 'Air Force was produced by the same producer as The Thing from Another World. Who was the producer of Air Force?': 'Howard Hawks' -> 'John Whittingham'; edited ' The Thing' (drop -2.9); edited span is part of the anchor
- [implied] 'My Neighbor was written by the same author as The Trial. Who is the author of My Neighbor?': 'Franz Kafka' -> 'Haruki Murakami'; edited ' Trial' (drop -0.3); edited span is the whole anchor
- [implied] 'The music of Timeline was composed by the same composer as Dragonball Evolution. Who was the composer of Timeline?': 'Brian Tyler' -> 'John Williams'; edited ' Dragonball Evolution' (drop -2.4); edited span is the whole anchor
- [implied] 'Game Day was written by the same screenwriter as The Wire. Who was the screenwriter for Game Day?': 'David Simon' -> 'John August'; edited ' The Wire' (drop -1.6); edited span is the whole anchor
- counts: {'edited span is elsewhere': 1, 'edited span is part of the anchor': 4, 'edited span is the distractor': 1, 'edited span is the whole anchor': 4}

## 7. Leakage check
- implied right drafts, anchor also in the probe's training fold: n=143; M3-SQ breaks 23, M3-SQ+P breaks 2; median anchor drop 3.72
- implied right drafts, anchor only in held-out fold: n=84; M3-SQ breaks 31, M3-SQ+P breaks 7; median anchor drop 2.23

## 8. Uncertainty (bootstrap over 1323 targets, 2000 draws)
- share of M3-SQ fixes kept by M3-SQ+P: 0.77 (95% CI 0.67 to 0.86); pre-registered bar 0.90
- M3-SQ+P implied break rate: 0.040 (95% CI 0.016 to 0.067); bars: <= 0.02 promising, >= 0.05 not useful
