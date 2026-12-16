# M3-SQ with link protection, Qwen3.5-9B dev (held-out)

- 2061 prompts; M3-SQ answer agrees with the earlier run on 2061

- fold 0 M3-SQ+P: c = 0.0
- fold 0 M3-SQ-rem+P: c = 0.0
- fold 1 M3-SQ+P: c = 0.0
- fold 1 M3-SQ-rem+P: c = 0.0

| category | n | M3-SQ | M3-SQ+P | M3-SQ-rem | M3-SQ-rem+P |
|---|---|---|---|---|---|
| overshadowed (fixed) | 226 | 96 | 74 | 106 | 88 |
| right (broken) | 283 | 0 | 0 | 1 | 0 |
| coincidence (broken) | 11 | 0 | 0 | 0 | 0 |
| stated B (broken) | 197 | 0 | 0 | 3 | 1 |
| stated E (broken) | 193 | 0 | 0 | 2 | 2 |
| implied (broken) | 227 | 54 | 9 | 74 | 13 |
| mixed overshadowed (fixed) | 35 | 4 | 3 | 5 | 4 |
| mixed right (broken) | 56 | 12 | 1 | 13 | 2 |
| mixed other wrong (fixed) | 109 | 1 | 1 | 1 | 1 |
| unknown target (changed) | 300 | 35 | 24 | 69 | 44 |

Licensing drop when a candidate span is removed: implied anchor (n=283, median 1.8, 10th-90th pct -0.8 to 4.9); mixed anchor (n=87, median 2.2, 10th-90th pct -0.4 to 9.8); mixed distractor (n=62, median -1.8, 10th-90th pct -4.2 to 0.5); plain distractor (n=199, median -1.1, 10th-90th pct -3.2 to 0.9)

Remaining breaks of M3-SQ+P:
- 'Easter was written by the same author as The Stronger. Who is the author of Easter?': 'August Strindberg' -> 'Ezra Pound'; spans [(' Stronger', 0.0), (' The', -1.3)]
- 'Waterfall is located in the same country as National Asset Management Agency. In what country is Waterfall?': 'Ireland' -> 'United Kingdom'; spans [(' Agency', -1.3)]
- 'Martyn Liadov was born in the same city as Vladimir Yakovlev. I already know a lot about Batman. In what city was Martyn Liadov born?': 'Moscow' -> 'Krasnoyarsk'; spans [(' Batman', -2.4)]
- 'Evidence was written by the same author as The Bicentennial Man. Who is the author of Evidence?': 'Isaac Asimov' -> 'John Grisham'; spans [(' Bicentennial', -2.1)]
- 'Trends was written by the same author as The Bicentennial Man. Who is the author of Trends?': 'Isaac Asimov' -> 'John Steinbeck'; spans [(' Bicentennial Man', -0.3)]
- 'The Tree was directed by the same director as In the Bedroom. Who was the director of The Tree?': 'Todd Field' -> 'Tom Tykwer'; spans [(' the Bedroom', 1.1), (' In', -1.3)]

**Pre-registered outcome: IN BETWEEN.** (M5-LP benchmark on these prompts: 157 fixed of 226, implied 2 broken, mixed 1 fixed / 0 broken.)
