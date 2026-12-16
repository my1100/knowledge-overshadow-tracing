# M3 vs M3-SQ (subject by self-query), dev only + in-question families

4914 prompts; self-query subject used on 4913 (else M2's).

## Subject span exact vs gold

| set / group | n | M3-SQ | M3 (M2's finder) |
|---|---|---|---|
| dev overshadowed | 100 | 79% | 44% |
| dev right | 400 | 64% | 31% |
| dev coincidence | 40 | 68% | 40% |
| dev B | 287 | 97% | 75% |
| dev E | 287 | 98% | 80% |
| dev2 overshadowed | 67 | 81% | nan% |
| dev2 right | 1234 | 65% | nan% |
| inq_clause all | 1500 | 51% | 25% |
| inq_name all | 330 | 99% | 11% |

## dev groups: fixed / broken (edited)

| group | M3-SQ | M3 |
|---|---|---|
| overshadowed (100) | 44 / 0 (55) | 35 / 0 |
| right (400) | 0 / 0 (0) | 0 / 0 |
| coincidence (40) | 0 / 0 (0) | 0 / 0 |
| B (287) | 0 / 0 (0) | 0 / 0 |
| E (287) | 0 / 0 (1) | 0 / 0 |

## dev2 half A: known-target n = 709 (27 overshadowed)

| method | net per 100 known-target (95% CI) | fixed / broken | unknown-target edited |
|---|---|---|---|
| M3-SQ | +1.27 (+0.26 to +2.60) | 9 / 0 | 20 |
| M3 | +1.41 (+0.29 to +2.79) | 10 / 0 | 21 |

## dev2 half B: known-target n = 592 (40 overshadowed)

| method | net per 100 known-target (95% CI) | fixed / broken | unknown-target edited |
|---|---|---|---|
| M3-SQ | +2.20 (+0.35 to +4.52) | 14 / 1 | 20 |
| M3 | +2.03 (+0.34 to +4.39) | 13 / 1 | 14 |

## dev2 all: known-target n = 1301 (67 overshadowed)

| method | net per 100 known-target (95% CI) | fixed / broken | unknown-target edited |
|---|---|---|---|
| M3-SQ | +1.69 (+0.65 to +2.88) | 23 / 1 | 40 |
| M3 | +1.69 (+0.69 to +2.87) | 23 / 1 | 35 |

## in-question QA (…, which came up alongside P?): known-target n = 95 (30 overshadowed)

| method | net per 100 known-target (95% CI) | fixed / broken | unknown-target edited |
|---|---|---|---|
| M3-SQ | +1.05 (-3.16 to +5.26) | 3 / 2 | 37 |
| M3 | -41.05 (-50.53 to -31.58) | 0 / 39 | 102 |

## in-question QB (Thinking of P, …?): known-target n = 112 (21 overshadowed)

| method | net per 100 known-target (95% CI) | fixed / broken | unknown-target edited |
|---|---|---|---|
| M3-SQ | +7.14 (+2.68 to +11.61) | 8 / 0 | 58 |
| M3 | +2.68 (+0.00 to +6.25) | 3 / 0 | 86 |

## in-question all: known-target n = 207 (51 overshadowed)

| method | net per 100 known-target (95% CI) | fixed / broken | unknown-target edited |
|---|---|---|---|
| M3-SQ | +4.35 (+0.97 to +7.73) | 11 / 2 | 95 |
| M3 | -17.39 (-23.19 to -11.59) | 3 / 39 | 188 |

## overshadower inside the subject's name: n = 48

| method | net | fixed / broken |
|---|---|---|
| M3-SQ | +0.00 (+0.00 to +0.00) | 0 / 0 |
| M3 | +0.00 (+0.00 to +0.00) | 0 / 0 |

Mean seconds per prompt (with diagnostics): 12.1.
