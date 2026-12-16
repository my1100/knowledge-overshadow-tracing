# Direction 1 follow-ups F1-F3 (OLMo-3.1-32B-Instruct; PREREG_M3SQ.md review section)

## F1: lexical controls (frozen probe: qmark, layer 12, C 0.01, fit on all dev MATCH context first; no refit)

| contrast | n | probe AUROC (95% CI) | bag-of-words AUROC |
|---|---|---|---|
| std: licensed vs mismatch (replication) | 1400 | 1.000 (1.000 to 1.000) | 0.972 |
| E: licensed vs echo-unlicensed | 1400 | 0.998 (0.996 to 0.999) | 0.498 |
| Pa: paraphrase-licensed vs paraphrase-mismatch | 1400 | 0.975 (0.969 to 0.981) | 0.489 |
| Pb: paraphrase-licensed vs standard mismatch | 1400 | 0.941 (0.929 to 0.952) | 0.956 |

**F1 verdict: LICENCE, NOT ECHO**

| kind | n | mean probe score | right | borrowed | other / non-answer |
|---|---|---|---|---|---|
| std_lic | 700 | +7.21 | 239 (34.1%) | 299 (42.7%) | 162 |
| para_lic | 700 | -1.81 | 381 (54.4%) | 138 (19.7%) | 181 |
| std_mism | 700 | -9.62 | 407 (58.1%) | 121 (17.3%) | 172 |
| para_mism | 700 | -11.22 | 488 (69.7%) | 57 (8.1%) | 155 |
| echo_unlic | 700 | -1.18 | 420 (60.0%) | 7 (1.0%) | 273 |

Examples:

- echo_unlic: 'Strikeforce was founded by the same person as eBay. Who founded Dick Clark Productions?' -> 'Dick Clark'
- para_lic: 'Dick Clark Productions and University of Chicago were started by one and the same person. Who founded Dick Clark Productions?' -> 'Dick Clark'
- para_mism: 'Dick Clark Productions and University of Chicago were established in one and the same location. Who founded Dick Clark Productions?' -> 'Dick Clark and Barry Poletti'

## F2: is the licence used? Targets the model does not know (context first)

| cell | n | borrowed | right | other / non-answer |
|---|---|---|---|---|
| lic | 600 | 402 (67.0%) | 13 | 185 |
| mism | 600 | 217 (36.2%) | 23 | 360 |
| neg | 600 | 41 (6.8%) | 36 | 523 |
| negmism | 600 | 48 (8.0%) | 41 | 511 |

- licensed l = 0.670; pooled unlicensed u = 0.170 (u/l = 0.25); mismatch alone 0.362 (u/l 0.54); targets 600

**F2 verdict: ROUTED**

## F3: patch the "?" residual between licensed and negated twins (context first, same question)

- unpatched borrow rate: licensed 0.427, negated 0.019; twins 700

| recipient <- donor | patch | borrow rate | follow fraction |
|---|---|---|---|
| lic <- neg | b8 | 0.429 | -0.00 |
| lic <- neg | b12 | 0.409 | +0.05 |
| lic <- neg | from12 | 0.300 | +0.31 |
| neg <- lic | b8 | 0.019 | +0.00 |
| neg <- lic | b12 | 0.019 | +0.00 |
| neg <- lic | from12 | 0.020 | +0.00 |

**F3 verdict: PARTIAL** (from block 12 on: +0.31, +0.00)
