# M2 dev diagnostics, part 2: subject seed and signal-guided spans

## Subject seed: hit = seed token is in the gold subject

| seed | overshadowed | right | coincidence | context A | context B | context D | context E |
|---|---|---|---|---|---|---|---|
| '?' reads (M2) | 70% | 88% | 95% | 98% | 93% | 98% | 98% |
| '?' share + s2 share | 49% | 77% | 80% | 90% | 32% | 87% | 28% |
| '?' share × s2 share | 45% | 68% | 68% | 84% | 24% | 85% | 27% |
| min('?' share, s2 share) | 26% | 50% | 38% | 65% | 13% | 68% | 15% |

## Subject span growth (seed = argmax ?-share + s2-share)

| rule | exact | cover | purity | mean length |
|---|---|---|---|---|
| lexical (piece or p_next>=0.5) | 30% | 46% | 63% | 2.4 |
| '?' share > mean | 0% | 51% | 30% | 4.5 |
| lexical or '?' share > mean | 0% | 60% | 30% | 7.1 |
| lexical or ('?' share > mean and s2 share > mean) | 9% | 55% | 39% | 4.8 |
| lexical or s2 share > mean | 9% | 56% | 36% | 6.8 |

## Partner span growth (seed = top-scoring non-subject token (score = s2 share − ?-share), overshadowed prompts, scored only when it is a partner token)

| rule | exact | cover | purity | mean length |
|---|---|---|---|---|
| lexical (piece or p_next>=0.5) | 19% | 63% | 100% | 1.8 |
| score > 0 | 3% | 100% | 51% | 6.0 |
| lexical or score > 0 | 3% | 100% | 49% | 6.4 |
| s2 share > mean | 6% | 93% | 63% | 4.2 |
| lexical or s2 share > mean | 9% | 97% | 57% | 5.0 |
| lexical or (score > 0 and s2 share > mean) | 13% | 97% | 65% | 4.4 |
