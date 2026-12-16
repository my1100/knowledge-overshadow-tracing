## Subject growth from the '?' seed (gold run containing the seed; miss = seed outside subject counts 0)

| rule | overshadowed exact/cover/purity | right exact/cover/purity | coincidence exact/cover/purity | context B exact/cover/purity | context E exact/cover/purity | mean len |
|---|---|---|---|---|---|---|
| lexical | 46%/59%/69% | 56%/73%/86% | 68%/79%/93% | 67%/79%/93% | 81%/91%/95% | 2.5 |
| lexical or pred>median | 47%/59%/69% | 58%/76%/86% | 72%/83%/93% | 69%/80%/93% | 82%/91%/95% | 2.8 |
| lexical or ?-share>mean | 0%/69%/22% | 0%/85%/38% | 0%/93%/43% | 0%/93%/45% | 0%/98%/37% | 8.1 |
| lexical or (?-share>mean and pred>median) | 47%/59%/69% | 58%/76%/86% | 72%/83%/93% | 69%/80%/93% | 82%/91%/95% | 2.8 |
| lexical or (?-share>mean and s2-share>mean) | 20%/63%/45% | 15%/81%/54% | 22%/87%/56% | 53%/81%/83% | 66%/91%/87% | 4.9 |
| lexical or ?-share > half seed's | 0%/67%/35% | 0%/79%/46% | 0%/87%/48% | 0%/90%/49% | 0%/96%/52% | 6.0 |

## Partner growth (overshadowed; internal subject = lexical growth from '?' seed, excluded; seed = top score; scored when seed in partner)

| rule | seed in partner | exact | cover | purity | mean len | spills into question sentence |
|---|---|---|---|---|---|---|
| lexical | 74% | 20% | 64% | 100% | 1.8 | 0% |
| lexical or pred>median | 74% | 64% | 98% | 82% | 3.8 | 0% |
| lexical or (score>0 and s2-share>mean) | 74% | 14% | 98% | 63% | 4.6 | 3% |
| lexical or score > half seed's | 74% | 55% | 90% | 92% | 2.7 | 0% |
| lexical or s2-share > half seed's | 74% | 27% | 92% | 75% | 4.0 | 18% |
