# Attention-scaling effect vs M2 score (dev)

1114 prompts joined (0 skipped: no trace, token mismatch or no gold subject). |lp(alpha=1) - lp(clean)| max = 0.1703.

## Candidate ranking (gold subject excluded)

| score | top1 P, overshadowed | top2 P, overshadowed | off-entity@1 overshadowed | off-entity@1 right | off-entity@1 coincidence | rel@2 right | ans@2 B | ans@2 E |
|---|---|---|---|---|---|---|---|---|
| M2: s2 share − '?' share | 78% (100) | 90% (100) | 22% (100) | 45% (400) | 42% (40) | 16% (400) | 73% (287) | 80% (287) |
| g0 share − '?' share | 63% (100) | 65% (100) | 37% (100) | 78% (400) | 55% (40) | 54% (400) | 52% (287) | 36% (287) |
| ig share − '?' share | 62% (100) | 84% (100) | 38% (100) | 84% (400) | 80% (40) | 65% (400) | 98% (287) | 95% (287) |
| g0 alone | 59% (100) | 65% (100) | 41% (100) | 83% (400) | 62% (40) | 68% (400) | 40% (287) | 30% (287) |
| ig alone | 48% (100) | 75% (100) | 52% (100) | 88% (400) | 88% (40) | 84% (400) | 95% (287) | 93% (287) |
| g0 share − '?' share, g0 > 0 only | 63% (100) | 65% (100) | 37% (100) | 78% (400) | 55% (40) | 54% (400) | 52% (287) | 36% (287) |

## Subject seed = argmin score (hit = gold subject token)

| score | overshadowed | right | coincidence | B | E |
|---|---|---|---|---|---|
| M2: s2 share − '?' share | 87% (100) | 84% (400) | 92% (40) | 95% (287) | 97% (287) |
| g0 share − '?' share | 60% (100) | 64% (400) | 70% (40) | 66% (287) | 74% (287) |
| ig share − '?' share | 76% (100) | 59% (400) | 62% (40) | 80% (287) | 87% (287) |
| g0 alone | 59% (100) | 47% (400) | 62% (40) | 37% (287) | 34% (287) |
| ig alone | 60% (100) | 29% (400) | 50% (40) | 79% (287) | 75% (287) |
| g0 share − '?' share, g0 > 0 only | 5% (100) | 5% (400) | 5% (40) | 60% (287) | 15% (287) |
