# Subject finding by unit (dev traces)

| variant | overshadowed exact / wrong / qword | right exact / wrong / qword | coincidence exact / wrong / qword | B exact / wrong / qword | E exact / wrong / qword | partner top1 / top2 (overshadowed) | off-entity@1 (right) |
|---|---|---|---|---|---|---|---|
| M2 join: M2 token seed | 44% / 13% / 30% | 31% / 12% / 22% | 40% / 5% / 10% | 74% / 4% / 7% | 81% / 2% / 9% | 67% / 80% | 59% |
| M2 join: unit sum(score) | 43% / 15% / 34% | 25% / 31% / 38% | 35% / 10% / 12% | 70% / 16% / 18% | 80% / 10% / 17% | 67% / 80% | 57% |
| M2 join: unit sum(bind) | 38% / 17% / 38% | 34% / 6% / 20% | 42% / 5% / 12% | 59% / 15% / 18% | 74% / 11% / 15% | 66% / 79% | 59% |
| M2 join: unit sum(bind) − max(s2)  | 43% / 15% / 34% | 25% / 31% / 38% | 35% / 10% / 12% | 70% / 16% / 18% | 80% / 10% / 17% | 67% / 80% | 57% |
| piece|p≥.5 join: M2 token seed | 42% / 13% / 28% | 30% / 12% / 22% | 32% / 5% / 10% | 72% / 4% / 7% | 80% / 2% / 9% | 82% / 91% | 46% |
| piece|p≥.5 join: unit sum(score) | 41% / 14% / 30% | 24% / 26% / 35% | 30% / 8% / 10% | 72% / 10% / 13% | 82% / 5% / 13% | 82% / 91% | 51% |
| piece|p≥.5 join: unit sum(bind) | 42% / 7% / 30% | 34% / 2% / 16% | 38% / 0% / 8% | 72% / 13% / 14% | 84% / 5% / 10% | 82% / 92% | 42% |
| piece|p≥.5 join: unit sum(bind) − max(s2)  | 41% / 14% / 30% | 24% / 26% / 35% | 30% / 8% / 10% | 72% / 10% / 13% | 82% / 5% / 13% | 82% / 91% | 51% |
