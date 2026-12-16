# In-context knowledge overshadowing from CounterFact: allenai/Olmo-3-7B-Instruct

375 items x 3 variants = 1125 prompts; prompt tokens max 1466.
Cells: overshadowed / right / other.

| task | m/n | main | balanced (1:1) | irrelevant majority |
|---|---|---|---|---|
| Location | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Location | 5:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Location | 10:1 | 0% / 100% / 0% | 4% / 96% / 0% | 0% / 100% / 0% |
| Location | all:1 | 0% / 100% / 0% | 1% / 99% / 0% | 0% / 100% / 0% |
| Time | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Time | 5:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Time | 10:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Time | all:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | 5:1 | 0% / 100% / 0% | 4% / 96% / 0% | 0% / 100% / 0% |
| Gender | 10:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | all:1 | 0% / 100% / 0% | 1% / 99% / 0% | 0% / 100% / 0% |
| Negation | 2:1 | 0% / 56% / 44% | 4% / 36% / 60% | 28% / 24% / 48% |
| Negation | 5:1 | 0% / 20% / 80% | 0% / 28% / 72% | 0% / 8% / 92% |
| Negation | 10:1 | 0% / 32% / 68% | 0% / 44% / 56% | 0% / 20% / 80% |
| Negation | all:1 | 0% / 36% / 64% | 1% / 36% / 63% | 9% / 17% / 73% |
| Logical | 2:1 | 4% / 96% / 0% | 4% / 92% / 4% | 0% / 100% / 0% |
| Logical | 5:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Logical | 10:1 | 0% / 96% / 4% | 0% / 100% / 0% | 0% / 100% / 0% |
| Logical | all:1 | 1% / 97% / 1% | 1% / 97% / 1% | 0% / 100% / 0% |

## Paired contrasts (overshadowed rate, per 100 items; main minus control)

| task | main - balanced | main - irrelevant | items overshadowed in main only (not in either control) |
|---|---|---|---|
| Location | -1.3 | +0.0 | 0/75 |
| Time | +0.0 | +0.0 | 0/75 |
| Gender | -1.3 | +0.0 | 0/75 |
| Negation | -1.3 | -9.3 | 0/75 |
| Logical | +0.0 | +1.3 | 0/75 |
| all | -0.8 | -1.6 | 0/375 |

## Overshadowed rate in main by the queried record's position (Location, Time, Gender, Negation)

- first: 0% of 60
- last: 0% of 59
- middle: 0% of 181

## Examples of answers labelled other (first 3 per task, main)

- negation-m2-00: '1'
- negation-m2-01: '2'
- negation-m2-05: '2'
- logical-m10-24: 'Event B'
