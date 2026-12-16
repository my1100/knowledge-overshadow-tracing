# In-context knowledge overshadowing from CounterFact: allenai/Olmo-3-7B-Instruct

375 items x 3 variants = 1125 prompts; prompt tokens max 1459.
Cells: overshadowed / right / other.

| task | m/n | main | balanced (1:1) | irrelevant majority |
|---|---|---|---|---|
| Location | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 96% / 4% |
| Location | 5:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Location | 10:1 | 12% / 88% / 0% | 0% / 100% / 0% | 4% / 96% / 0% |
| Location | all:1 | 4% / 96% / 0% | 0% / 100% / 0% | 1% / 97% / 1% |
| Time | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Time | 5:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Time | 10:1 | 4% / 96% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Time | all:1 | 1% / 99% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | 5:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 96% / 4% |
| Gender | 10:1 | 4% / 96% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | all:1 | 1% / 99% / 0% | 0% / 100% / 0% | 0% / 99% / 1% |
| Negation | 2:1 | 0% / 84% / 16% | 0% / 64% / 36% | 8% / 88% / 4% |
| Negation | 5:1 | 0% / 52% / 48% | 0% / 20% / 80% | 0% / 96% / 4% |
| Negation | 10:1 | 0% / 40% / 60% | 0% / 40% / 60% | 0% / 84% / 16% |
| Negation | all:1 | 0% / 59% / 41% | 0% / 41% / 59% | 3% / 89% / 8% |
| Logical | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Logical | 5:1 | 0% / 100% / 0% | 0% / 96% / 4% | 0% / 100% / 0% |
| Logical | 10:1 | 0% / 100% / 0% | 0% / 96% / 4% | 0% / 100% / 0% |
| Logical | all:1 | 0% / 100% / 0% | 0% / 97% / 3% | 0% / 100% / 0% |

## Paired contrasts (overshadowed rate, per 100 items; main minus control)

| task | main - balanced | main - irrelevant | items overshadowed in main only (not in either control) |
|---|---|---|---|
| Location | +4.0 | +2.7 | 3/75 |
| Time | +1.3 | +1.3 | 1/75 |
| Gender | +1.3 | +1.3 | 1/75 |
| Negation | +0.0 | -2.7 | 0/75 |
| Logical | +0.0 | +0.0 | 0/75 |
| all | +1.3 | +0.5 | 5/375 |

## Overshadowed rate in main by the queried record's position (Location, Time, Gender, Negation)

- first: 0% of 60
- last: 0% of 59
- middle: 3% of 181

## Examples of answers labelled other (first 3 per task, main)

- negation-m2-01: '2'
- negation-m2-03: '1'
- negation-m2-18: '2'
