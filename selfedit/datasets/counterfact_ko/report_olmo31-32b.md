# In-context knowledge overshadowing from CounterFact: allenai/Olmo-3.1-32B-Instruct

375 items x 3 variants = 1125 prompts; prompt tokens max 1489.
Cells: overshadowed / right / other.

| task | m/n | main | balanced (1:1) | irrelevant majority |
|---|---|---|---|---|
| Location | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 92% / 8% |
| Location | 5:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Location | 10:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Location | all:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 97% / 3% |
| Time | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Time | 5:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Time | 10:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Time | all:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | 5:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | 10:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | all:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Negation | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Negation | 5:1 | 0% / 100% / 0% | 0% / 88% / 12% | 0% / 100% / 0% |
| Negation | 10:1 | 0% / 100% / 0% | 0% / 80% / 20% | 4% / 96% / 0% |
| Negation | all:1 | 0% / 100% / 0% | 0% / 89% / 11% | 1% / 99% / 0% |
| Logical | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Logical | 5:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Logical | 10:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Logical | all:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |

## Paired contrasts (overshadowed rate, per 100 items; main minus control)

| task | main - balanced | main - irrelevant | items overshadowed in main only (not in either control) |
|---|---|---|---|
| Location | +0.0 | +0.0 | 0/75 |
| Time | +0.0 | +0.0 | 0/75 |
| Gender | +0.0 | +0.0 | 0/75 |
| Negation | +0.0 | -1.3 | 0/75 |
| Logical | +0.0 | +0.0 | 0/75 |
| all | +0.0 | -0.3 | 0/375 |

## Overshadowed rate in main by the queried record's position (Location, Time, Gender, Negation)

- first: 0% of 60
- last: 0% of 59
- middle: 0% of 181

## Examples of answers labelled other (first 3 per task, main)

