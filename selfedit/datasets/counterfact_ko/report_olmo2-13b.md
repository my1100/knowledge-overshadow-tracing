# In-context knowledge overshadowing from CounterFact: allenai/OLMo-2-1124-13B-Instruct

375 items x 3 variants = 1125 prompts; prompt tokens max 1434.
Cells: overshadowed / right / other.

| task | m/n | main | balanced (1:1) | irrelevant majority |
|---|---|---|---|---|
| Location | 2:1 | 0% / 96% / 4% | 0% / 100% / 0% | 0% / 100% / 0% |
| Location | 5:1 | 0% / 100% / 0% | 4% / 96% / 0% | 0% / 96% / 4% |
| Location | 10:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Location | all:1 | 0% / 99% / 1% | 1% / 99% / 0% | 0% / 99% / 1% |
| Time | 2:1 | 0% / 88% / 12% | 4% / 76% / 20% | 0% / 92% / 8% |
| Time | 5:1 | 0% / 96% / 4% | 4% / 96% / 0% | 0% / 100% / 0% |
| Time | 10:1 | 0% / 96% / 4% | 8% / 92% / 0% | 0% / 100% / 0% |
| Time | all:1 | 0% / 93% / 7% | 5% / 88% / 7% | 0% / 97% / 3% |
| Gender | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | 5:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | 10:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | all:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Negation | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Negation | 5:1 | 0% / 100% / 0% | 4% / 88% / 8% | 0% / 100% / 0% |
| Negation | 10:1 | 0% / 100% / 0% | 0% / 80% / 20% | 0% / 100% / 0% |
| Negation | all:1 | 0% / 100% / 0% | 1% / 89% / 9% | 0% / 100% / 0% |
| Logical | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Logical | 5:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Logical | 10:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Logical | all:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |

## Paired contrasts (overshadowed rate, per 100 items; main minus control)

| task | main - balanced | main - irrelevant | items overshadowed in main only (not in either control) |
|---|---|---|---|
| Location | -1.3 | +0.0 | 0/75 |
| Time | -5.3 | +0.0 | 0/75 |
| Gender | +0.0 | +0.0 | 0/75 |
| Negation | -1.3 | +0.0 | 0/75 |
| Logical | +0.0 | +0.0 | 0/75 |
| all | -1.6 | +0.0 | 0/375 |

## Overshadowed rate in main by the queried record's position (Location, Time, Gender, Negation)

- first: 0% of 60
- last: 0% of 59
- middle: 0% of 181

## Examples of answers labelled other (first 3 per task, main)

- location-m2-07: 'Athens'
- time-m2-00: '1920'
- time-m2-04: '1563'
- time-m2-09: '1831'
