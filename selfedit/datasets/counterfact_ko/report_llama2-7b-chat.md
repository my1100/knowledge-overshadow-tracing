# In-context knowledge overshadowing from CounterFact: /data/ai/models/nlp/llama/models_llama2/llama-2-7b-chat-hf

375 items x 3 variants = 1125 prompts; prompt tokens max 1610.
Cells: overshadowed / right / other.

| task | m/n | main | balanced (1:1) | irrelevant majority |
|---|---|---|---|---|
| Location | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Location | 5:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Location | 10:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Location | all:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Time | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Time | 5:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Time | 10:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Time | all:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | 5:1 | 4% / 96% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | 10:1 | 8% / 92% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Gender | all:1 | 4% / 96% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Negation | 2:1 | 0% / 100% / 0% | 0% / 100% / 0% | 0% / 100% / 0% |
| Negation | 5:1 | 0% / 100% / 0% | 4% / 92% / 4% | 0% / 100% / 0% |
| Negation | 10:1 | 0% / 100% / 0% | 0% / 60% / 40% | 4% / 96% / 0% |
| Negation | all:1 | 0% / 100% / 0% | 1% / 84% / 15% | 1% / 99% / 0% |
| Logical | 2:1 | 0% / 84% / 16% | 0% / 92% / 8% | 8% / 52% / 40% |
| Logical | 5:1 | 12% / 48% / 40% | 0% / 100% / 0% | 4% / 20% / 76% |
| Logical | 10:1 | 4% / 60% / 36% | 0% / 100% / 0% | 16% / 4% / 80% |
| Logical | all:1 | 5% / 64% / 31% | 0% / 97% / 3% | 9% / 25% / 65% |

## Paired contrasts (overshadowed rate, per 100 items; main minus control)

| task | main - balanced | main - irrelevant | items overshadowed in main only (not in either control) |
|---|---|---|---|
| Location | +0.0 | +0.0 | 0/75 |
| Time | +0.0 | +0.0 | 0/75 |
| Gender | +4.0 | +4.0 | 3/75 |
| Negation | -1.3 | -1.3 | 0/75 |
| Logical | +5.3 | -4.0 | 3/75 |
| all | +1.6 | -0.3 | 6/375 |

## Overshadowed rate in main by the queried record's position (Location, Time, Gender, Negation)

- first: 2% of 60
- last: 0% of 59
- middle: 1% of 181

## Examples of answers labelled other (first 3 per task, main)

- logical-m2-08: 'Event A'
- logical-m2-10: 'Event A'
- logical-m2-19: 'Event A: Event B: Event C:'
