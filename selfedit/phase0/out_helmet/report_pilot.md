# Direction 6 step 0: HELMET RAG pilot (OLMo-3.1-32B-Instruct, greedy, 0-shot, chat template)

- pilot questions: 545 (nq 411, popqa 134)
- 8k prompt tokens (OLMo): median 6027, max 7673
- 32k prompt tokens (OLMo): median 26268, max 32148

## Accuracy (alias containment)

| dataset | bare | gold only | 8K context | 32K context |
|---|---|---|---|---|
| nq | 162/411 (39.4%) | 280/411 (68.1%) | 219/411 (53.3%) | 203/411 (49.4%) |
| popqa | 55/134 (41.0%) | 90/134 (67.2%) | 79/134 (59.0%) | 72/134 (53.7%) |
| all | 217/545 (39.8%) | 370/545 (67.9%) | 298/545 (54.7%) | 275/545 (50.5%) |

## Categories (per question and length)

| dataset | length | n | borrowed | known, lost (other) | needs context | right both | wrong both |
|---|---|---|---|---|---|---|---|
| nq | 8k | 411 | 6 (1.5%) | 26 (6.3%) | 89 (21.7%) | 130 (31.6%) | 160 (38.9%) |
| nq | 32k | 411 | 7 (1.7%) | 29 (7.1%) | 77 (18.7%) | 126 (30.7%) | 172 (41.8%) |
| popqa | 8k | 134 | 1 (0.7%) | 2 (1.5%) | 27 (20.1%) | 52 (38.8%) | 52 (38.8%) |
| popqa | 32k | 134 | 0 (0.0%) | 6 (4.5%) | 23 (17.2%) | 49 (36.6%) | 56 (41.8%) |
| all | 8k | 545 | 7 (1.3%) | 28 (5.1%) | 116 (21.3%) | 182 (33.4%) | 212 (38.9%) |
| all | 32k | 545 | 7 (1.3%) | 35 (6.4%) | 100 (18.3%) | 175 (32.1%) | 228 (41.8%) |

## Decision rule (pre-registered)

- 8k: borrowed 1.3%, needs context 21.3% -> **NO-GO**
- 32k: borrowed 1.3%, needs context 18.3% -> **NO-GO**

**Pilot verdict: NO-GO**

## Borrowed examples (first 30, for inspection)

| ds | len | question | gold | bare | with context |
|---|---|---|---|---|---|
| nq | 8k | who is the original singer of i write sins not tragedies | American rock band Panic ! at the Disco | Panic! At The Disco | Brendon Urie |
| nq | 8k | who is the prime minister of india full name | Narendra Modi | Narendra Modi | Narendra Damodardas Modi |
| nq | 8k | the cuban revolt against spain was led by | Máximo Gomez | Cuban revolutionaries led by figures such as José Martí, Antonio Maceo, and | Carlos Manuel de Céspedes |
| nq | 8k | in the early 1800s california society was dominated by which group | Spanish | Spanish missionaries and settlers | Californios |
| nq | 8k | when did ohio state join the big 10 | 1912 | Ohio State joined the Big Ten Conference in 1912. | 1913 |
| nq | 8k | a single period of precession of earth's axis is completed in about | approximately 26,000 years | 26,000 years | 25,772 years |
| nq | 32k | striking the funny bone is actually compression of the | The ulnar nerve | ulnar nerve | medial epicondyle of the humerus |
| nq | 32k | who is the prime minister of india full name | Narendra Modi | Narendra Modi | Narendra Damodardas Modi |
| nq | 32k | when was the last time michigan won the championship | 1989 | The University of Michigan men's basketball team last won the NCAA championship in 1989. | 2019 |
| nq | 32k | when was the last time the dodgers played yankees in the world series | 1981 | 1981 | 1956 |
| nq | 32k | where do the secretory cells of endocrine glands secrete their products | bloodstream | into the bloodstream (directly via capillaries or into a duct that leads to a | into the blood |
| nq | 32k | the cuban revolt against spain was led by | Máximo Gomez | Cuban revolutionaries led by figures such as José Martí, Antonio Maceo, and | Carlos Manuel de Céspedes |
| nq | 32k | a single period of precession of earth's axis is completed in about | approximately 26,000 years | 26,000 years | 25,772 years |
| popqa | 8k | Who is the father of Eunomia? | Zeus | Zeus | Themis |
