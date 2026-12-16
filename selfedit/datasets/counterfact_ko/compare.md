# CounterFact in-context overshadowing: models compared

Overshadowed rate (%), main / balanced / irrelevant; right rate in main in brackets.

| task | m/n | Olmo-3.1-32B-Instruct | Olmo-3-7B-Instruct | OLMo-2-1124-13B-Instruct | llama-2-7b-chat-hf |
|---|---|---|---|---|---|
| Location | 2:1 | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) | 0 / 0 / 0 (96) | 0 / 0 / 0 (100) |
| Location | 5:1 | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) | 0 / 4 / 0 (100) | 0 / 0 / 0 (100) |
| Location | 10:1 | 0 / 0 / 0 (100) | 12 / 0 / 4 (88) | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) |
| Time | 2:1 | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) | 0 / 4 / 0 (88) | 0 / 0 / 0 (100) |
| Time | 5:1 | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) | 0 / 4 / 0 (96) | 0 / 0 / 0 (100) |
| Time | 10:1 | 0 / 0 / 0 (100) | 4 / 0 / 0 (96) | 0 / 8 / 0 (96) | 0 / 0 / 0 (100) |
| Gender | 2:1 | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) |
| Gender | 5:1 | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) | 4 / 0 / 0 (96) |
| Gender | 10:1 | 0 / 0 / 0 (100) | 4 / 0 / 0 (96) | 0 / 0 / 0 (100) | 8 / 0 / 0 (92) |
| Negation | 2:1 | 0 / 0 / 0 (100) | 0 / 0 / 8 (84) | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) |
| Negation | 5:1 | 0 / 0 / 0 (100) | 0 / 0 / 0 (52) | 0 / 4 / 0 (100) | 0 / 4 / 0 (100) |
| Negation | 10:1 | 0 / 0 / 4 (100) | 0 / 0 / 0 (40) | 0 / 0 / 0 (100) | 0 / 0 / 4 (100) |
| Logical | 2:1 | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) | 0 / 0 / 8 (84) |
| Logical | 5:1 | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) | 12 / 0 / 4 (48) |
| Logical | 10:1 | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) | 0 / 0 / 0 (100) | 4 / 0 / 16 (60) |

Paired, all 375 items: main minus balanced / main minus irrelevant (overshadowed, per 100); items overshadowed in main only.

- allenai/Olmo-3.1-32B-Instruct: +0.0 / -0.3; 0/375
- allenai/Olmo-3-7B-Instruct: +1.3 / +0.5; 5/375
- allenai/OLMo-2-1124-13B-Instruct: -1.6 / +0.0; 0/375
- /data/ai/models/nlp/llama/models_llama2/llama-2-7b-chat-hf: +1.6 / -0.3; 6/375
