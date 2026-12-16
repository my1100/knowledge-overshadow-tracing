# Test 3: subject transplant (exploratory)

| model | set | category | n | fixed | broken | answer changed | not patched |
|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | dev | overshadowed | 100 | 22 | 2 | 45 | 1 |
| Qwen3.5-9B | dev | right | 400 | 31 | 10 | 75 | 8 |
| Qwen3.5-9B | dev | coincidence | 40 | 4 | 3 | 19 | 0 |
| Qwen3.5-9B | dev | context | 574 | 1 | 58 | 68 | 185 |
| Qwen3.5-9B | inq_clause | overshadowed | 43 | 3 | 0 | 5 | 3 |
| Qwen3.5-9B | inq_clause | right | 126 | 0 | 10 | 14 | 5 |
| Qwen3.5-9B | inq_clause | other wrong | 41 | 10 | 0 | 18 | 2 |
| Qwen3.5-9B | inq_clause | unknown target | 1290 | 6 | 2 | 358 | 74 |

Qwen3.5-9B: fixes 25/143 overshadowed (17%); breaks 23/566 right drafts (4.1%) and 58/562 helpful-context right answers (10.3%) → not useful.

| OLMo-3-7B | F3_ctx | context | 750 | 0 | 30 | 35 | 660 |
| OLMo-3-7B | F3_distractor | overshadowed | 5 | 0 | 0 | 0 | 3 |
| OLMo-3-7B | F3_distractor | right | 24 | 0 | 3 | 4 | 10 |
| OLMo-3-7B | F3_distractor | other wrong | 11 | 5 | 0 | 7 | 3 |
| OLMo-3-7B | F3_distractor | unknown target | 460 | 0 | 2 | 255 | 97 |
| OLMo-3-7B | F3_eqctx | context | 480 | 1 | 39 | 41 | 360 |
| OLMo-3-7B | F3_inq | overshadowed | 13 | 0 | 0 | 0 | 8 |
| OLMo-3-7B | F3_inq | right | 19 | 0 | 3 | 4 | 7 |
| OLMo-3-7B | F3_inq | other wrong | 8 | 0 | 0 | 1 | 5 |
| OLMo-3-7B | F3_inq | unknown target | 460 | 1 | 0 | 74 | 195 |

OLMo-3-7B: fixes 0/18 overshadowed (0%); breaks 6/43 right drafts (14.0%) and 69/1196 helpful-context right answers (5.8%) → not useful.

**Pre-registered outcome: not useful ({'Qwen3.5-9B': 'not useful', 'OLMo-3-7B': 'not useful'}).**
