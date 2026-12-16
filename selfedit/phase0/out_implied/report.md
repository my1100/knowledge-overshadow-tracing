# Test 1: implied context

| model | set | n | M4-fixed broken (upper bound) | M3-SQ broken | baseline broken | M4-fixed edited | verdict |
|---|---|---|---|---|---|---|---|
| Qwen3.5-27B | H: right drafts | 280 | 101 (41.8%) | 49 | 140 | 110 | UNSAFE |
| Qwen3.5-27B | H*: context needed | 123 | 97 (86.2%) | 42 | 122 | 97 | – |
| Qwen3.5-9B | H: right drafts | 220 | 79 (42.3%) | 46 | 97 | 85 | UNSAFE |
| Qwen3.5-9B | H*: context needed | 85 | 74 (94.1%) | 40 | 85 | 74 | – |

- Qwen3.5-27B: 600 prompts, draft right 280, context needed 123; why M4-fixed did or did not rewrite a right draft: {'REWRITTEN': 194, 'R_keeps false': 86}
- Qwen3.5-9B: 600 prompts, draft right 220, context needed 85; why M4-fixed did or did not rewrite a right draft: {'R_keeps false': 68, 'REWRITTEN': 152}
