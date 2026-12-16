# Test 2: swap check (fresh set 3)

| model | overshadowed | deletion keeps draft | swap keeps draft | M4-fixed fixed | M4-swap fixed | right drafts: deletion keeps / swap keeps | helpful context broken: M4-fixed / M4-swap | unknown-target changed: M4-fixed / M4-swap | M4-swap known-target net per 100 |
|---|---|---|---|---|---|---|---|---|---|
| OLMo-3-7B | 18 | 5 | 4 | 4 | 3 | 2 / 2 (of 43) | 0 / 0 (of 1196) | 124 / 90 | +3.28 (3 / 1) |
| Mistral-Small-24B | 17 | 9 | 6 | 4 | 3 | 18 / 13 (of 167) | 1 / 1 (of 1150) | 159 / 77 | +0.00 (3 / 3) |
| Qwen3.5-9B | 15 | 14 | 5 | 14 | 5 | 3 / 3 (of 76) | 0 / 0 (of 1210) | 196 / 147 | +5.49 (5 / 0) |

Pooled OLMo + Mistral: M4-fixed fixes 8, M4-swap fixes 6; helpful-context broken 1 vs 1. Qwen3.5-9B fixes lost by swapping: 9.

**Pre-registered outcome: does NOT explain it.**
