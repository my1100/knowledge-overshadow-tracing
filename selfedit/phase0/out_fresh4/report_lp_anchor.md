# Fresh set 4: transfer test of the licensing probe (M5-LP), new wordings

## Qwen3.5-27B

- probe: ans prompt, layer #3; tau_lp -4.394; AUROC implied vs near-miss on fresh set 4: 1.000 (dev 1.000)
- flagged as licensed (lp >= tau): F4_implied 100%, F4_near 4%, F4_distractor 0%, F4_inq 1%, F4_ctx 18%, F4_eqctx 4%
  - implied wording 0: flagged 100% of 66
  - implied wording 1: flagged 100% of 68
  - implied wording 2: flagged 100% of 63
- SPLIT anchor also a dev anchor: implied n=113 flagged 100%; near-miss n=428 flagged 5%; AUROC 1.000; M5-LP implied right drafts broken 0/83, M4-fixed 10/83
- SPLIT anchor new: implied n=84 flagged 100%; near-miss n=72 flagged 3%; AUROC 1.000; M5-LP implied right drafts broken 0/21, M4-fixed 8/21

| method | implied right drafts broken (upper bound) | stated broken | fixes: distractor / in-question / near-miss |
|---|---|---|---|
| M4-fixed | 18/104 (25.0%) | 2/1192 | 3 / 5 / 4 |
| M5 | 1/104 (2.9%) | 2/1192 | 3 / 5 / 4 |
| M5-LP | 0/104 (0.0%) | 2/1192 | 3 / 5 / 4 |

Qwen3.5-27B: TRANSFERS

## Qwen3.5-9B

- probe: ans prompt, layer #4; tau_lp -2.195; AUROC implied vs near-miss on fresh set 4: 0.996 (dev 1.000)
- flagged as licensed (lp >= tau): F4_implied 98%, F4_near 2%, F4_distractor 0%, F4_inq 0%, F4_ctx 0%, F4_eqctx 0%
  - implied wording 0: flagged 97% of 66
  - implied wording 1: flagged 99% of 68
  - implied wording 2: flagged 98% of 63
- SPLIT anchor also a dev anchor: implied n=113 flagged 97%; near-miss n=428 flagged 2%; AUROC 0.995; M5-LP implied right drafts broken 0/78, M4-fixed 12/78
- SPLIT anchor new: implied n=84 flagged 99%; near-miss n=72 flagged 0%; AUROC 0.998; M5-LP implied right drafts broken 0/13, M4-fixed 5/13

| method | implied right drafts broken (upper bound) | stated broken | fixes: distractor / in-question / near-miss |
|---|---|---|---|
| M4-fixed | 17/91 (27.5%) | 0/1200 | 4 / 4 / 2 |
| M5 | 0/91 (0.0%) | 0/1200 | 2 / 4 / 0 |
| M5-LP | 0/91 (0.0%) | 0/1200 | 4 / 4 / 2 |

Qwen3.5-9B: TRANSFERS

**Pre-registered outcome: TRANSFERS.**
