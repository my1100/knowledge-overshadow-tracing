# M2: internal counterfactual provenance (Qwen3.5-27B)

Single prompt, internals only, no gate and no tuned thresholds: the subject and up to two candidates are removed inside the network and the answer's log-probability compared (see p9_icp.py). Dev = labelled mechanism set (1114 prompts, diagnostics); test = the fresh set M was tested on (0 prompts; M2 not tuned on it).

## Dev diagnostics

| group | n | partner among candidates | flagged | removed span is the partner | oracle spans: flagged | fixed / broken (internal) | fixed / broken (oracle) |
|---|---|---|---|---|---|---|---|
| overshadowed | 100 | 96/100 | 51 | 50/51 | 66/100 | 41 / 0 | 59 / 0 |
| right | 400 | 356/400 | 0 | 0/0 | 0/400 | 0 / 0 | 0 / 0 |
| coincidence | 40 | 32/40 | 0 | 0/0 | 0/40 | 0 / 0 | 0 / 0 |
| context B | 287 | 0/287 | 15 | 0/15 | – | 0 / 11 | – |
| context E | 287 | 0/287 | 19 | 0/19 | – | 0 / 12 | – |

Subject span (internal, incl. copies) vs gold: coverage 79%, purity 89%. Top candidate covers 83% of the partner's tokens on overshadowed prompts.

