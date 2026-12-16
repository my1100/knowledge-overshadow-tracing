# M2: internal counterfactual provenance (Qwen3.5-27B)

Single prompt, internals only, no gate and no tuned thresholds: the subject and up to two candidates are removed inside the network and the answer's log-probability compared (see p9_icp.py). Dev = labelled mechanism set (1114 prompts, diagnostics); test = the fresh set M was tested on (0 prompts; M2 not tuned on it).

## Dev diagnostics

| group | n | partner among candidates | flagged | removed span is the partner | oracle spans: flagged | fixed / broken (internal) | fixed / broken (oracle) |
|---|---|---|---|---|---|---|---|
| overshadowed | 100 | 94/100 | 76 | 62/76 | 82/100 | 51 / 0 | 71 / 0 |
| right | 400 | 300/400 | 67 | 2/67 | 0/400 | 0 / 61 | 0 / 0 |
| coincidence | 40 | 32/40 | 7 | 2/7 | 0/40 | 0 / 7 | 0 / 0 |
| context B | 287 | 0/287 | 77 | 0/77 | – | 0 / 54 | – |
| context E | 287 | 1/287 | 34 | 0/34 | – | 2 / 22 | – |

Subject span (internal, incl. copies) vs gold: coverage 69%, purity 91%. Top candidate covers 79% of the partner's tokens on overshadowed prompts.

