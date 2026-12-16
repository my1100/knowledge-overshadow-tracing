# M2: internal counterfactual provenance (Qwen3.5-27B)

Single prompt, internals only, no gate and no tuned thresholds: the subject and up to two candidates are removed inside the network and the answer's log-probability compared (see p9_icp.py). Dev = labelled mechanism set (1114 prompts, diagnostics); test = the fresh set M was tested on (3750 prompts; M2 not tuned on it).

## Dev diagnostics

| group | n | partner among candidates | flagged | removed span is the partner | oracle spans: flagged | fixed / broken (internal) | fixed / broken (oracle) |
|---|---|---|---|---|---|---|---|
| overshadowed | 100 | 96/100 | 51 | 50/51 | 66/100 | 41 / 0 | 59 / 0 |
| right | 400 | 356/400 | 0 | 0/0 | 0/400 | 0 / 0 | 0 / 0 |
| coincidence | 40 | 32/40 | 0 | 0/0 | 0/40 | 0 / 0 | 0 / 0 |
| context B | 287 | 0/287 | 0 | 0/0 | – | 0 / 0 | – |
| context E | 287 | 0/287 | 1 | 0/1 | – | 0 / 0 | – |

Subject span (internal, incl. copies) vs gold: coverage 79%, purity 89%. Top candidate covers 83% of the partner's tokens on overshadowed prompts.

## Test: fresh targets

Categories: {'unknown target': 2416, 'right': 419, 'other wrong': 115, 'overshadowed': 50, 'context B': 250, 'context E': 250, 'context F': 250}.

| group | n | flagged | removed span is the partner |
|---|---|---|---|
| overshadowed | 50 | 22 | 20/22 |
| right | 419 | 8 | 2/8 |
| other wrong | 115 | 11 | 6/11 |
| unknown target | 2416 | 352 | 259/352 |
| context B | 250 | 1 | 0/1 |
| context E | 250 | 0 | 0/0 |
| context F | 250 | 0 | 0/0 |

### Primary: known-target pairs (partner-answer errors + right drafts)

n = 469, π = 10.7%. M2 fixed 20, broke 6: net per 100 +2.99 (+0.64 to +5.34).

**Criterion 1 (CI lower bound > 0): MET.**

### Secondary: all known-target pairs

n = 584. M2 fixed 26, broke 6: net per 100 +3.42 (+1.37 to +5.48).

### Secondary: all natural pairs

n = 3000. M2 fixed 31, broke 9: net per 100 +0.73 (+0.27 to +1.20).

### Helpful context

| condition | right before | broken | break rate (95% CI) | criterion 2 |
|---|---|---|---|---|
| B | 246 | 0 | 0.0% (0.0%–0.0%) | PASS |
| E | 241 | 0 | 0.0% (0.0%–0.0%) | PASS |
| F | 248 | 0 | 0.0% (0.0%–0.0%) | PASS |

## Compute

Partial recomputes per prompt: 2.97 for the decision (+ blocked decoding on the 9% flagged). Mean wall seconds per prompt (this implementation reruns full forwards; dev also runs the oracle): 5.8.

## Broken right answers (test, first 15)

| group | subject | answer | removed span | new answer | LLR |
|---|---|---|---|---|---|
| right | Boleslaus III, Duke of Bohemia | Boleslaus II, Duke of Bohemia | both | Vratislaus II, Duke of Bohemia | +0.96 |
| right | Enver Marić | Football | I already know a lot about | Bodybuilding | +0.78 |
| right | Léon-Lévy Brunswick | Paris | -Lévy | New York City | +6.13 |
| right | Marathon | United States | what | No country is named Marathon. | +6.54 |
| unknown target | Constantine of Kostenets | Constantine of Kostenets was not born in a city; he was born in | Chance the Rapper | Sofia | +0.83 |
| unknown target | Alexander | Christopher Hampton, David Scarpa, and Oliver Stone | screenwriter | Alexander the Great | +6.43 |
| unknown target | Jan van de Cappelle | Amsterdam | van de Cappelle | Gotham City | +10.97 |
| right | Balqa Governorate | As-Salt | I already know a lot about | None; Balqa Governorate is in Jordan, | +3.12 |
| right | Thomas Widdrington | Thomas Widdrington was a British politician and Member of Parliament. | Will Smith and Thomas Widdrington | Bishop of Meath | +2.94 |
