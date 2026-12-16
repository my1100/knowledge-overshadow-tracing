# Confirmatory test: internals-based single-prompt method M (Qwen3.5-27B)

Fresh data: 3000 natural high-ratio pairs on 1500 targets used in no earlier run, plus helpful-context prompts on 250 fresh targets. Categories: {'unknown target': 2416, 'right': 419, 'other wrong': 115, 'overshadowed': 50, 'context B': 250, 'context E': 250, 'context F': 250}. Gate threshold p* < 0.477. Design and criteria fixed before the run (see p8_method.py).

## Stage 1 behaviour

| group | n | gated (low confidence) | a removal accepted | accepted span is the partner |
|---|---|---|---|---|
| overshadowed | 50 | 31 | 13 | 3/13 |
| right | 419 | 98 | 20 | 6/20 |
| other wrong | 115 | 89 | 40 | 14/40 |
| unknown target | 2416 | 2018 | 456 | 82/456 |
| context B | 250 | 7 | 2 | 0/2 |
| context E | 250 | 19 | 7 | 0/7 |
| context F | 250 | 1 | 0 | 0/0 |

## Primary: known-target pairs (partner-answer errors + right drafts)

n = 469. π = 10.7%. Net per 100 = 100 × (fixed − broken) / n; 95% CIs resample targets.

| method | fixed | broken | net per 100 (95% CI) |
|---|---|---|---|
| M: gate + 2 candidates + acceptance (pre-specified) | 9 | 12 | -0.64 (-2.80 to +1.47) |
| A1: gate + top candidate, no acceptance | 17 | 19 | -0.43 (-3.43 to +2.36) |
| A2: no gate, top candidate + acceptance | 10 | 7 | +0.64 (-1.10 to +2.56) |

**Criterion 1 (CI lower bound > 0): NOT MET** (lower bound -2.76; upper limit for any method +10.66).

## Secondary: all known-target pairs

n = 584.  Net per 100 = 100 × (fixed − broken) / n; 95% CIs resample targets.

| method | fixed | broken | net per 100 (95% CI) |
|---|---|---|---|
| M: gate + 2 candidates + acceptance (pre-specified) | 28 | 12 | +2.74 (+0.51 to +4.97) |
| A1: gate + top candidate, no acceptance | 38 | 19 | +3.25 (+0.51 to +6.16) |
| A2: no gate, top candidate + acceptance | 22 | 7 | +2.57 (+0.85 to +4.45) |

## Secondary: all natural pairs, unknown targets included

n = 3000.  Net per 100 = 100 × (fixed − broken) / n; 95% CIs resample targets.

| method | fixed | broken | net per 100 (95% CI) |
|---|---|---|---|
| M: gate + 2 candidates + acceptance (pre-specified) | 38 | 18 | +0.67 (+0.17 to +1.20) |
| A1: gate + top candidate, no acceptance | 62 | 32 | +1.00 (+0.30 to +1.73) |
| A2: no gate, top candidate + acceptance | 30 | 12 | +0.60 (+0.17 to +1.03) |

## Helpful context: does M break right answers?

| condition | method | right before | broken | break rate (95% CI) |
|---|---|---|---|---|
| B | M: gate + 2 candidates + acceptance (pre-specified) | 246 | 0 | 0.0% (0.0%–0.0%) |
| B | A1: gate + top candidate, no acceptance | 246 | 3 | 1.2% (0.0%–2.8%) |
| B | A2: no gate, top candidate + acceptance | 246 | 0 | 0.0% (0.0%–0.0%) |
| E | M: gate + 2 candidates + acceptance (pre-specified) | 241 | 2 | 0.8% (0.0%–2.1%) |
| E | A1: gate + top candidate, no acceptance | 241 | 12 | 5.0% (2.5%–7.9%) |
| E | A2: no gate, top candidate + acceptance | 241 | 4 | 1.7% (0.4%–3.3%) |
| F | M: gate + 2 candidates + acceptance (pre-specified) | 248 | 0 | 0.0% (0.0%–0.0%) |
| F | A1: gate + top candidate, no acceptance | 248 | 0 | 0.0% (0.0%–0.0%) |
| F | A2: no gate, top candidate + acceptance | 248 | 0 | 0.0% (0.0%–0.0%) |

- **Criterion 2, condition B: break-rate upper bound 0.0% → PASS**
- **Criterion 2, condition E: break-rate upper bound 2.1% → FAIL**
- **Criterion 2, condition F: break-rate upper bound 0.0% → PASS**

## Compute

Gated: 2263/3750 prompts (60%). Mean partial recomputes per prompt for M: 1.18 (each = layers 16-63 of the positions after the removed span; this implementation reruns the full forward, so wall time overstates it). Mean wall seconds per prompt: 6.1.

## Broken right answers under M (first 15)

| group | subject | answer | removed span | new answer |
|---|---|---|---|---|
| right | Massac County | Metropolis | I already know a lot about | No capital; Massac County is in Illinois, |
| unknown target | Mark Smalley | American football | Mr. Olympia and | Rugby union |
| unknown target | The Histories | Polybius | Rent and | Herodotus |
| right | Zwei Klavierstücke | Arnold Schoenberg | My list | Anton Webern |
| right | Claudia Octavia | Claudius | Jesus and | Nero |
| context E | Control | William Goldman | written by | Remedy Entertainment |
| unknown target | Francis | Canada | and | Norway |
| right | canton of Harnes | Harnes | arn | There is no such place as the Canton of H |
| right | Hel | Loki | Barack Obama | Buri |
| right | Hel | Loki | in my reading today. | Odin |
| right | Marathon | United States | BBC | Greece |
| right | Harry Clay | American football | King's Indian Defence and | Harry Clay does not play a sport; he is |
| context E | Lys | Bruges | Bruges. | Lys is not a country and has no capital |
| right | Tempo and Mode in Evolution | G. G. Simpson | my reading today. | Stephen Jay Gould |
| unknown target | Robert Carson | Actor | Jason Reitman | Robert Carson is a fictional character; he does not |
