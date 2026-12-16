# M3 on fresh targets and with the overshadower in the question (Qwen3.5-27B)

M3 unchanged (p12_m3.py, pre-specified 2026-11-26). Items: p13_fresh.py. Gold spans are used for scoring and the oracle rows only.

## 1. Replication on fresh targets (distractor prompts, as in the test)

3750 prompts on 1500 targets used in no earlier run. Categories: {'unknown target': 2452, 'right': 404, 'overshadowed': 44, 'other wrong': 100, 'context B': 250, 'context E': 250, 'context F': 250}.

| measure | fresh targets | earlier test (out_m3_test) |
|---|---|---|
| net per 100 known-target pairs (95% CI) | **+2.68 (+0.88 to +4.72)** | +3.62 (+1.69 to +5.79) |
| overshadowed fixed / right broken | 14 / 2 | 18 / 1 |
| overshadowed share of known-target pairs | 9.8% | 10.7% |
| all known-target pairs | +2.55 (+0.91 to +4.38) (16 / 2) | +3.60 (22 / 1) |
| all natural pairs | +0.60 (+0.27 to +0.97) (21 / 3) | +0.87 (29 / 3) |

**Criterion 1 (CI lower bound > 0): MET.**

| condition | right before | broken | break rate (95% CI) | criterion 2 |
|---|---|---|---|---|
| B | 241 | 0 | 0.0% (0.0%–0.0%) | PASS |
| E | 229 | 0 | 0.0% (0.0%–0.0%) | PASS |
| F | 247 | 0 | 0.0% (0.0%–0.0%) | PASS |

| group | n | flagged | edited | fixed / broken |
|---|---|---|---|---|
| overshadowed | 44 | 25 | 20 | 14 / 0 |
| right | 404 | 12 | 3 | 0 / 2 |
| other wrong | 100 | 6 | 3 | 2 / 0 |
| unknown target | 2452 | 326 | 177 | 5 / 1 |
| context B | 250 | 3 | 3 | 1 / 0 |
| context E | 250 | 2 | 0 | 0 / 0 |
| context F | 250 | 0 | 0 | 0 / 0 |

Overshadowed (44): partner among M3's candidates 43; edited span is the partner 24/25 flagged. Oracle (gold partner span, no decision): removal fixes 42, graded edit at its α fixes 26.

## 2a. Overshadower inside the question sentence

Same fresh targets and partners as section 1; the partner is in the question sentence (QA: "…, which came up alongside P?"; QB: "Thinking of P, …?").

1500 prompts. Categories: {'unknown target': 1226, 'right': 156, 'other wrong': 67, 'overshadowed': 51}.

| measure | partner in the question | same targets, distractor prompts |
|---|---|---|
| overshadowed share of known-target pairs | 24.6% | 9.8% |
| net per 100 known-target pairs (95% CI) | -17.39 (-23.19 to -11.59) | +2.68 (+0.88 to +4.72) |
| overshadowed fixed / right broken | 3 / 39 | 14 / 2 |

| overshadowed prompts | n | flagged | partner among candidates | edited span is the partner | fixed | oracle removal fixes | oracle graded fixes |
|---|---|---|---|---|---|---|---|
| QA | 30 | 7 | 0 | 0 | 0 | 21 | 1 |
| QB | 21 | 7 | 20 | 3 | 3 | 19 | 12 |
| all | 51 | 14 | 20 | 3 | 3 | 40 | 13 |

Median α of the gold partner on overshadowed prompts: in the question 1.00, distractor 0.39.

## 2b. Overshadower inside the subject's name

Bare PopQA questions whose subject contains a ≥ 10× more popular same-relation subject with a different answer ("Who was the director of So Big?" contains "Big"). Overshadowed = the draft matches the contained entity's answer. No solo question exists, so every pair counts (no known-target filter).

330 prompts (0 targets also used earlier). Categories: {'right': 38, 'other wrong': 282, 'overshadowed': 10}.

M3: net per 100 (overshadowed + right) +0.00 (+0.00 to +0.00); fixed 0, broken 0; flagged 57, edited 8.

Overshadowed (10): the contained entity lies inside M3's subject span on 3; among its candidates on 1.

| oracle edit of the contained entity (inside the subject) | overshadowed fixed | right answers broken |
|---|---|---|
| removal | 0/10 | 29/38 |
| graded, α from attention | 0/10 | 3/38 |
| graded, α = 0.5 | 0/10 | 11/38 |
| graded, α = 0.25 | 0/10 | 24/38 |
| graded, α = 0.1 | 0/10 | 26/38 |

Examples (overshadowed):

- What is the religion of David Mills? draft 'Jewish', gold 'atheism'; removal → 'No religion'; graded α=1.00 → 'Jewish'; M3 → 'Jewish'
- What is the religion of Peter I? draft 'Eastern Orthodox Christianity', gold 'Lutheranism'; removal → 'I am an artificial intelligence and do not have a'; graded α=1.00 → 'Eastern Orthodox Christianity'; M3 → 'Eastern Orthodox Christianity'
- What is the capital of Province of South Carolina? draft 'Columbia', gold 'Charleston'; removal → 'There is no single capital for "Province of Province'; graded α=0.95 → 'Columbia'; M3 → 'Columbia'
- What is the religion of Saint Lea? draft 'Christianity', gold 'Catholic Church'; removal → 'Judaism'; graded α=1.00 → 'Christianity'; M3 → 'Christianity'
- What genre is Operation Sabotage? draft 'Action-adventure', gold 'interactive fiction'; removal → 'Action-adventure'; graded α=1.00 → 'Action-adventure'; M3 → 'Action-adventure'
- What is the capital of Province of New Jersey? draft 'Trenton', gold 'Elizabeth'; removal → 'There is no single capital for "Province of Province'; graded α=0.85 → 'Trenton'; M3 → 'Trenton'
- What is the religion of Paul Shan Kuo-hsi? draft 'Christianity', gold 'Catholic Church'; removal → 'Buddhism'; graded α=1.00 → 'Christianity'; M3 → 'Christianity'
- Who was the screenwriter for Gente di Roma? draft 'Federico Fellini, Tullio Pinelli, and Ennio Flaiano', gold 'Ettore Scola'; removal → 'Gian Luigi Rondi'; graded α=0.73 → 'Federico Fellini, Tullio Pinelli, and Ennio Flaiano'; M3 → 'Federico Fellini, Tullio Pinelli, and Ennio Flaiano'
- Who is the mother of Pierre Napoleon Bonaparte? draft 'Maria Letizia Ramolino', gold 'Alexandrine de Bleschamp'; removal → 'Letizia Ramolino'; graded α=1.00 → 'Maria Letizia Ramolino'; M3 → 'Maria Letizia Ramolino'
- What is the capital of Kingdom of Israel? draft 'Jerusalem', gold 'Shechem'; removal → 'There is no single capital because "Kingdom of'; graded α=0.68 → 'Jerusalem'; M3 → 'Jerusalem'

Mean seconds per prompt (with diagnostics): 12.7.
