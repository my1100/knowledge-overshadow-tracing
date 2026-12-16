# Does the M2 edit raise the log-probability of the correct answer?

Teacher-forced log p of the gold answer (best of up to 10 aliases) and of the model's draft answer, before and after the M2 edit (S^ removed from layer 0 for all later tokens), on every prompt M2 edited (p9_lp.py). Unflagged prompts are not edited (change 0). Δ = after − before; medians with [IQR].

S^ rebuilt for 446/446 edited prompts (|Δ log p(t*|S^ removed)| ≤ 0.05 vs the run); the rest are excluded.

## dev

| group | outcome | n edited | Δ log p(gold answer) | gold up | Δ log p(gold first token) | gold first-token rank before → after (median) | Δ log p(draft answer) | first-token logit margin gold − draft, before → after (median) |
|---|---|---|---|---|---|---|---|---|
| overshadowed | fixed | 41 | +2.34 [+0.99, +6.66] | 39/41 | +2.25 [+0.97, +5.02] | 22 → 1 | -7.44 [-11.80, -3.55] | -4.56 → +4.50 |
| overshadowed | same | 10 | +1.12 [+0.75, +1.65] | 9/10 | +1.14 [+0.70, +1.65] | 14 → 5 | -4.35 [-4.74, -2.86] | -4.09 → +1.00 |
| context E | same | 1 | +0.19 [+0.19, +0.19] | 1/1 | +0.21 [+0.21, +0.21] | 1 → 1 | -2.19 [-2.19, -2.19] | +0.00 → +2.25 |

- overshadowed: 51/100 edited; mean Δ log p(gold) over all 100 = +1.703 nats (edited only: mean +3.34).
- right: 0/400 edited; mean Δ log p(gold) over all 400 = +0.000 nats (edited only: mean +nan).
- context B: 0/287 edited; mean Δ log p(gold) over all 287 = +0.000 nats (edited only: mean +nan).
- context E: 1/287 edited; mean Δ log p(gold) over all 287 = +0.001 nats (edited only: mean +0.19).

## test

| group | outcome | n edited | Δ log p(gold answer) | gold up | Δ log p(gold first token) | gold first-token rank before → after (median) | Δ log p(draft answer) | first-token logit margin gold − draft, before → after (median) |
|---|---|---|---|---|---|---|---|---|
| unknown target | same | 344 | +0.49 [-0.83, +2.75] | 209/344 | +0.21 [-0.44, +1.35] | 74 → 63 | -5.39 [-9.20, -2.29] | -4.84 → -1.25 |
| overshadowed | fixed | 20 | +1.82 [+0.86, +6.19] | 19/20 | +1.82 [+0.86, +3.65] | 58 → 36 | -4.43 [-9.94, -2.93] | -6.75 → -1.56 |
| other wrong | fixed | 6 | +2.59 [+1.71, +6.31] | 6/6 | +2.40 [+0.83, +3.36] | 60 → 2 | -7.67 [-14.55, -1.90] | -3.66 → +2.00 |
| right | broken | 6 | -1.64 [-4.07, +0.01] | 2/6 | -1.53 [-4.04, +0.02] | 1 → 45 | -2.73 [-5.29, -0.71] | +0.00 → +0.00 |
| other wrong | same | 5 | -0.02 [-0.27, +0.99] | 2/5 | -0.02 [-0.28, +0.99] | 80 → 50 | -0.99 [-6.74, -0.82] | -5.50 → -5.06 |
| unknown target | fixed | 5 | +2.36 [+1.59, +2.77] | 4/5 | +2.36 [+1.58, +2.77] | 21 → 1 | -3.51 [-3.92, -3.42] | -5.00 → +1.75 |
| unknown target | broken | 3 | -8.66 [-9.97, -4.76] | 0/3 | -4.74 [-6.39, -2.81] | 3 → 49 | -11.27 [-21.93, -5.71] | -0.81 → -0.75 |
| overshadowed | same | 2 | +0.91 [+0.56, +1.27] | 2/2 | +0.91 [+0.56, +1.27] | 506 → 273 | -1.61 [-1.79, -1.43] | -8.17 → -5.89 |
| right | same | 2 | +1.27 [+0.30, +2.23] | 1/2 | +1.27 [+0.30, +2.23] | 506 → 38 | +0.02 [-0.45, +0.48] | -4.72 → -2.88 |
| context B | same | 1 | +0.69 [+0.69, +0.69] | 1/1 | +0.56 [+0.56, +0.56] | 14 → 11 | -0.39 [-0.39, -0.39] | -4.00 → -3.06 |

- overshadowed: 22/50 edited; mean Δ log p(gold) over all 50 = +1.575 nats (edited only: mean +3.58).
- right: 8/419 edited; mean Δ log p(gold) over all 419 = -0.026 nats (edited only: mean -1.36).
- context B: 1/250 edited; mean Δ log p(gold) over all 250 = +0.003 nats (edited only: mean +0.69).
- context E: 0/250 edited; mean Δ log p(gold) over all 250 = +0.000 nats (edited only: mean +nan).
- context F: 0/250 edited; mean Δ log p(gold) over all 250 = +0.000 nats (edited only: mean +nan).

