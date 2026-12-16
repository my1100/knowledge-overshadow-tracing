# Does the M2 edit raise the log-probability of the correct answer?

Teacher-forced log p of the gold answer (best of up to 10 aliases, each also capitalized) and of the model's draft answer, before and after the M2 edit (S^ removed from layer 0 for all later tokens), on every prompt M2 edited (p9_lp.py). Unflagged prompts are not edited (change 0). Δ = after − before; medians with [IQR].

S^ rebuilt for 446/446 edited prompts (|Δ log p(t*|S^ removed)| ≤ 0.05 vs the run); the rest are excluded.

## dev

| group | outcome | n edited | Δ log p(gold answer) | gold up | Δ log p(gold first token) | gold first-token rank before → after (median) | Δ log p(draft answer) | first-token logit margin gold − draft, before → after (median) |
|---|---|---|---|---|---|---|---|---|
| overshadowed | fixed | 41 | +2.38 [+1.24, +6.66] | 40/41 | +2.26 [+1.06, +5.13] | 5 → 1 | -7.44 [-11.80, -3.55] | -2.44 → +5.38 |
| overshadowed | same | 10 | +1.47 [+0.75, +2.21] | 9/10 | +1.49 [+0.71, +2.20] | 14 → 3 | -4.35 [-4.74, -2.86] | -3.16 → +2.19 |
| context E | same | 1 | +0.19 [+0.19, +0.19] | 1/1 | +0.21 [+0.21, +0.21] | 1 → 1 | -2.19 [-2.19, -2.19] | +0.00 → +2.25 |

- overshadowed: 51/100 edited; mean Δ log p(gold) over all 100 = +1.784 nats (edited only: mean +3.50).
- right: 0/400 edited; mean Δ log p(gold) over all 400 = +0.000 nats (edited only: mean +nan).
- context B: 0/287 edited; mean Δ log p(gold) over all 287 = +0.000 nats (edited only: mean +nan).
- context E: 1/287 edited; mean Δ log p(gold) over all 287 = +0.001 nats (edited only: mean +0.19).

## test

| group | outcome | n edited | Δ log p(gold answer) | gold up | Δ log p(gold first token) | gold first-token rank before → after (median) | Δ log p(draft answer) | first-token logit margin gold − draft, before → after (median) |
|---|---|---|---|---|---|---|---|---|
| unknown target | same | 344 | +0.48 [-0.96, +2.68] | 207/344 | +0.20 [-0.54, +1.32] | 38 → 34 | -5.39 [-9.20, -2.29] | -3.94 → -0.50 |
| overshadowed | fixed | 20 | +1.80 [+0.85, +6.17] | 18/20 | +1.80 [+0.86, +3.65] | 3 → 1 | -4.43 [-9.94, -2.93] | -1.56 → +3.91 |
| other wrong | fixed | 6 | +3.13 [+2.45, +6.31] | 6/6 | +2.98 [+2.41, +3.36] | 15 → 1 | -7.67 [-14.55, -1.90] | -2.59 → +3.25 |
| right | broken | 6 | -2.55 [-4.07, -0.58] | 0/6 | -2.45 [-3.50, -0.57] | 1 → 7 | -2.73 [-5.29, -0.71] | +0.00 → +0.00 |
| other wrong | same | 5 | -0.27 [-0.96, -0.07] | 1/5 | -0.28 [-0.96, -0.07] | 2 → 4 | -0.99 [-6.74, -0.82] | -0.50 → -0.69 |
| unknown target | fixed | 5 | +2.36 [+1.59, +2.77] | 4/5 | +2.36 [+1.58, +2.77] | 8 → 1 | -3.51 [-3.92, -3.42] | -4.12 → +1.75 |
| unknown target | broken | 3 | -8.66 [-9.97, -4.76] | 0/3 | -4.74 [-6.39, -2.81] | 3 → 49 | -11.27 [-21.93, -5.71] | -0.81 → -0.75 |
| overshadowed | same | 2 | +0.54 [+0.05, +1.02] | 1/2 | +0.54 [+0.06, +1.02] | 4 → 2 | -1.61 [-1.79, -1.43] | -1.41 → +0.50 |
| right | same | 2 | +1.36 [+0.35, +2.37] | 1/2 | +1.36 [+0.35, +2.37] | 17 → 2 | +0.02 [-0.45, +0.48] | -1.88 → +0.06 |
| context B | same | 1 | +0.69 [+0.69, +0.69] | 1/1 | +0.56 [+0.56, +0.56] | 14 → 11 | -0.39 [-0.39, -0.39] | -4.00 → -3.06 |

- overshadowed: 22/50 edited; mean Δ log p(gold) over all 50 = +1.572 nats (edited only: mean +3.57).
- right: 8/419 edited; mean Δ log p(gold) over all 419 = -0.031 nats (edited only: mean -1.63).
- context B: 1/250 edited; mean Δ log p(gold) over all 250 = +0.003 nats (edited only: mean +0.69).
- context E: 0/250 edited; mean Δ log p(gold) over all 250 = +0.000 nats (edited only: mean +nan).
- context F: 0/250 edited; mean Δ log p(gold) over all 250 = +0.000 nats (edited only: mean +nan).

