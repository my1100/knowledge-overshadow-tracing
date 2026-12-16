# Does the M2 edit raise the log-probability of the correct answer?

Teacher-forced log p of the gold answer (best of up to 10 aliases) and of the model's draft answer, before and after the M2 edit (S^ removed from layer 0 for all later tokens), on every prompt M2 edited (p9_lp.py). Unflagged prompts are not edited (change 0). Δ = after − before; medians with [IQR].

S^ rebuilt for 52/52 edited prompts (|Δ log p(t*|S^ removed)| ≤ 0.05 vs the run); the rest are excluded.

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


