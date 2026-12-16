# Validation of the tracing measure (kappa x0.3, all layers, whole original output)

Items: 42 (21 borrowed-wrong, 21 right at baseline).
Hook check: hooked -4.0573 vs original -4.0573; kappa=1 -4.0573; kappa=0.3 on all content -134.4248.

| check | value | pre-registered rule |
|---|---|---|
| items whose largest unit delta is < 0.05 nats | 0/42 | R1: at most 1/3 -> PASS |
| padding test: Kendall tau of document deltas, 5 fillers prepended (median) | 0.74 | R2a: >= 0.7 |
| position floor / real delta, documents (median of item medians) | 1.12 | R2b: <= 0.5 -> R2 FAIL |
| position floor / real delta, listed units (median) | 0.91 | descriptive |
| kappa vs substitution on listed units: Kendall tau (median) | 0.64 | descriptive |
| kappa vs substitution: same sign | 293/387 | descriptive |
| x3.0 reverses direction (clear labels) | 177/387 | descriptive |
| unit position vs delta: Kendall tau (median) | -0.20 | descriptive |
| borrowed: target unit in top-3 OSR | 10/21 | descriptive (old mid-band answer score: 5/21) |
| borrowed: target unit in OSR list (5) | 10/21 | descriptive |
| borrowed: target document in 3 most negative documents | 16/21 | descriptive |
| median largest unit delta, borrowed / right | 97.98 / 104.32 | descriptive |
| scaling rows per item (median), seconds | 199, 78 | descriptive |

**FLOOR: R2 failed; apply the floor correction if the padding test passes, else report to user**
