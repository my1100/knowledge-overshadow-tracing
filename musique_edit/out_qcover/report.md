# Question coverage (OLMo-3.1-32B-Instruct, MuSiQue dev)

Pre-registration: PREREG_MUSIQUE.md, "Question coverage". Items 252 (124 right, 128 wrong). Without question units (left out): 4hop3__387712_132409_223216_35031, 2hop__734057_88628. Question units per item: median 6. Numbers only.

## Signal

- all, right: q_min median -0.453, quartiles -1.297 / -0.061; all units r >= 0.1 on 1/124
- all, wrong: q_min median -1.029, quartiles -2.321 / -0.385; all units r >= 0.1 on 1/128
- band, right: q_min median -0.073, quartiles -0.261 / -0.012; all units r >= 0.1 on 1/124
- band, wrong: q_min median -0.124, quartiles -0.338 / -0.050; all units r >= 0.1 on 1/128

## AUC for telling wrong drafts from right ones (95% bootstrap)

| feature | AUC (95% CI) |
|---|---|
| q_min, all layers (primary) | 0.650 (0.581 to 0.716) |
| q_min, band 24-36 | 0.580 (0.507 to 0.648) |
| q_min over units after the first, all layers | 0.627 (0.556 to 0.697) |
| relative q_min = min r / max |r|, all layers | 0.630 (0.563 to 0.695) |
| units with r < 0.1 nats, all layers | 0.449 (0.381 to 0.524) |
| draft log p l0 (reference) | 0.577 (0.503 to 0.648) |

## By cause label (primary feature, each wrong group against all right items)

| group | n | AUC (95% CI) | q_min median |
|---|---|---|---|
| confirmed overshadowing | 5 | 0.748 (0.540 to 0.929) | -1.375 |
| other overshadowing (K5 stands) | 6 | 0.491 (0.269 to 0.710) | -0.425 |
| stopped short | 34 | 0.633 (0.513 to 0.740) | -1.327 |
| cannot use the evidence | 38 | 0.644 (0.555 to 0.732) | -0.889 |
| other | 44 | 0.674 (0.581 to 0.761) | -1.188 |
| perturbation | 1 | 0.903 (0.847 to 0.952) | -2.318 |
| all overshadowing (confirmed + K5 stands) | 11 | 0.608 (0.443 to 0.771) | -0.817 |

## Least relied-on unit (descriptive)

| items | least relied-on unit is the first unit | contains the first hop's entity | example units |
|---|---|---|---|
| right | 16/124 | 22/124 | 'Graft-De Rijp is located?' (-1.44); 'of New Amsterdam' (-1.17); 'What college did' (+0.00) |
| wrong | 25/128 | 17/128 | 'on border' (-2.72); 'Who is' (-0.46); 'Who is' (-1.03) |

## Gold x3 amplification on the right items (break count)

Right items 126: broken 57, changed but still right 53, unchanged 16. With the stored 39 of 128 fixed (out_amp): net -18. Unedited rerun = baseline on 121/126.
