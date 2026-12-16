# Question coverage (OLMo-3.1-32B-Instruct, MuSiQue dev)

Pre-registration: PREREG_MUSIQUE.md, "Question coverage". Items 2 (1 right, 1 wrong). Without question units (left out): none. Question units per item: median 4. Numbers only.

## Signal

- all, right: q_min median -0.150, quartiles -0.150 / -0.150; all units r >= 0.1 on 0/1
- all, wrong: q_min median -0.433, quartiles -0.433 / -0.433; all units r >= 0.1 on 0/1
- band, right: q_min median -0.038, quartiles -0.038 / -0.038; all units r >= 0.1 on 0/1
- band, wrong: q_min median -0.051, quartiles -0.051 / -0.051; all units r >= 0.1 on 0/1

## AUC for telling wrong drafts from right ones (95% bootstrap)

| feature | AUC (95% CI) |
|---|---|
| q_min, all layers (primary) | 1.000 (1.000 to 1.000) |
| q_min, band 24-36 | 1.000 (1.000 to 1.000) |
| q_min over units after the first, all layers | 1.000 (1.000 to 1.000) |
| relative q_min = min r / max |r|, all layers | 1.000 (1.000 to 1.000) |
| units with r < 0.1 nats, all layers | 1.000 (1.000 to 1.000) |
| draft log p l0 (reference) | 1.000 (1.000 to 1.000) |

## By cause label (primary feature, each wrong group against all right items)

| group | n | AUC (95% CI) | q_min median |
|---|---|---|---|
| cannot use the evidence | 1 | 1.000 (1.000 to 1.000) | -0.433 |

## Least relied-on unit (descriptive)

| items | least relied-on unit is the first unit | contains the first hop's entity | example units |
|---|---|---|---|
| right | 0/1 | 0/1 | 'a part of?' (-0.15) |
| wrong | 0/1 | 0/1 | 'the military expedition' (-0.43) |

## Gold x3 amplification on the right items (break count)

Right items 1: broken 1, changed but still right 0, unchanged 0. With the stored 39 of 128 fixed (out_amp): net +38. Unedited rerun = baseline on 0/1.
