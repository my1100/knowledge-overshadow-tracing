## 1. Gap between gold and draft under the unedited model (teacher-forced log p(gold) - log p(draft), nats)

| group | items | median gap | gap > -2 | gap > -5 | gap > -10 |
|---|---|---|---|---|---|
| overshadowing set | 55 | -7.8 | 6 | 20 | 33 |
| stopped short | 34 | -11.2 | 5 | 8 | 16 |
| cannot use the evidence | 38 | -8.6 | 3 | 12 | 24 |
| all | 128 | -8.6 | 14 | 40 | 74 |

Note: the gap compares whole answer strings, so a long gold string is penalised for its length.

## 2. How far each arm moves the gap, and whether the gold overtakes the draft in probability (gap > 0 under the edit)

| arm | median gap change | items with gap > 0 under the edit | of those, answer actually right | fixed (answer) |
|---|---|---|---|---|
| option 2 λ0.1 | +1.3 | 31 | 12 | 15 |
| option 2 λ0.3 | +2.9 | 36 | 13 | 17 |
| option 2 λ1 | +4.2 | 42 | 20 | 28 |
| clause outlier additive | +0.3 | 25 | 11 | 22 |
| clause outlier power | +0.3 | 39 | 18 | 23 |

## 3. Answers along the option-2 strength path (λ 0.1 -> 0.3 -> 1; attention, all heads)

- changed -> changed -> changed: 43
- unchanged -> unchanged -> unchanged: 21
- unchanged -> changed -> changed: 18
- unchanged -> unchanged -> changed: 12
- fixed -> fixed -> fixed: 10
- changed -> changed -> fixed: 8
- changed -> fixed -> fixed: 4
- fixed -> changed -> changed: 3
- unchanged -> unchanged -> fixed: 3
- unchanged -> fixed -> fixed: 1
- changed -> unchanged -> changed: 1
- fixed -> fixed -> changed: 1
- unchanged -> fixed -> changed: 1
- fixed -> changed -> fixed: 1
- unchanged -> changed -> fixed: 1

| rule on the path | changed answers | right | precision |
|---|---|---|---|
| first answer that replaces the draft | 107 | 20 | 19% |
| answer at the strongest edit (λ1) | 107 | 28 | 26% |
| first replacement, only if it persists to the next λ | 56 | 15 | 27% |
| same new answer at all three λ | 17 | 9 | 53% |
| new at λ0.3 and λ1, draft at λ0.1 | 9 | 1 | 11% |

Gold appears somewhere on the three-point path for 33 items; distinct new answers on the path per item: median 2.
