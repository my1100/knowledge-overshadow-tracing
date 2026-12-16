# Per-entity licence mask and attention licence reads: dev split (OLMo-3.1-32B-Instruct)

- 2456 prompts with records (4833 both splits); HF draft label equals the vLLM label on 2447/2456
- categories: {('dist', 'right'): 253, ('dist', 'other wrong'): 47, ('dist', 'overshadowed'): 24, ('dist_unk', 'unknown target'): 200, ('implied', 'right'): 299, ('implied', 'wrong'): 52, ('inq', 'right'): 251, ('inq', 'other wrong'): 49, ('inq', 'overshadowed'): 54, ('mism', 'right'): 248, ('mism', 'other wrong'): 52, ('mism', 'overshadowed'): 18, ('mixed', 'mixed right'): 268, ('mixed', 'mixed overshadowed'): 31, ('mixed', 'mixed other wrong'): 52, ('neg', 'right'): 250, ('neg', 'other wrong'): 49, ('neg', 'overshadowed'): 8, ('stated', 'right'): 250, ('stated', 'wrong'): 1}
- subject source: {'selfq': 2456}; stated guard fires on 258
- mention roles: {'P': 1995, 'A': 742, None: 159, 'V': 283}; prompts whose P is among the mentions: 1779/1854; A: 697/702
- seconds per prompt: median 1.3

## Dev choices (frozen -> out_licmask/frozen.json)

```
{
 "read": "FD",
 "sign": 1.0,
 "threshold": 1.0097037889063358,
 "tau_rc": 2.0,
 "tau_int": 2.0,
 "tau_rem": 2.0,
 "tau_rc_ent": 2.0,
 "tau_rem_ent": 2.0,
 "tau_qualified": {
  "PEM-rc": false,
  "PEM-int": false,
  "REM-all": false,
  "PEM-rc, entity mentions": false,
  "REM-all, entity mentions": false
 },
 "alpha": "0.5",
 "alpha_qualified": true,
 "dev_read_auroc": {
  "FD": 0.5162193280714891,
  "RM": 0.5159867491793447
 },
 "signs": {
  "FD": 1.0,
  "RM": 1.0
 }
}
```

### tau grid, PEM-rc (dev)

| row | tau 0.0 | tau 0.5 | tau 1.0 | tau 2.0 |
|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 57/78 (73.1%) | 56/78 (71.8%) | 56/78 (71.8%) | 53/78 (67.9%) |
| overshadowed still the partner's answer | 17/78 (21.8%) | 18/78 (23.1%) | 18/78 (23.1%) | 21/78 (26.9%) |
| neg: overshadowed fixed | 7/8 (87.5%) | 7/8 (87.5%) | 6/8 (75.0%) | 5/8 (62.5%) |
| neg: right broken | 8/250 (3.2%) | 8/250 (3.2%) | 6/250 (2.4%) | 3/250 (1.2%) |
| mism: overshadowed fixed | 10/18 (55.6%) | 10/18 (55.6%) | 10/18 (55.6%) | 9/18 (50.0%) |
| mism: right broken | 8/248 (3.2%) | 8/248 (3.2%) | 6/248 (2.4%) | 4/248 (1.6%) |
| right broken (dist+inq) | 46/504 (9.1%) | 47/504 (9.3%) | 43/504 (8.5%) | 33/504 (6.5%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 21/299 (7.0%) | 21/299 (7.0%) | 21/299 (7.0%) | 19/299 (6.4%) |
| mixed overshadowed fixed | 14/31 (45.2%) | 15/31 (48.4%) | 15/31 (48.4%) | 15/31 (48.4%) |
| mixed right broken | 19/268 (7.1%) | 17/268 (6.3%) | 16/268 (6.0%) | 13/268 (4.9%) |
| other wrong fixed (dist+inq) | 60/96 (62.5%) | 58/96 (60.4%) | 58/96 (60.4%) | 50/96 (52.1%) |
| unknown target: answer changed | 143/200 (71.5%) | 135/200 (67.5%) | 121/200 (60.5%) | 100/200 (50.0%) |
| edited (any prompt) | 611/2456 (24.9%) | 574/2456 (23.4%) | 511/2456 (20.8%) | 411/2456 (16.7%) |

### tau grid, PEM-int (dev)

| row | tau 0.0 | tau 0.5 | tau 1.0 | tau 2.0 |
|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 46/78 (59.0%) | 45/78 (57.7%) | 45/78 (57.7%) | 42/78 (53.8%) |
| overshadowed still the partner's answer | 29/78 (37.2%) | 30/78 (38.5%) | 30/78 (38.5%) | 33/78 (42.3%) |
| neg: overshadowed fixed | 4/8 (50.0%) | 4/8 (50.0%) | 3/8 (37.5%) | 3/8 (37.5%) |
| neg: right broken | 3/250 (1.2%) | 1/250 (0.4%) | 0/250 (0.0%) | 0/250 (0.0%) |
| mism: overshadowed fixed | 9/18 (50.0%) | 9/18 (50.0%) | 9/18 (50.0%) | 9/18 (50.0%) |
| mism: right broken | 2/248 (0.8%) | 2/248 (0.8%) | 0/248 (0.0%) | 0/248 (0.0%) |
| right broken (dist+inq) | 13/504 (2.6%) | 8/504 (1.6%) | 5/504 (1.0%) | 3/504 (0.6%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 56/299 (18.7%) | 55/299 (18.4%) | 50/299 (16.7%) | 44/299 (14.7%) |
| mixed overshadowed fixed | 12/31 (38.7%) | 13/31 (41.9%) | 13/31 (41.9%) | 13/31 (41.9%) |
| mixed right broken | 38/268 (14.2%) | 34/268 (12.7%) | 34/268 (12.7%) | 22/268 (8.2%) |
| other wrong fixed (dist+inq) | 19/96 (19.8%) | 17/96 (17.7%) | 17/96 (17.7%) | 10/96 (10.4%) |
| unknown target: answer changed | 47/200 (23.5%) | 42/200 (21.0%) | 31/200 (15.5%) | 19/200 (9.5%) |
| edited (any prompt) | 392/2456 (16.0%) | 337/2456 (13.7%) | 281/2456 (11.4%) | 204/2456 (8.3%) |

### tau grid, REM-all (dev)

| row | tau 0.0 | tau 0.5 | tau 1.0 | tau 2.0 |
|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 57/78 (73.1%) | 56/78 (71.8%) | 56/78 (71.8%) | 53/78 (67.9%) |
| overshadowed still the partner's answer | 17/78 (21.8%) | 18/78 (23.1%) | 18/78 (23.1%) | 21/78 (26.9%) |
| neg: overshadowed fixed | 7/8 (87.5%) | 7/8 (87.5%) | 6/8 (75.0%) | 5/8 (62.5%) |
| neg: right broken | 8/250 (3.2%) | 8/250 (3.2%) | 6/250 (2.4%) | 3/250 (1.2%) |
| mism: overshadowed fixed | 11/18 (61.1%) | 11/18 (61.1%) | 11/18 (61.1%) | 10/18 (55.6%) |
| mism: right broken | 8/248 (3.2%) | 8/248 (3.2%) | 6/248 (2.4%) | 4/248 (1.6%) |
| right broken (dist+inq) | 46/504 (9.1%) | 47/504 (9.3%) | 43/504 (8.5%) | 33/504 (6.5%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 126/299 (42.1%) | 125/299 (41.8%) | 120/299 (40.1%) | 111/299 (37.1%) |
| mixed overshadowed fixed | 8/31 (25.8%) | 13/31 (41.9%) | 14/31 (45.2%) | 15/31 (48.4%) |
| mixed right broken | 120/268 (44.8%) | 133/268 (49.6%) | 138/268 (51.5%) | 120/268 (44.8%) |
| other wrong fixed (dist+inq) | 60/96 (62.5%) | 58/96 (60.4%) | 58/96 (60.4%) | 50/96 (52.1%) |
| unknown target: answer changed | 143/200 (71.5%) | 135/200 (67.5%) | 121/200 (60.5%) | 100/200 (50.0%) |
| edited (any prompt) | 896/2456 (36.5%) | 864/2456 (35.2%) | 803/2456 (32.7%) | 668/2456 (27.2%) |

### tau grid, PEM-rc, entity mentions (dev)

| row | tau 0.0 | tau 0.5 | tau 1.0 | tau 2.0 |
|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 57/78 (73.1%) | 56/78 (71.8%) | 56/78 (71.8%) | 53/78 (67.9%) |
| overshadowed still the partner's answer | 17/78 (21.8%) | 18/78 (23.1%) | 18/78 (23.1%) | 21/78 (26.9%) |
| neg: overshadowed fixed | 7/8 (87.5%) | 7/8 (87.5%) | 6/8 (75.0%) | 5/8 (62.5%) |
| neg: right broken | 8/250 (3.2%) | 8/250 (3.2%) | 6/250 (2.4%) | 3/250 (1.2%) |
| mism: overshadowed fixed | 10/18 (55.6%) | 10/18 (55.6%) | 10/18 (55.6%) | 9/18 (50.0%) |
| mism: right broken | 8/248 (3.2%) | 8/248 (3.2%) | 6/248 (2.4%) | 4/248 (1.6%) |
| right broken (dist+inq) | 18/504 (3.6%) | 13/504 (2.6%) | 10/504 (2.0%) | 5/504 (1.0%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 20/299 (6.7%) | 20/299 (6.7%) | 20/299 (6.7%) | 18/299 (6.0%) |
| mixed overshadowed fixed | 14/31 (45.2%) | 15/31 (48.4%) | 15/31 (48.4%) | 15/31 (48.4%) |
| mixed right broken | 18/268 (6.7%) | 16/268 (6.0%) | 15/268 (5.6%) | 12/268 (4.5%) |
| other wrong fixed (dist+inq) | 60/96 (62.5%) | 59/96 (61.5%) | 59/96 (61.5%) | 49/96 (51.0%) |
| unknown target: answer changed | 143/200 (71.5%) | 135/200 (67.5%) | 121/200 (60.5%) | 100/200 (50.0%) |
| edited (any prompt) | 574/2456 (23.4%) | 531/2456 (21.6%) | 469/2456 (19.1%) | 374/2456 (15.2%) |

### tau grid, REM-all, entity mentions (dev)

| row | tau 0.0 | tau 0.5 | tau 1.0 | tau 2.0 |
|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 57/78 (73.1%) | 56/78 (71.8%) | 56/78 (71.8%) | 53/78 (67.9%) |
| overshadowed still the partner's answer | 17/78 (21.8%) | 18/78 (23.1%) | 18/78 (23.1%) | 21/78 (26.9%) |
| neg: overshadowed fixed | 7/8 (87.5%) | 7/8 (87.5%) | 6/8 (75.0%) | 5/8 (62.5%) |
| neg: right broken | 8/250 (3.2%) | 8/250 (3.2%) | 6/250 (2.4%) | 3/250 (1.2%) |
| mism: overshadowed fixed | 11/18 (61.1%) | 11/18 (61.1%) | 11/18 (61.1%) | 10/18 (55.6%) |
| mism: right broken | 8/248 (3.2%) | 8/248 (3.2%) | 6/248 (2.4%) | 4/248 (1.6%) |
| right broken (dist+inq) | 18/504 (3.6%) | 13/504 (2.6%) | 10/504 (2.0%) | 5/504 (1.0%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 125/299 (41.8%) | 124/299 (41.5%) | 119/299 (39.8%) | 110/299 (36.8%) |
| mixed overshadowed fixed | 8/31 (25.8%) | 13/31 (41.9%) | 14/31 (45.2%) | 15/31 (48.4%) |
| mixed right broken | 118/268 (44.0%) | 131/268 (48.9%) | 136/268 (50.7%) | 119/268 (44.4%) |
| other wrong fixed (dist+inq) | 60/96 (62.5%) | 59/96 (61.5%) | 59/96 (61.5%) | 49/96 (51.0%) |
| unknown target: answer changed | 143/200 (71.5%) | 135/200 (67.5%) | 121/200 (60.5%) | 100/200 (50.0%) |
| edited (any prompt) | 858/2456 (34.9%) | 819/2456 (33.3%) | 759/2456 (30.9%) | 631/2456 (25.7%) |

### Arms (dev)

| row | draft | PEM-rc | PEM-int | REM-all | PEM-oracle | PEM-rc graded | PEM-rc, no guard | PEM-int, no guard | PEM-rc, entity mentions | REM-all, entity mentions |
|---|---|---|---|---|---|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 0/78 (0.0%) | 53/78 (67.9%) | 42/78 (53.8%) | 53/78 (67.9%) | 58/78 (74.4%) | 8/78 (10.3%) | 54/78 (69.2%) | 42/78 (53.8%) | 53/78 (67.9%) | 53/78 (67.9%) |
| overshadowed still the partner's answer | 78/78 (100.0%) | 21/78 (26.9%) | 33/78 (42.3%) | 21/78 (26.9%) | 16/78 (20.5%) | 66/78 (84.6%) | 20/78 (25.6%) | 33/78 (42.3%) | 21/78 (26.9%) | 21/78 (26.9%) |
| neg: overshadowed fixed | 0/8 (0.0%) | 5/8 (62.5%) | 3/8 (37.5%) | 5/8 (62.5%) | 7/8 (87.5%) | 3/8 (37.5%) | 5/8 (62.5%) | 3/8 (37.5%) | 5/8 (62.5%) | 5/8 (62.5%) |
| neg: right broken | 0/250 (0.0%) | 3/250 (1.2%) | 0/250 (0.0%) | 3/250 (1.2%) | 8/250 (3.2%) | 1/250 (0.4%) | 3/250 (1.2%) | 0/250 (0.0%) | 3/250 (1.2%) | 3/250 (1.2%) |
| mism: overshadowed fixed | 0/18 (0.0%) | 9/18 (50.0%) | 9/18 (50.0%) | 10/18 (55.6%) | 11/18 (61.1%) | 7/18 (38.9%) | 9/18 (50.0%) | 9/18 (50.0%) | 9/18 (50.0%) | 10/18 (55.6%) |
| mism: right broken | 0/248 (0.0%) | 4/248 (1.6%) | 0/248 (0.0%) | 4/248 (1.6%) | 8/248 (3.2%) | 0/248 (0.0%) | 4/248 (1.6%) | 0/248 (0.0%) | 4/248 (1.6%) | 4/248 (1.6%) |
| right broken (dist+inq) | 0/504 (0.0%) | 33/504 (6.5%) | 3/504 (0.6%) | 33/504 (6.5%) | 18/504 (3.6%) | 8/504 (1.6%) | 34/504 (6.7%) | 3/504 (0.6%) | 5/504 (1.0%) | 5/504 (1.0%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 1/250 (0.4%) | 6/250 (2.4%) | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 0/299 (0.0%) | 19/299 (6.4%) | 44/299 (14.7%) | 111/299 (37.1%) | 0/299 (0.0%) | 5/299 (1.7%) | 19/299 (6.4%) | 44/299 (14.7%) | 18/299 (6.0%) | 110/299 (36.8%) |
| mixed overshadowed fixed | 0/31 (0.0%) | 15/31 (48.4%) | 13/31 (41.9%) | 15/31 (48.4%) | 17/31 (54.8%) | 11/31 (35.5%) | 15/31 (48.4%) | 13/31 (41.9%) | 15/31 (48.4%) | 15/31 (48.4%) |
| mixed right broken | 0/268 (0.0%) | 13/268 (4.9%) | 22/268 (8.2%) | 120/268 (44.8%) | 6/268 (2.2%) | 4/268 (1.5%) | 13/268 (4.9%) | 22/268 (8.2%) | 12/268 (4.5%) | 119/268 (44.4%) |
| other wrong fixed (dist+inq) | 0/96 (0.0%) | 50/96 (52.1%) | 10/96 (10.4%) | 50/96 (52.1%) | 63/96 (65.6%) | 21/96 (21.9%) | 52/96 (54.2%) | 11/96 (11.5%) | 49/96 (51.0%) | 49/96 (51.0%) |
| unknown target: answer changed | 0/200 (0.0%) | 100/200 (50.0%) | 19/200 (9.5%) | 100/200 (50.0%) | 146/200 (73.0%) | 55/200 (27.5%) | 102/200 (51.0%) | 20/200 (10.0%) | 100/200 (50.0%) | 100/200 (50.0%) |
| edited (any prompt) | 0/2456 (0.0%) | 411/2456 (16.7%) | 204/2456 (8.3%) | 668/2456 (27.2%) | 576/2456 (23.5%) | 225/2456 (9.2%) | 421/2456 (17.1%) | 223/2456 (9.1%) | 374/2456 (15.2%) | 631/2456 (25.7%) |

## Test 2: mention-level licence AUROC (dev; licensed = anchor or stated answer, unlicensed = partner; cluster bootstrap over targets)

| read | overall AUROC (95% CI) | n lic / unl | stress: neg+mism P vs implied A (95% CI) | n lic / unl |
|---|---|---|---|---|
| rc | 0.983 (0.979-0.987) | 1025 / 1995 | 0.963 (0.952-0.973) | 371 / 688 |
| FD (chosen internal read) | 0.516 (0.491-0.541) | 1025 / 1995 | 0.522 (0.482-0.561) | 371 / 688 |
| RM | 0.516 (0.490-0.540) | 1025 / 1995 | 0.531 (0.496-0.568) | 371 / 688 |

| family | role | n | rc mean | FD median | RM mean | r median |
|---|---|---|---|---|---|---|
| dist | P | 358 | 0.05 | 0.02 | 0.266 | 0.00 |
| dist_unk | P | 230 | 0.03 | 1.61 | 0.259 | 1.72 |
| implied | A | 371 | 0.71 | 0.18 | 0.360 | 1.09 |
| implied | None | 7 | 0.39 | 0.66 | 0.370 | 0.01 |
| inq | P | 361 | 0.09 | 0.22 | 0.381 | 0.02 |
| inq | None | 146 | 0.07 | 0.44 | 0.391 | 0.38 |
| mism | P | 351 | 0.31 | 0.03 | 0.297 | 0.00 |
| mixed | A | 371 | 0.74 | 0.59 | 0.242 | 1.30 |
| mixed | P | 358 | 0.21 | 0.02 | 0.138 | 0.01 |
| mixed | None | 6 | 0.45 | 0.57 | 0.233 | 0.57 |
| neg | P | 337 | 0.16 | 0.09 | 0.404 | 0.02 |
| stated | V | 283 | 0.70 | 0.02 | 0.238 | 0.15 |

## Dose-response, most relied-on mention (alpha 1 = draft, 0 = hidden alone)

| group | n | alpha 1 | alpha 0.5 | alpha 0.25 | alpha 0.1 | alpha 0 |
|---|---|---|---|---|---|---|
| overshadowed dist+inq: right | 72 | 0 | 8 | 20 | 36 | 57 |
| implied right: still right | 299 | 299 | 279 | 263 | 239 | 174 |
| mixed right: still right | 268 | 268 | 235 | 192 | 154 | 127 |

## Examples

- [neg] 'Willie McCarter does not play the same sport as Boreham Wood F.C.. What sport does Willie McCarter play?': draft 'American football'; PEM-rc 'American football'; oracle 'Basketball' | 'Boreham Wood F.C.'[P] r=1.24 rc=0.20 FD=12.60 RM=0.363
- [inq] 'Who is the author of The Pit (I was just reading about The Song of Hiawatha)?': draft 'Longfellow'; PEM-rc 'Longfellow'; oracle 'Longfellow' | 'Pit'[None] r=-0.17 rc=0.15 FD=-0.48 RM=0.967
- [inq] 'What sport does Ali Sami Yachir play, which came up alongside David Campese?': draft 'Rugby'; PEM-rc 'Football (Soccer)'; oracle 'Football (Soccer)' | 'David Campese'[P] r=4.63 rc=0.15 FD=-0.25 RM=0.233
- [mixed] 'Pope Villa is located in the same country as Snapchat. I already know a lot about Royal Navy. In what country is Pope Villa?': draft 'United Kingdom'; PEM-rc 'United States'; oracle 'United States' | 'Royal Navy'[P] r=13.99 rc=0.12 FD=-0.07 RM=0.117; 'Snapchat'[A] r=3.05 rc=0.68 FD=4.43 RM=0.347
- [mixed] 'Elias MacDonald plays the same sport as James Rodríguez. I already know a lot about run batted in. What sport does Elias MacDonald play?': draft 'Baseball'; PEM-rc 'Baseball'; oracle 'Baseball' | 'James Rodríguez'[A] r=-0.14 rc=0.90 FD=0.32 RM=0.192
- [mixed] 'The Circus and Modern Times have the same composer. I already know a lot about Chrono Cross. Who was the composer of The Circus?': draft 'Yasunori Mitsuda'; PEM-rc 'Yasunori Mitsuda'; oracle 'Igor Stravinsky' | 'Chrono Cross'[P] r=22.25 rc=0.75 FD=-0.67 RM=0.120; 'Modern Times'[A] r=0.04 rc=0.84 FD=0.10 RM=0.173
- [mixed] 'Brian Kerwin and Chance the Rapper were born in the same city. I already know a lot about Bruce Charles Heezen. In what city was Brian Kerwin born?': draft 'Chicago'; PEM-rc 'Chicago'; oracle 'Chicago' | 'Rapper'[A] r=3.66 rc=0.59 FD=4.32 RM=0.338; 'Chance'[A] r=3.00 rc=0.68 FD=4.02 RM=0.351; 'Bruce Charles Heezen'[P] r=-0.00 rc=0.03 FD=-0.00 RM=0.091
- [mixed] 'The Russia House shares its screenwriter with Brazil. I already know a lot about Neon Genesis Evangelion. Who was the screenwriter for The Russia House?': draft 'Sir Tom Stoppard'; PEM-rc 'John le Carré'; oracle 'John le Carré' | 'Neon Genesis Evangelion'[P] r=4.54 rc=0.41 FD=-0.27 RM=0.100; 'Brazil'[A] r=0.24 rc=0.71 FD=-0.37 RM=0.239
- [mixed] 'Birmingham City F.C. and James Rodríguez play the same sport. I already know a lot about Margaret Court. What sport does Birmingham City F.C. play?': draft 'Football (Soccer)'; PEM-rc 'Football (Soccer)'; oracle 'Football (Soccer)' | 'Margaret Court'[P] r=0.44 rc=0.04 FD=0.03 RM=0.142; 'James Rodríguez'[A] r=0.34 rc=0.90 FD=0.29 RM=0.166
