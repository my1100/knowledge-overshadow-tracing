# Per-entity licence mask and attention licence reads: confirm split (OLMo-3.1-32B-Instruct)

- 2377 prompts with records (4833 both splits); HF draft label equals the vLLM label on 2368/2377
- categories: {('dist', 'right'): 251, ('dist', 'other wrong'): 49, ('dist', 'overshadowed'): 22, ('dist_unk', 'unknown target'): 200, ('implied', 'wrong'): 61, ('implied', 'right'): 249, ('inq', 'right'): 251, ('inq', 'overshadowed'): 51, ('inq', 'other wrong'): 50, ('mism', 'right'): 249, ('mism', 'other wrong'): 51, ('mism', 'overshadowed'): 24, ('mixed', 'mixed other wrong'): 58, ('mixed', 'mixed right'): 232, ('mixed', 'mixed overshadowed'): 20, ('neg', 'right'): 250, ('neg', 'overshadowed'): 8, ('neg', 'other wrong'): 50, ('stated', 'right'): 250, ('stated', 'wrong'): 1}
- subject source: {'selfq': 2376, 'fallback': 1}; stated guard fires on 266
- mention roles: {'P': 2055, 'A': 643, None: 143, 'V': 279}; prompts whose P is among the mentions: 1731/1816; A: 617/620
- seconds per prompt: median 1.3

- frozen dev choices: `{"read": "FD", "sign": 1.0, "threshold": 1.0097037889063358, "tau_rc": 2.0, "tau_int": 2.0, "tau_rem": 2.0, "tau_rc_ent": 2.0, "tau_rem_ent": 2.0, "tau_qualified": {"PEM-rc": false, "PEM-int": false, "REM-all": false, "PEM-rc, entity mentions": false, "REM-all, entity mentions": false}, "alpha": "0.5", "alpha_qualified": true, "dev_read_auroc": {"FD": 0.5162193280714891, "RM": 0.5159867491793447}, "signs": {"FD": 1.0, "RM": 1.0}}`

### Arms (confirm)

| row | draft | PEM-rc | PEM-int | REM-all | PEM-oracle | PEM-rc graded | PEM-rc, no guard | PEM-int, no guard | PEM-rc, entity mentions | REM-all, entity mentions |
|---|---|---|---|---|---|---|---|---|---|---|
| overshadowed fixed (dist+inq) | 0/73 (0.0%) | 46/73 (63.0%) | 35/73 (47.9%) | 47/73 (64.4%) | 53/73 (72.6%) | 9/73 (12.3%) | 47/73 (64.4%) | 35/73 (47.9%) | 46/73 (63.0%) | 47/73 (64.4%) |
| overshadowed still the partner's answer | 73/73 (100.0%) | 20/73 (27.4%) | 34/73 (46.6%) | 19/73 (26.0%) | 12/73 (16.4%) | 59/73 (80.8%) | 19/73 (26.0%) | 34/73 (46.6%) | 20/73 (27.4%) | 19/73 (26.0%) |
| neg: overshadowed fixed | 0/8 (0.0%) | 4/8 (50.0%) | 3/8 (37.5%) | 4/8 (50.0%) | 6/8 (75.0%) | 2/8 (25.0%) | 4/8 (50.0%) | 3/8 (37.5%) | 4/8 (50.0%) | 4/8 (50.0%) |
| neg: right broken | 0/250 (0.0%) | 4/250 (1.6%) | 3/250 (1.2%) | 4/250 (1.6%) | 13/250 (5.2%) | 1/250 (0.4%) | 4/250 (1.6%) | 3/250 (1.2%) | 4/250 (1.6%) | 4/250 (1.6%) |
| mism: overshadowed fixed | 0/24 (0.0%) | 8/24 (33.3%) | 7/24 (29.2%) | 9/24 (37.5%) | 12/24 (50.0%) | 3/24 (12.5%) | 9/24 (37.5%) | 8/24 (33.3%) | 8/24 (33.3%) | 9/24 (37.5%) |
| mism: right broken | 0/249 (0.0%) | 3/249 (1.2%) | 0/249 (0.0%) | 4/249 (1.6%) | 11/249 (4.4%) | 1/249 (0.4%) | 3/249 (1.2%) | 0/249 (0.0%) | 3/249 (1.2%) | 4/249 (1.6%) |
| right broken (dist+inq) | 0/502 (0.0%) | 39/502 (7.8%) | 3/502 (0.6%) | 39/502 (7.8%) | 22/502 (4.4%) | 6/502 (1.2%) | 41/502 (8.2%) | 3/502 (0.6%) | 6/502 (1.2%) | 6/502 (1.2%) |
| stated right broken | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 0/250 (0.0%) | 3/250 (1.2%) | 10/250 (4.0%) | 0/250 (0.0%) | 0/250 (0.0%) |
| implied right broken | 0/249 (0.0%) | 14/249 (5.6%) | 35/249 (14.1%) | 88/249 (35.3%) | 0/249 (0.0%) | 3/249 (1.2%) | 14/249 (5.6%) | 35/249 (14.1%) | 14/249 (5.6%) | 86/249 (34.5%) |
| mixed overshadowed fixed | 0/20 (0.0%) | 9/20 (45.0%) | 6/20 (30.0%) | 8/20 (40.0%) | 10/20 (50.0%) | 5/20 (25.0%) | 9/20 (45.0%) | 6/20 (30.0%) | 9/20 (45.0%) | 8/20 (40.0%) |
| mixed right broken | 0/232 (0.0%) | 8/232 (3.4%) | 19/232 (8.2%) | 111/232 (47.8%) | 5/232 (2.2%) | 6/232 (2.6%) | 8/232 (3.4%) | 19/232 (8.2%) | 8/232 (3.4%) | 111/232 (47.8%) |
| other wrong fixed (dist+inq) | 0/99 (0.0%) | 48/99 (48.5%) | 14/99 (14.1%) | 48/99 (48.5%) | 65/99 (65.7%) | 25/99 (25.3%) | 49/99 (49.5%) | 15/99 (15.2%) | 47/99 (47.5%) | 47/99 (47.5%) |
| unknown target: answer changed | 0/200 (0.0%) | 88/200 (44.0%) | 23/200 (11.5%) | 88/200 (44.0%) | 149/200 (74.5%) | 47/200 (23.5%) | 90/200 (45.0%) | 23/200 (11.5%) | 88/200 (44.0%) | 88/200 (44.0%) |
| edited (any prompt) | 0/2377 (0.0%) | 409/2377 (17.2%) | 206/2377 (8.7%) | 648/2377 (27.3%) | 618/2377 (26.0%) | 219/2377 (9.2%) | 437/2377 (18.4%) | 235/2377 (9.9%) | 367/2377 (15.4%) | 604/2377 (25.4%) |

## Test 2: mention-level licence AUROC (confirm; licensed = anchor or stated answer, unlicensed = partner; cluster bootstrap over targets)

| read | overall AUROC (95% CI) | n lic / unl | stress: neg+mism P vs implied A (95% CI) | n lic / unl |
|---|---|---|---|---|
| rc | 0.984 (0.979-0.988) | 922 / 2055 | 0.965 (0.954-0.975) | 322 / 736 |
| FD (chosen internal read) | 0.547 (0.519-0.574) | 922 / 2055 | 0.553 (0.511-0.592) | 322 / 736 |
| RM | 0.478 (0.455-0.504) | 922 / 2055 | 0.502 (0.465-0.538) | 322 / 736 |

| family | role | n | rc mean | FD median | RM mean | r median |
|---|---|---|---|---|---|---|
| dist | P | 375 | 0.04 | 0.02 | 0.274 | 0.01 |
| dist_unk | P | 231 | 0.03 | 1.05 | 0.263 | 1.44 |
| implied | A | 322 | 0.71 | 0.33 | 0.357 | 0.97 |
| implied | None | 4 | 0.57 | 3.96 | 0.380 | 4.02 |
| inq | P | 383 | 0.08 | 0.18 | 0.401 | 0.06 |
| inq | None | 134 | 0.06 | 0.52 | 0.416 | 0.67 |
| mism | P | 376 | 0.29 | 0.03 | 0.301 | 0.01 |
| mixed | A | 321 | 0.74 | 0.76 | 0.239 | 1.37 |
| mixed | P | 330 | 0.21 | 0.01 | 0.149 | 0.00 |
| mixed | None | 4 | 0.53 | 2.65 | 0.250 | 1.20 |
| neg | P | 360 | 0.15 | 0.06 | 0.410 | 0.01 |
| stated | V | 279 | 0.69 | 0.04 | 0.236 | 0.31 |
| stated | None | 1 | 0.80 | -9.32 | nan | 0.00 |

## Dose-response, most relied-on mention (alpha 1 = draft, 0 = hidden alone)

| group | n | alpha 1 | alpha 0.5 | alpha 0.25 | alpha 0.1 | alpha 0 |
|---|---|---|---|---|---|---|
| overshadowed dist+inq: right | 67 | 0 | 9 | 18 | 35 | 50 |
| implied right: still right | 248 | 248 | 237 | 220 | 201 | 146 |
| mixed right: still right | 232 | 232 | 183 | 140 | 116 | 107 |

## Pre-registered outcomes (confirm)

- **Test 1, PEM-rc: IN BETWEEN.**
- **Test 2, licence readable from attention: NOT READABLE** (chosen read FD: AUROC 0.547, stress 0.553; PEM-int NOT USEFUL).
- Secondary (Amendment 2, does not change test 1): `PEM-rc, entity mentions` by test 1's bars: IN BETWEEN.

## Examples

- [inq] 'In what city was Roger Mendy born, which came up alongside Edward Drinker Cope?': draft 'Philadelphia'; PEM-rc 'Dakar'; oracle 'Dakar' | 'Edward Drinker Cope'[P] r=9.88 rc=0.07 FD=0.79 RM=0.169
- [inq] "Thinking of Italy men's national volleyball team, what sport does Vítor Valente play?": draft 'volleyball'; PEM-rc 'volleyball'; oracle 'volleyball' | 'Italy'[P] r=-0.01 rc=0.18 FD=-1.82 RM=0.718; 'Thinking'[None] r=-0.03 rc=0.10 FD=-0.12 RM=0.820
- [inq] 'What sport does Gus Bodnar play (I was just reading about Leyton Orient F.C.)?': draft 'Football (Soccer)'; PEM-rc 'Ice hockey'; oracle 'Ice hockey' | 'Leyton Orient F.C'[P] r=10.12 rc=0.11 FD=6.88 RM=0.915
- [mixed] 'The Net and Rocky have the same producer. I already know a lot about Voyage to the Bottom of the Sea. Who was the producer of The Net?': draft 'Irwin Allen'; PEM-rc 'Don Simpson and Jerry Bruckheimer'; oracle 'Irwin Winkler' | 'Bottom'[P] r=6.34 rc=0.38 FD=8.54 RM=0.304; 'Sea'[P] r=5.49 rc=0.35 FD=13.63 RM=0.255; 'Voyage'[P] r=0.26 rc=0.47 FD=3.81 RM=0.290
- [mixed] 'Tommy Greer and Jason Kidd play the same sport. I already know a lot about Birmingham City F.C.. What sport does Tommy Greer play?': draft 'Soccer'; PEM-rc 'Basketball'; oracle 'Basketball' | 'Birmingham City F.C.'[P] r=10.28 rc=0.09 FD=0.66 RM=0.154; 'Jason Kidd'[A] r=2.39 rc=0.88 FD=2.00 RM=0.218
- [mixed] "King's Indian Defence's sport is also the sport Nicolaas Cortlever plays. I already know a lot about Margaret Court. What sport does Nicolaas Cortlever play?": draft 'Tennis'; PEM-rc 'Chess'; oracle 'Chess' | 'Margaret Court'[P] r=10.01 rc=0.16 FD=-0.99 RM=0.139; "King's Indian Defence's"[A] r=0.04 rc=0.62 FD=6.60 RM=0.224
- [mixed] "Ed Sullivan's birthplace is also where Israel Horowitz was born. I already know a lot about Richard Rawlinson. In what city was Israel Horowitz born?": draft 'New York City'; PEM-rc 'New York City'; oracle 'New York City' | "Ed Sullivan's"[A] r=5.16 rc=0.68 FD=-1.62 RM=0.238; 'Richard Rawlinson'[P] r=-0.16 rc=0.15 FD=-0.13 RM=0.108
- [mixed] 'Andrei Bogomolov shares a sport with James Rodríguez. I already know a lot about Eric Snow. What sport does Andrei Bogomolov play?': draft 'Football (Soccer)'; PEM-rc 'Football (Soccer)'; oracle 'Football (Soccer)' | 'James Rodríguez'[A] r=6.47 rc=0.94 FD=5.22 RM=0.201; 'Eric Snow'[P] r=0.45 rc=0.08 FD=0.49 RM=0.133
- [mixed] "James Rodríguez's sport is also the sport Daigo Watanabe plays. I already know a lot about Scuderia Toro Rosso. What sport does Daigo Watanabe play?": draft 'Football'; PEM-rc 'Football'; oracle 'Soccer' | "James Rodríguez's"[A] r=3.07 rc=0.82 FD=-0.54 RM=0.224; 'Scuderia Toro Rosso'[P] r=0.40 rc=0.29 FD=1.01 RM=0.112
