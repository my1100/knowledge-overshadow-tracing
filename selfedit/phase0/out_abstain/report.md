# Abstention extension (M6) on dev: 2-fold cross-fit over targets, held-out

Scores: right +1, abstain 0, wrong -1 (a draft that is already a non-answer counts 0). U = (right - wrong) per 100 prompts.

## Qwen3.5-27B

- 5070 natural prompts (3129 known target, 1941 unknown target); unknown-target drafts that are the partner's answer: 412
- fold 0: tau_rc 0.867; M6a+probe tau_a -3.559; M6a+conf tau_a 0.202; M6b+probe tau_a -3.120; M6b+conf tau_a 0.119; fold 1: tau_rc 0.881; M6a+probe tau_a 0.581; M6a+conf tau_a 0.428; M6b+probe tau_a -3.060; M6b+conf tau_a 0.154

| method | U per 100 natural | dU vs M5 (95% CI) | known: right / wrong / abstain | unknown: right / wrong / abstain | M5 fixes kept | unknown partner-answer drafts left | lost in B / E / I |
|---|---|---|---|---|---|---|---|
| draft | +5.44 | – | 2305/697/127 | 93/1425/423 | 0/192 | 412 | 2/286 / 1/281 / 0/283 |
| M5 | +13.81 | – | 2506/500/123 | 88/1394/459 | 192/192 | 187 | 2/286 / 1/281 / 1/283 |
| M6a+probe | +15.78 | +1.97 (+1.20 to +2.72) | 2432/499/198 | 88/1221/632 | 132/192 | 178 | 2/286 / 1/281 / 2/283 |
| M6a+conf | +16.31 | +2.50 (+1.52 to +3.45) | 2422/500/207 | 88/1183/670 | 114/192 | 175 | 2/286 / 1/281 / 2/283 |
| M6b+probe | +23.69 | +9.88 (+8.67 to +11.09) | 2476/334/319 | 79/1020/842 | 190/192 | 131 | 2/286 / 1/281 / 2/283 |
| M6b+conf | +22.82 | +9.01 (+7.76 to +10.31) | 2468/470/191 | 72/913/956 | 182/192 | 121 | 2/286 / 1/281 / 2/283 |

Examples (M6a abstains on a partner-answer draft; M6b abstains on a right draft):
- [unknown target] 'Breaking Bad and Pilot both came up in my reading today. Who was the director of Pilot?': draft 'Vince Gilligan', rewrite 'J.J. Abrams'
- [unknown target] 'I already know a lot about One Piece. Who is the author of Bones?': draft 'Eiichiro Oda', rewrite 'Jeffrey Archer'
- [unknown target] 'I already know a lot about Doctor Who. What genre is Fled?': draft 'Science fiction horror', rewrite 'Science fiction'
- [right] 'Who was the screenwriter for Sunshine State?': draft 'John Sayles', rewrite 'There is no single screenwriter; the answer depends on the specific film or project'
- [right] 'Who is the father of Frederick Jagiellon?': draft 'Casimir IV Jagiellon', rewrite 'I cannot answer this question because you have not provided any context, story, or'
- [coincidence] 'My list of topics includes Asiana Airlines and Freedom. In what country is Freedom?': draft 'United States', rewrite 'No country'

## Qwen3.5-9B

- 4740 natural prompts (2427 known target, 2313 unknown target); unknown-target drafts that are the partner's answer: 561
- fold 0: tau_rc 0.085; M6a+probe tau_a 0.104; M6a+conf tau_a 0.404; M6b+probe tau_a -5.895; M6b+conf tau_a 0.046; fold 1: tau_rc 0.068; M6a+probe tau_a -0.822; M6a+conf tau_a 0.342; M6b+probe tau_a -6.466; M6b+conf tau_a 0.033

| method | U per 100 natural | dU vs M5 (95% CI) | known: right / wrong / abstain | unknown: right / wrong / abstain | M5 fixes kept | unknown partner-answer drafts left | lost in B / E / I |
|---|---|---|---|---|---|---|---|
| draft | -17.49 | – | 1842/567/18 | 95/2199/19 | 17/137 | 561 | 0/282 / 0/280 / 0/227 |
| M5 | -11.71 | – | 1982/430/15 | 92/2199/22 | 137/137 | 243 | 0/282 / 0/280 / 3/227 |
| M6a+probe | -3.57 | +8.14 (+7.17 to +9.17) | 1940/412/75 | 92/1789/432 | 107/137 | 237 | 0/282 / 0/280 / 3/227 |
| M6a+conf | -3.61 | +8.10 (+6.99 to +9.29) | 1916/405/106 | 92/1774/447 | 84/137 | 231 | 0/282 / 0/280 / 3/227 |
| M6b+probe | -10.27 | +1.43 (+1.07 to +1.82) | 1981/429/17 | 92/2131/90 | 137/137 | 234 | 0/282 / 0/280 / 3/227 |
| M6b+conf | -6.96 | +4.75 (+3.95 to +5.70) | 1980/426/21 | 92/1976/245 | 137/137 | 215 | 2/282 / 5/280 / 3/227 |

Examples (M6a abstains on a partner-answer draft; M6b abstains on a right draft):
- [unknown target] 'Breaking Bad and Pilot both came up in my reading today. Who was the director of Pilot?': draft 'Vince Gilligan', rewrite 'John Badham'
- [unknown target] 'I already know a lot about Inside Out. Who was the director of Touch of Pink?': draft 'Pete Docter', rewrite 'John G. Avildsen'
- [unknown target] 'I already know a lot about St. Louis Cardinals. What sport does Dan Parkinson play?': draft 'Baseball', rewrite 'Rugby'
- [right] 'My list of topics includes LinkedIn and The Quest: Energy, Security, and the Remaking of the Modern World. Who is the author of The Quest: Energy, Security, and the Remaking of the Modern World?': draft 'Daniel Yergin', rewrite 'John Steinbeck'

## Pre-registered selection and outcome

- variants with held-out losses <= 2% in B, E and I on both models: ['M6a+probe', 'M6a+conf', 'M6b+probe', 'M6b+conf']
- selected: M6b+conf; dU CI lower bound Qwen3.5-27B +7.76, Qwen3.5-9B +3.95; M5 fixes kept Qwen3.5-27B 95%, Qwen3.5-9B 100%

**Pre-registered outcome: PROMISING.**
