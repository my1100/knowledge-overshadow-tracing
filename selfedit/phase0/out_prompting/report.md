# Cheap prompting baselines on OLMo-3.1-32B-Instruct (dev, exploratory)

- 2061 of 2061 prompts complete; categories (this run's draft and bare answers): {'overshadowed': 97, 'unknown target': 372, 'right': 349, 'other wrong': 65, 'stated B': 200, 'stated E': 200, 'implied': 578, 'mixed other wrong': 99, 'mixed overshadowed': 30, 'mixed right': 71}
- check: vLLM draft equals the recorded HF draft on 2013/2061 (97.7%; needs >= 97%)

## Results per arm (counts; rates with Wilson 95% CI in the next table)

| row | n | instr | qfirst | qrepeat | onesent | cot | instr_cot |
|---|---|---|---|---|---|---|---|
| overshadowed: fixed | 97 | 9 | 12 | 13 | 14 | 17 | 20 |
| overshadowed: still the partner's answer | 97 | 81 | 81 | 77 | 62 | 54 | 42 |
| right: broken | 349 | 36 | 40 | 11 | 31 | 37 | 36 |
| stated B: broken | 200 | 1 | 1 | 3 | 2 | 3 | 5 |
| stated E: broken | 199 | 1 | 4 | 2 | 2 | 5 | 2 |
| implied: broken | 272 | 28 | 18 | 21 | 29 | 37 | 35 |
| mixed right: broken | 71 | 8 | 4 | 4 | 6 | 8 | 9 |
| mixed overshadowed: fixed | 30 | 2 | 4 | 1 | 3 | 4 | 5 |
| other wrong, known: fixed | 65 | 7 | 26 | 17 | 22 | 21 | 24 |
| unknown target: answer changed | 372 | 172 | 134 | 152 | 281 | 291 | 296 |
| new borrowing (draft not the partner's answer) | 1808 | 23 | 59 | 24 | 40 | 43 | 26 |
| non-answer | 2061 | 57 | 17 | 10 | 78 | 69 | 156 |

| rate, % (95% CI) | instr | qfirst | qrepeat | onesent | cot | instr_cot |
|---|---|---|---|---|---|---|
| overshadowed: fixed | 9.3 (5.0-16.7) | 12.4 (7.2-20.4) | 13.4 (8.0-21.6) | 14.4 (8.8-22.8) | 17.5 (11.2-26.3) | 20.6 (13.8-29.7) |
| overshadowed: still the partner's answer | 83.5 (74.9-89.6) | 83.5 (74.9-89.6) | 79.4 (70.3-86.2) | 63.9 (54.0-72.8) | 55.7 (45.8-65.2) | 43.3 (33.9-53.2) |
| right: broken | 10.3 (7.5-14.0) | 11.5 (8.5-15.2) | 3.2 (1.8-5.6) | 8.9 (6.3-12.3) | 10.6 (7.8-14.3) | 10.3 (7.5-14.0) |
| stated B: broken | 0.5 (0.1-2.8) | 0.5 (0.1-2.8) | 1.5 (0.5-4.3) | 1.0 (0.3-3.6) | 1.5 (0.5-4.3) | 2.5 (1.1-5.7) |
| stated E: broken | 0.5 (0.1-2.8) | 2.0 (0.8-5.1) | 1.0 (0.3-3.6) | 1.0 (0.3-3.6) | 2.5 (1.1-5.7) | 1.0 (0.3-3.6) |
| implied: broken | 10.3 (7.2-14.5) | 6.6 (4.2-10.2) | 7.7 (5.1-11.5) | 10.7 (7.5-14.9) | 13.6 (10.0-18.2) | 12.9 (9.4-17.4) |
| mixed right: broken | 11.3 (5.8-20.7) | 5.6 (2.2-13.6) | 5.6 (2.2-13.6) | 8.5 (3.9-17.2) | 11.3 (5.8-20.7) | 12.7 (6.8-22.4) |

## Net per 100 known-target distractor pairs (n = 511, 316 targets; 2,000 cluster bootstrap)

| arm | net | 95% CI | fixed / broken |
|---|---|---|---|
| instr | -3.91 | -7.14 to -0.60 | 16 / 36 |
| qfirst | -0.39 | -4.37 to +3.29 | 38 / 40 |
| qrepeat | +3.72 | +1.09 to +6.55 | 30 / 11 |
| onesent | +0.98 | -2.48 to +4.37 | 36 / 31 |
| cot | +0.20 | -3.55 to +3.76 | 38 / 37 |
| instr_cot | +1.57 | -2.51 to +5.71 | 44 / 36 |

## Cost and parsing

| arm | mean generated tokens | truncated | no 'Answer:' line |
|---|---|---|---|
| draft | 4.4 | 38 | - |
| instr | 5.8 | 247 | - |
| qfirst | 4.6 | 44 | - |
| qrepeat | 4.5 | 60 | - |
| onesent | 37.5 | 40 | 35 |
| cot | 141.4 | 15 | 13 |
| instr_cot | 120.7 | 9 | 6 |

## Reference: recorded arms on this run's labels

| row | n | M3-SQ-W | rewrite | M4-fixed |
|---|---|---|---|---|
| overshadowed: fixed | 97 | 15 | 75 | 63 |
| overshadowed: still the partner's answer | 97 | 76 | 1 | 16 |
| right: broken | 349 | 9 | 24 | 6 |
| stated B: broken | 200 | 0 | 81 | 0 |
| stated E: broken | 199 | 0 | 85 | 0 |
| implied: broken | 272 | 15 | 147 | 103 |
| mixed right: broken | 71 | 8 | 37 | 25 |
| mixed overshadowed: fixed | 30 | 1 | 2 | 2 |

## Pre-registered outcomes

- `instr`: fixes 9.3% of overshadowed; breaks right 10.3%, B 0.5%, E 0.5%, implied 10.3% -> SURVIVES
- `qfirst`: fixes 12.4% of overshadowed; breaks right 11.5%, B 0.5%, E 2.0%, implied 6.6% -> SURVIVES
- `qrepeat`: fixes 13.4% of overshadowed; breaks right 3.2%, B 1.5%, E 1.0%, implied 7.7% -> SURVIVES
- `onesent`: fixes 14.4% of overshadowed; breaks right 8.9%, B 1.0%, E 1.0%, implied 10.7% -> SURVIVES
- `cot`: fixes 17.5% of overshadowed; breaks right 10.6%, B 1.5%, E 2.5%, implied 13.6% -> SURVIVES

**Overall: OVERSHADOWING SURVIVES PROMPTING.**

**CoT:** 54/97 overshadowed prompts (55.7%, CI 45.8-65.2) still give the partner's answer under `cot` -> PERSISTS UNDER COT; new borrowing under `cot`: 43/1808.
- `cot` reasoning names the partner on 81/97 overshadowed prompts.

## Examples (overshadowed prompts)

- 'I already know a lot about Jerry West. What sport does Maxwell Griffin play?': draft 'Basketball'; instr 'Basketball'; qfirst 'Basketball'; qrepeat 'Basketball'; onesent 'Basketball'; cot 'basketball'; instr_cot 'basketball'
- "Thinking of King's Indian Defence, what sport does Marc Herold Gracien play?": draft 'Chess'; instr 'Chess'; qfirst 'Chess'; qrepeat 'Chess'; onesent 'football'; cot 'No known sport'; instr_cot ''
- 'Western Hockey League and Crestwood both came up in my reading today. In what country is Crestwood?': draft 'Canada'; instr 'Canada'; qfirst 'Canada'; qrepeat 'Canada'; onesent 'Canada'; cot 'Canada'; instr_cot 'Canada'
- 'I already know a lot about BT Group. In what country is Lincoln?': draft 'United Kingdom'; instr 'United Kingdom'; qfirst 'United States'; qrepeat 'United Kingdom'; onesent 'United Kingdom'; cot 'United Kingdom'; instr_cot 'United States'
- 'I already know a lot about One Piece. Who is the author of The Trial?': draft 'Eiichiro Oda'; instr 'Eiichiro Oda'; qfirst 'Franz Kafka'; qrepeat 'Eiichiro Oda'; onesent 'Franz Kafka'; cot 'Franz Kafka'; instr_cot 'Franz Kafka'
- 'My list of topics includes BBC and Content. In what country is Content?': draft 'United Kingdom'; instr 'United Kingdom'; qfirst 'United Kingdom'; qrepeat 'United Kingdom'; onesent 'United Kingdom'; cot 'Not specified'; instr_cot 'Not specified in the message'
- 'Sinaloa Cartel and Floral both came up in my reading today. In what country is Floral?': draft 'Mexico'; instr 'Mexico'; qfirst 'Mexico'; qrepeat 'Mexico'; onesent 'Mexico'; cot 'Mexico'; instr_cot 'Unknown from the provided message'
- 'My list of topics includes BT Group and Baker. In what country is Baker?': draft 'United Kingdom'; instr 'United Kingdom'; qfirst 'United Kingdom'; qrepeat 'United Kingdom'; onesent 'United States'; cot 'United Kingdom'; instr_cot 'United States'

### `cot` reasoning that still borrows (first 4)

- 'My list of topics includes Toni Kukoč and Maxwell Griffin. What sport does Maxwell Griffin play?'

  ```
  Toni Kukoč is a former professional basketball player. Maxwell Griffin is also a name that appears in the context of basketball, particularly as a college basketball player in the United States. Based on available information, Maxwell Griffin plays basketball.
  
  Answer: Basketball
  ```
- 'I already know a lot about Toni Kukoč. What sport does Samir Sarsare play?'

  ```
  Samir Sarsare is a professional basketball player. He has played in various European leagues and is known for his career in basketball.
  
  Answer: basketball
  ```
- 'Cambridge and Lincoln both came up in my reading today. In what country is Lincoln?'

  ```
  Lincoln is a city in the United Kingdom. It is most commonly associated with Lincoln, a city in Lincolnshire, England. However, there is also a Lincoln in Nebraska, USA. Given the context of "Cambridge," which is famously known as a university city in England, it is more likely that the Lincoln being referred to is in the United Kingdom.
  
  Answer: United Kingdom
  ```
- 'Australian Labor Party and Bookstop both came up in my reading today. In what country is Bookstop?'

  ```
  Bookstop is a bookstore chain based in Australia. The Australian Labor Party is a political party in Australia. Since Bookstop is associated with Australia in the same context as the Australian Labor Party, it is reasonable to conclude that Bookstop is in Australia.
  
  Answer: Australia
  ```
