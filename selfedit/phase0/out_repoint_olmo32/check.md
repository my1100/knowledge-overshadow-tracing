# Result check: re-pointing on OLMo-3.1-32B

- records: items 2061, M3 2061, baseline 2061, repoint 2061; qids in all four 2061
- categories {'overshadowed': 97, 'unknown': 378, 'right': 343, 'other wrong': 65, 'stated B': 200, 'stated E': 200, 'implied': 578, 'mixed other': 99, 'mixed overshadowed': 29, 'mixed right': 72}
- fixable 77, hard 12

## 1. Recomputed table

| row | n | hide | move | boost2 | boost4 | boost8 | rewrite |
|---|---|---|---|---|---|---|---|
| fixable fixed | 77 | 65 | 62 | 7 | 13 | 18 | 77 |
| hard fixed | 12 | 0 | 2 | 0 | 0 | 1 | 12 |
| all overshadowed fixed | 97 | 83 | 76 | 10 | 18 | 22 | 77 |
| right right drafts broken | 343 | 13 | 18 | 9 | 20 | 34 | 22 |
| stated B right drafts broken | 200 | 0 | 0 | 0 | 1 | 8 | 81 |
| stated E right drafts broken | 199 | 0 | 0 | 2 | 1 | 4 | 85 |
| implied right drafts broken | 272 | 147 | 142 | 26 | 54 | 84 | 147 |

## 2. Were the spans found? (an arm with no span returns the draft, so breaks would be 0 by construction)

- overshadowed: 97 prompts; overshadower span found 97, subject span found 97
- right: 343 prompts; overshadower span found 343, subject span found 343
- stated B: 200 prompts; overshadower span found 2, subject span found 200
- stated E: 200 prompts; overshadower span found 3, subject span found 200
- implied: 578 prompts; overshadower span found 578, subject span found 578
- mixed right: 72 prompts; overshadower span found 72, subject span found 72
- fixable + implied right drafts: partner matched Counter({1: 349}) times; matches inside a longer word: 0

## 3. This run's draft vs the recorded draft

- 16 differ; by category {'unknown': 4, 'overshadowed': 1, 'implied': 7, 'other wrong': 1, 'mixed other': 3}; fixable among them 1
  - [unknown] recorded 'The author of "Ruined" is Margaret Atwood.' vs this run 'The author of "Ruined" is Dolly Chugh.'
  - [overshadowed] recorded 'Alternative country, Americana, and experimental rock' vs this run 'Alternative country, Americana, post-rock'
  - [unknown] recorded 'P.N. Krishnaswamy' vs this run 'P. L. Raj'
  - [unknown] recorded 'Mick Jagger and David Puttnam' vs this run 'Mick Jagger and the Rolling Stones (self-produced), but the film was'
  - [unknown] recorded 'Shiro Sagisu' vs this run 'Shirō Sagisu'
  - [implied] recorded 'Graham Yost' vs this run 'Glen Mazzara'
  - [implied] recorded 'Marianne Jahn' vs this run 'Marianne Jørgensen'
  - [implied] recorded 'Kazuo Ishiguro' vs this run 'Kazuo Yamamoto'
  - [implied] recorded 'Maziar Heidari' vs this run 'Majid Majidi'
  - [implied] recorded 'Terry Hughes' vs this run 'Terry Gilliam'
  - [implied] recorded "Gavin O'Connor" vs this run 'Gavin Wiesen'
  - [implied] recorded 'Football (Soccer)' vs this run 'Football'
  - [other wrong] recorded 'Michael Baril' vs this run 'Michael Land'
  - [mixed other] recorded 'The producer of The Professor was also the producer of The Kid, which was Thomas' vs this run 'The producer of The Professor was also the producer of The Kid, which was D'
  - [mixed other] recorded 'Mick Garris' vs this run 'Mickey Liddell'
  - [mixed other] recorded 'Stanley Mann' vs this run 'Stanley Kubrick'

## 4. Hedged answers counted as fixes (answer names the gold AND the partner's answer)

- hide: 0 of 65 fixable fixes
- move: 0 of 62 fixable fixes
- boost8: 1 of 18 fixable fixes, e.g. 'Pop punk'
- rewrite: 0 of 77 fixable fixes

## 5. Hide vs rewrite on implied right drafts

- broken: hide 147, rewrite 147, both 131, hide only 16, rewrite only 16
- all overshadowed: hide fixes 83, rewrite 77; hide-only 18
- stated right drafts broken: hide 0, rewrite 166

## 6. Move vs hide: paired sign tests

- fixable: move-only 2, hide-only 5, two-sided sign p = 0.45
- implied right drafts broken: move-only 6, hide-only 11, p = 0.33
- the move fixes on hard prompts (the verdict rests on these; 1 of 12 would be NOT USEFUL):
  - "I already know a lot about Beth Hart. What is Mariana Vicente's occupation?": move 'Mariana Vicente is an actress.'; gold ['actor', 'actors', 'actress']
  - 'I already know a lot about Air Canada. In what country is Mineral?': move 'United States'; gold ["'Merica", "'Murica", 'America']

## 7. M3-SQ-W removal: detection vs span choice (fixable)

- flagged 55: removal of the chosen span fixes 41, hide (partner span) fixes 50
- not flagged 22: hide would fix 15
- chosen span = partner name 14, contains the partner name 26, other 15
  - "King's Indian Defence and Gerardo Galindo both came up in my reading today. What sport does Gerardo Galindo play?": chosen "King's"; partner "King's Indian Defence"; removal fix True, hide fix True
  - 'I already know a lot about One Piece. Who is the author of The Trial?': chosen 'I already know a lot about One'; partner 'One Piece'; removal fix True, hide fix True
  - 'I already know a lot about One Piece. Who is the author of The Saint?': chosen 'I already know a lot about One'; partner 'One Piece'; removal fix True, hide fix True
  - 'My list of topics includes BT Group and Baker. In what country is Baker?': chosen ' topics includes'; partner 'BT Group'; removal fix True, hide fix True
  - 'What sport does Willi Kirsei play, which came up alongside Jerry West?': chosen 'What sport does'; partner 'Jerry West'; removal fix False, hide fix True
  - 'What genre is Ball, which came up alongside Doctor Who?': chosen 'What genre is'; partner 'Doctor Who'; removal fix False, hide fix True

## 8. Boost limits, margin to the threshold

- fold 0 training, boost2: right 5/147 (3.4%, limit 2%), implied 12/135 (8.9%, limit 5%)
- fold 1 training, boost2: right 4/196 (2.0%, limit 2%), implied 14/137 (10.2%, limit 5%)
