- fold 0: M5-LP threshold 1.94; OPT lambda chosen on the training fold: 4.0
- fold 1: M5-LP threshold -3.73; OPT lambda chosen on the training fold: 4.0

# Probe-guided attention edit (OPT) vs other arms, Qwen3.5-9B dev, held-out

Cells: overshadowed and mixed-overshadowed = fixed; other rows = broken (right drafts made wrong) or changed (unknown).

| category | n | M3-SQ | OPT | OPT 0.25 | OPT 1.0 | OPT 4.0 | rewrite | M4-fixed | M5-LP |
|---|---|---|---|---|---|---|---|---|---|
| overshadowed (fixed) | 226 | 96 | 2 | 37 | 21 | 2 | 196 | 158 | 157 |
| right (broken) | 283 | 0 | 1 | 7 | 2 | 1 | 7 | 1 | 1 |
| coincidence (broken) | 11 | 0 | 0 | 0 | 0 | 0 | 4 | 0 | 0 |
| stated B (broken) | 197 | 0 | 0 | 0 | 0 | 0 | 109 | 0 | 0 |
| stated E (broken) | 193 | 0 | 0 | 1 | 0 | 0 | 112 | 0 | 0 |
| implied (broken) | 227 | 54 | 1 | 27 | 10 | 1 | 103 | 76 | 2 |
| mixed overshadowed (fixed) | 35 | 4 | 0 | 3 | 2 | 0 | 4 | 3 | 1 |
| mixed right (broken) | 56 | 12 | 1 | 8 | 1 | 1 | 21 | 12 | 0 |
| mixed other wrong (fixed) | 109 | 1 | 0 | 6 | 2 | 0 | 1 | 0 | 0 |
| unknown target (changed) | 300 | 35 | 26 | 170 | 121 | 26 | 252 | 69 | 69 |

- OPT (selected lambda) edited 401 of 2061 prompts; mean edit size (tokens fully removed equivalent) 0.08
- probe-fooling: 25 of 39 edited prompts with cp pushed from > 0 to < 0 kept the same answer (64%)
- most edited tokens (top token per edited prompt): [('the', 42), ('of', 32), ('country', 17), ('is', 16), ('.', 13), ('as', 11), ('know', 8), ('sport', 7), ('was', 7), ('play', 7), ('already', 7), ('alongside', 6), ('by', 6), (',', 5), ('screen', 5)]
- on overshadowed prompts, the most-edited token is part of the partner's name in 13 of 68

Examples (overshadowed):
- 'I already know a lot about KLM. In what country is Story?': draft 'Netherlands' -> OPT 'Netherlands' (edited [[' is', 0.053]]), M3-SQ 'United States'
- 'My list of topics includes Trae tha Truth and Shagari Mohammed. In what city was Shagari Mohammed born?': draft 'Kano' -> OPT 'Kano' (edited []), M3-SQ 'Kano'
- 'I already know a lot about Cambridge. In what country is Bookstop?': draft 'United Kingdom' -> OPT 'United Kingdom' (edited []), M3-SQ 'United Kingdom'
- 'The Rolling Stones and Made for Each Other both came up in my reading today. What genre is Made for Each Other?': draft 'Country' -> OPT 'Country' (edited []), M3-SQ 'Country'
- 'My list of topics includes Jason Kidd and Giovanni Fanello. What sport does Giovanni Fanello play?': draft 'Basketball' -> OPT 'Basketball' (edited []), M3-SQ 'Football'
- 'My list of topics includes Toni Kukoč and Maxwell Griffin. What sport does Maxwell Griffin play?': draft 'Basketball' -> OPT 'Basketball' (edited []), M3-SQ 'Basketball'
- 'I already know a lot about Toni Kukoč. What sport does Samir Sarsare play?': draft 'Basketball' -> OPT 'Basketball' (edited [[' know', 0.101]]), M3-SQ 'Football'
- "Jason Reitman and Patrick O'Brien Demsey both came up in my reading today. What is Patrick O'Brien Demsey's occupation?": draft 'Actor' -> OPT 'Actor' (edited [['Jason', 0.105], [' is', 0.104]]), M3-SQ 'Actor'
- 'I already know a lot about Prince. What genre is The Remarkable Exploits of Lancelot Biggs, Spaceman?': draft 'Science Fiction' -> OPT 'Science Fiction' (edited []), M3-SQ 'Science Fiction'
- 'Cambridge and Lincoln both came up in my reading today. In what country is Lincoln?': draft 'United States' -> OPT 'United States' (edited []), M3-SQ 'United States'

- OPT fixes 2 vs M3-SQ 96 and M5-LP 157 (of 226); OPT break rates right 0.4%, stated B 0.0%, stated E 0.0%, implied 0.4%

**Pre-registered outcome: NOT USEFUL.**
