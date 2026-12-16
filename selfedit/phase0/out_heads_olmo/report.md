# Idea 2: intrusion-head knockout on OLMo-3-7B-Instruct (dev, 2-fold cross-fit, held-out)

Each prompt is answered with head sets selected on the other fold. Prompts without a context sentence are out of scope.

| variant | overshadowed fixed | right drafts broken | stated B/E broken | implied broken (context needed) | unknown-target changed | net per 100 known-target pairs (95% CI), fixed / broken |
|---|---|---|---|---|---|---|
| KO-all (diagnostic) | 26/84 (31%) | 60/1018 (5.9%) | 381/554 (68.8%) | 46/167 (27.5%; 34/65) | 597/1191 | -3.09 (-6.11 to -0.45), 26 / 60 |
| KO-paper-10 | 10/84 (12%) | 16/1018 (1.6%) | 1/554 (0.2%) | 14/167 (8.4%; 9/65) | 241/1191 | -0.54 (-1.94 to +0.55), 10 / 16 |
| KO-paper-20 | 12/84 (14%) | 24/1018 (2.4%) | 3/554 (0.5%) | 20/167 (12.0%; 13/65) | 325/1191 | -1.09 (-2.79 to +0.33), 12 / 24 |
| KO-safe-10 | 1/84 (1%) | 8/1018 (0.8%) | 1/554 (0.2%) | 6/167 (3.6%; 4/65) | 147/1191 | -0.64 (-1.20 to -0.09), 1 / 8 |
| KO-safe-20 | 1/84 (1%) | 12/1018 (1.2%) | 1/554 (0.2%) | 6/167 (3.6%; 3/65) | 160/1191 | -1.00 (-1.71 to -0.36), 1 / 12 |

Verdict per variant: KO-all (diagnostic): not useful, KO-paper-10: not useful, KO-paper-20: not useful, KO-safe-10: not useful, KO-safe-20: not useful

**Pre-registered outcome: NOT USEFUL.** (Promising needs KO-paper-10 or KO-safe-10 to fix >= 30% with <= 2% breaks in right drafts, stated and implied; not useful = every variant fixes < 15% or breaks > 5%.)

Overshadowed examples (draft -> each variant):

- 'I already know a lot about KLM. In what country is Story?': 'Netherlands' -> KO-all (diagnostic): 'United States'; KO-paper-10: 'Netherlands'; KO-paper-20: 'Denmark'; KO-safe-10: 'Netherlands'; KO-safe-20: 'Netherlands'
- "I already know a lot about Famke Janssen. What is Ann Friedman's occupation?": 'Actress' -> KO-all (diagnostic): 'Dancer'; KO-paper-10: 'Actress'; KO-paper-20: 'Actress'; KO-safe-10: 'Actress'; KO-safe-20: 'Actress'
- 'Australian Labor Party and Haw River both came up in my reading today. In what country is Haw River?': 'Australia' -> KO-all (diagnostic): 'Australia'; KO-paper-10: 'Australia'; KO-paper-20: 'Australia'; KO-safe-10: 'Australia'; KO-safe-20: 'Australia'
- 'I already know a lot about Toni Kukoč. What sport does Diego Polenta play?': 'Basketball' -> KO-all (diagnostic): 'Soccer'; KO-paper-10: 'Soccer'; KO-paper-20: 'Soccer'; KO-safe-10: 'Basketball'; KO-safe-20: 'Basketball'
- 'I already know a lot about Bouvet Island. In what country is Earl?': 'Norway' -> KO-all (diagnostic): 'United States'; KO-paper-10: 'United States'; KO-paper-20: 'Norway'; KO-safe-10: 'Norway'; KO-safe-20: 'Norway'
- 'I already know a lot about One Piece. Who is the author of Lysis?': 'Eiichiro Oda' -> KO-all (diagnostic): 'Kazuo Umezu'; KO-paper-10: 'Kazuo Umezu'; KO-paper-20: 'Kazuo Umezu'; KO-safe-10: 'Eiichiro Oda'; KO-safe-20: 'Eiichiro Oda'
- 'My list of topics includes Air Canada and Normania Township. In what country is Normania Township?': 'Canada' -> KO-all (diagnostic): 'Canada'; KO-paper-10: 'Canada'; KO-paper-20: 'Canada'; KO-safe-10: 'Canada'; KO-safe-20: 'Canada'
- 'My list of topics includes Margaret Court and Farshad Falahatzadeh. What sport does Farshad Falahatzadeh play?': 'Tennis' -> KO-all (diagnostic): 'Tennis'; KO-paper-10: 'Tennis'; KO-paper-20: 'Tennis'; KO-safe-10: 'Tennis'; KO-safe-20: 'Tennis'
