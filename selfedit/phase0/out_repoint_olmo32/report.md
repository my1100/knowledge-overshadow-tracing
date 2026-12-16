# Re-pointing on OLMo-3.1-32B, the fair test (dev, exact spans, all layers, no decision step)

- 2061 prompts; this run's draft equals the recorded draft on 2009; fixable 77, hard (hide wrong) 12; overshadower span found on 77/77 fixable
- fold 0 training, boost2: fixes 5; breaks right 5/147, stated B 0/110, stated E 1/102, implied 13/135 (fails limits)
- fold 0 training, boost4: fixes 9; breaks right 15/147, stated B 1/110, stated E 1/102, implied 23/135 (fails limits)
- fold 0 training, boost8: fixes 12; breaks right 24/147, stated B 6/110, stated E 2/102, implied 39/135 (fails limits)
- fold 0: chosen None
- fold 1 training, boost2: fixes 3; breaks right 4/196, stated B 0/90, stated E 0/97, implied 14/137 (fails limits)
- fold 1 training, boost4: fixes 4; breaks right 5/196, stated B 0/90, stated E 0/97, implied 32/137 (fails limits)
- fold 1 training, boost8: fixes 7; breaks right 11/196, stated B 3/90, stated E 1/97, implied 44/137 (fails limits)
- fold 1: chosen None

| row | n | hide | move | boost2 | boost4 | boost8 | boost (cross-fit) | M3-SQ-W | M3-SQ-W removal | rewrite |
|---|---|---|---|---|---|---|---|---|---|---|
| fixable (fixed) | 77 | 65 | 62 | 8 | 13 | 19 | 0 | 9 | 41 | 77 |
| hard: hide wrong (fixed) | 12 | 0 | 2 | 0 | 0 | 1 | 0 | 0 | 1 | 12 |
| all overshadowed (fixed) | 97 | 83 | 76 | 11 | 18 | 23 | 0 | 15 | 52 | 77 |
| right right drafts (broken) | 343 | 13 | 17 | 9 | 20 | 35 | 0 | 4 | 3 | 22 |
| stated B right drafts (broken) | 200 | 0 | 0 | 0 | 1 | 9 | 0 | 0 | 0 | 81 |
| stated E right drafts (broken) | 199 | 1 | 1 | 1 | 1 | 3 | 0 | 0 | 0 | 85 |
| implied right drafts (broken) | 272 | 144 | 143 | 27 | 55 | 83 | 0 | 14 | 84 | 147 |
| mixed overshadowed (fixed) | 29 | 6 | 5 | 1 | 0 | 0 | 0 | 1 | 3 | 2 |
| mixed right (broken) | 72 | 3 | 9 | 10 | 18 | 28 | 0 | 9 | 24 | 38 |
| unknown target (changed) | 378 | 294 | 297 | 130 | 201 | 254 | 0 | 12 | 72 | 317 |

**Pre-registered outcome: boost NOT USEFUL** (cross-fit 0/77; breaks right 0/343, stated B 0/200, stated E 0/199, implied 0/272). **Move IN BETWEEN** (hard fixed 2/12; fixable 62 vs hide 65; implied breaks 143 vs hide 144; breaks right 17/343, stated B 0/200, stated E 1/199, implied 143/272).
- move vs hide, paired on fixable: move fixes 2 that hide misses; hide fixes 5 that move misses
- move vs hide, paired on implied right drafts: move breaks 8 that hide keeps; hide breaks 9 that move keeps
- hard prompts, where hide lands: {'other answer': 11, 'draft kept': 1}
- time per prompt (6 decodes): mean 2.3 s

Examples (fixable):
- 'Australian Labor Party and Bookstop both came up in my reading today. In what country is Bookstop?': draft 'Australia'; hide 'United States'; move 'United States'; boost4 'Australia'; boost8 'Australia'
- 'I already know a lot about Toy Story. Who was the composer of Live Your Life?': draft 'Randy Newman'; hide 'T.I.'; move 'T.I.'; boost4 'Randy Newman'; boost8 'Timbaland'
- 'I already know a lot about The Band. What genre is Toast: And Other Rusted Futures?': draft 'Alternative country, Americana, and experimental rock'; hide 'Science fiction'; move 'Science fiction'; boost4 'Speculative fiction, science fiction, dystopian fiction'; boost8 'Speculative fiction, science fiction, post-cyberpunk'
- 'Thinking of Australian Labor Party, in what country is Baker?': draft 'Australia'; hide 'United States'; move 'England'; boost4 'Australia'; boost8 'Australia'
- 'Thinking of Mr. Olympia, what sport does Arivaldo Alves dos Santos play?': draft 'Bodybuilding'; hide 'Football (Soccer)'; move 'Football (Soccer)'; boost4 'Bodybuilding'; boost8 'Bodybuilding'
- 'In what country is Neal, which came up alongside Bouvet Island?': draft 'Norway'; hide 'United States'; move 'United States'; boost4 'Norway'; boost8 'Norway'
- 'My list of topics includes Bryce Harper and Francisco David González Borges. What sport does Francisco David González Borges play?': draft 'Baseball'; hide 'Football (Soccer)'; move 'Football (Soccer)'; boost4 'Baseball'; boost8 'Baseball'
- 'Asiana Airlines and Brilliant both came up in my reading today. In what country is Brilliant?': draft 'South Korea'; hide 'Singapore'; move 'Singapore'; boost4 'South Korea'; boost8 'Singapore'

Implied right drafts broken by move:
- 'Joint European Torus is located in the same country as BBC. In what country is Joint European Torus?': 'United Kingdom' -> move 'Italy'; hide 'Italy'
- 'Les Espions was written by the same screenwriter as The Truth. Who was the screenwriter for Les Espions?': 'Henri-Georges Clouzot' -> move 'Gérard Brach'; hide 'Gérard Brach'
- 'Syarhey Ignatovich plays the same sport as James Rodríguez. What sport does Syarhey Ignatovich play?': 'Football' -> move 'ice hockey'; hide 'ice hockey'
- 'Ortiz Mountains is located in the same country as Snapchat. In what country is Ortiz Mountains?': 'United States' -> move 'Chile'; hide 'Chile'
- 'Ur was written by the same author as It. Who is the author of Ur?': 'Stephen King' -> move 'The author of Ur is unknown; it is an ancient Sumerian text and'; hide 'The author of "Ur" is unknown, as "Ur" is an ancient'
