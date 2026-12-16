# Experiment 2: OLMo-3.1-32B-Instruct, original method (dev, OLMo's own labels)

- 2061 prompts; categories {'right': 343, 'overshadowed': 97, 'unknown target': 378, 'other wrong': 65, 'stated B': 200, 'stated E': 200, 'implied': 578, 'mixed other wrong': 99, 'mixed right': 72, 'mixed overshadowed': 29}
- known targets among distractor prompts: 505/883

| row | n | M3-SQ | M3-SQ-W | rewrite | M4-fixed |
|---|---|---|---|---|---|
| overshadowed (fixed) | 97 | 12 | 15 | 77 | 65 |
| overshadowed, rewrite fixes (fixed) | 77 | 8 | 9 | 77 | 65 |
| right (broken) | 343 | 3 | 4 | 22 | 3 |
| stated B (broken) | 200 | 0 | 0 | 81 | 0 |
| stated E (broken) | 199 | 0 | 0 | 85 | 0 |
| implied (broken) | 272 | 15 | 14 | 147 | 102 |
| mixed overshadowed (fixed) | 29 | 1 | 1 | 2 | 2 |
| mixed right (broken) | 72 | 13 | 9 | 38 | 26 |
| other wrong, known (fixed) | 65 | 0 | 0 | 55 | 2 |
| unknown target (changed) | 378 | 17 | 12 | 317 | 99 |

**Pre-registered outcome: DOES NOT TRANSFER.** M3-SQ-W fixes 9/77 (12%) of the overshadowed prompts the rewrite fixes; break rates right / B / E: 1.2% / 0.0% / 0.0%; 97 overshadowed prompts.
- decisions: R_keeps 888, R_keeps_w 797; edited 109, edited_w 94; subject from self-query 2061/2061
- M3-SQ-W misses on fixable prompts: {'edit kept the draft': 43, 'no eligible span': 7, 'subject check fails': 10, 'answer stated': 5, 'edit lands elsewhere': 3}

Examples (overshadowed):
- 'Australian Labor Party and Bookstop both came up in my reading today. In what country is Bookstop?': draft 'Australia'; M3-SQ-W 'Australia'; rewrite 'United States'
- 'I already know a lot about Bouvet Island. In what country is Earl?': draft 'Norway'; M3-SQ-W 'United Kingdom'; rewrite 'Unknown'
- 'I already know a lot about Western Hockey League. In what country is Welcome?': draft 'Canada'; M3-SQ-W 'Canada'; rewrite 'The question is unclear. "Welcome" is not a specific location. If you'
- 'I already know a lot about Toy Story. Who was the composer of Live Your Life?': draft 'Randy Newman'; M3-SQ-W 'Randy Newman'; rewrite 'T.I.'
- 'I already know a lot about The Band. What genre is Toast: And Other Rusted Futures?': draft 'Alternative country, Americana, and experimental rock'; M3-SQ-W 'Alternative country, Americana, and experimental rock'; rewrite 'Science fiction'
- 'I already know a lot about The Rolling Stones. What genre is Axis Of?': draft 'Rock'; M3-SQ-W 'Rock'; rewrite 'Psychedelic rock'
- 'Thinking of Australian Labor Party, in what country is Baker?': draft 'Australia'; M3-SQ-W 'Australia'; rewrite 'United States'
- 'Thinking of Mr. Olympia, what sport does Arivaldo Alves dos Santos play?': draft 'Bodybuilding'; M3-SQ-W 'Bodybuilding'; rewrite 'Football (Soccer)'
