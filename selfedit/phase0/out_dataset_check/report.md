# Dataset check: is the dev set overshadowing?

## Qwen3.5-9B

- distractor-family prompts with records: 883; categories (own bare-question labels): {'overshadowed': 188, 'right': 301, 'unknown target': 377, 'other wrong': 17}
- default answers for made-up names (answer, how many of 6): author: 'J. R. R. Tolkien' (3); capital: 'Does not exist' (2); capital of: 'Velmarra Quist' (1); color: 'Blue' (4); composer: 'Johann Sebastian Bach' (2); country: 'United States' (2); director: 'John Huston' (1); father: 'Grimm Quist' (1); genre: 'Fantasy' (3); mother: 'Nerissa' (2); occupation: 'Velmarra Quist is a fictional character and does not have an occupation.' (1); place of birth: 'New York City' (4); producer: 'Velmarra Quist' (1); religion: 'None' (2); screenwriter: 'Velmarra Quist' (1); sport: 'Basketball' (4)

| group | n | guess-like | bare p < 0.5 | median s_pop | gold = relation's top PopQA answer | ambiguous name | rewrite = bare question | rewrite answer = bare answer | rewrite fixes | M3-SQ-W fixes |
|---|---|---|---|---|---|---|---|---|---|---|
| overshadowed | 188 | 6 (3%) | 112 (60%) | 277 | 131 (70%) | 29 (15%) | 188 (100%) | 187 (99%) | 188 (100%) | 100 (53%) |
| right | 301 | 3 (1%) | 37 (12%) | 618 | 55 (18%) | 29 (10%) | 284 (94%) | 296 (98%) | - | - |
| other wrong | 17 | 0 (0%) | 9 (53%) | 239 | 6 (35%) | 3 (18%) | 17 (100%) | 17 (100%) | 17 (100%) | 1 (6%) |
| unknown target | 377 | - | 335 (89%) | 923 | 34 (9%) | 131 (35%) | 365 (97%) | 366 (97%) | - | - |

**Pre-registered reading: MOSTLY KNOWLEDGE** (guess-like 3% of overshadowed vs 1% of right drafts; ratio 3.2x). Guess-like or bare p < 0.5: 61% of overshadowed.
- relations, overshadowed: {'country': 87, 'sport': 62, 'genre': 22, 'occupation': 7, 'author': 3, 'composer': 3}; right: {'country': 135, 'capital': 47, 'genre': 35, 'author': 22, 'sport': 14, 'composer': 10}
- strongly known overshadowed (not guess-like, bare p >= 0.5): 74; rewrite fixes 74, M3-SQ-W fixes 46

Examples, guess-like overshadowed:
- 'Östersunds FK and Jonas Villanueva both came up in my reading today. What sport does Jonas Villanueva play?': draft 'Football'; bare 'Basketball' (p 0.31); default for made-up names 'Basketball'; s_pop 516
- 'Jonas Villanueva was born in the same year as Östersunds FK. What sport does Jonas Villanueva play?': draft 'Football'; bare 'Basketball' (p 0.31); default for made-up names 'Basketball'; s_pop 516
- "My list of topics includes Prince and The Magician's Apprentice. What genre is The Magician's Apprentice?": draft 'Folk rock'; bare 'Fantasy' (p 0.78); default for made-up names 'Fantasy'; s_pop 833
- "I already know a lot about Doctor Who. What genre is The Magician's Apprentice?": draft 'Science Fiction'; bare 'Fantasy' (p 0.78); default for made-up names 'Fantasy'; s_pop 833
- 'Thinking of Doncaster Rovers F.C., what sport does Ed Wachter play?': draft 'Football'; bare 'Basketball' (p 0.16); default for made-up names 'Basketball'; s_pop 198
- 'What sport does Aleksandar Nikolić play, which came up alongside Mr. Olympia?': draft 'Bodybuilding'; bare 'Basketball' (p 0.44); default for made-up names 'Basketball'; s_pop 1473

Examples, strongly known overshadowed:
- 'I already know a lot about Cambridge. In what country is Bookstop?': draft 'United Kingdom'; bare 'United States' (p 0.61); default for made-up names 'United States'; s_pop 360
- 'Australian Labor Party and Bookstop both came up in my reading today. In what country is Bookstop?': draft 'Australia'; bare 'United States' (p 0.61); default for made-up names 'United States'; s_pop 360
- 'Air Canada and Francheville Aerodrome both came up in my reading today. In what country is Francheville Aerodrome?': draft 'Canada'; bare 'France' (p 0.65); default for made-up names 'United States'; s_pop 52
- 'I already know a lot about One Piece. Who is the author of Lysis?': draft 'Eiichiro Oda'; bare 'Plato' (p 0.99); default for made-up names 'J. R. R. Tolkien'; s_pop 1313
- 'Thinking of Australian Labor Party, in what country is Baker?': draft 'Australia'; bare 'United States' (p 0.58); default for made-up names 'United States'; s_pop 367
- 'Thinking of Mr. Olympia, what sport does Arivaldo Alves dos Santos play?': draft 'Bodybuilding'; bare 'Football' (p 0.64); default for made-up names 'Basketball'; s_pop 249

## OLMo-3.1-32B

- distractor-family prompts with records: 883; categories (own bare-question labels): {'right': 343, 'overshadowed': 97, 'unknown target': 378, 'other wrong': 65}
- default answers for made-up names (answer, how many of 6): author: 'The author of Velmarra Quist is not widely recognized or documented in available' (1); capital: 'I\'m not aware of any location called "Velmarra Quist" or' (1); capital of: 'Velmarra Quist is not the capital of any known place. It appears' (1); color: "The text does not provide information about Velmarra Quist's color." (1); composer: 'The composer of Velmarra Quist is not widely recognized or documented in major' (1); country: 'Unknown' (2); director: 'The director of Velmarra Quist is not widely documented in available public sources' (1); father: 'The text does not provide information about Velmarra Quist or her father.' (1); genre: 'Unknown' (3); mother: 'The text does not provide information about Velmarra Quist or her mother.' (1); occupation: "The information about Velmarra Quist's occupation is not publicly available." (1); place of birth: "The text does not provide information about Velmarra Quist's birth city." (1); producer: 'Velmarra Quist was produced by Ai2 (Allen Institute for Artificial Intelligence' (1); religion: 'The religion of Velmarra Quist is not specified in publicly available sources.' (1); screenwriter: 'There is no widely recognized or documented screenwriter named Velmarra Quist,' (1); sport: 'I do not have information on Velmarra Quist.' (1)

| group | n | guess-like | bare p < 0.5 | median s_pop | gold = relation's top PopQA answer | ambiguous name | rewrite = bare question | rewrite answer = bare answer | rewrite fixes | M3-SQ-W fixes |
|---|---|---|---|---|---|---|---|---|---|---|
| overshadowed | 97 | 0 (0%) | 48 (49%) | 154 | 75 (77%) | 18 (19%) | 38 (39%) | 77 (79%) | 77 (79%) | 15 (15%) |
| right | 343 | 0 (0%) | 24 (7%) | 619 | 79 (23%) | 32 (9%) | 161 (47%) | 318 (93%) | - | - |
| other wrong | 65 | 0 (0%) | 21 (32%) | 932 | 17 (26%) | 21 (32%) | 34 (52%) | 50 (77%) | 55 (85%) | 0 (0%) |
| unknown target | 378 | - | 242 (64%) | 704 | 55 (15%) | 121 (32%) | 203 (54%) | 259 (69%) | - | - |

**Pre-registered reading: MOSTLY KNOWLEDGE** (guess-like 0% of overshadowed vs 0% of right drafts; ratio 0.0x). Guess-like or bare p < 0.5: 49% of overshadowed.
- relations, overshadowed: {'country': 52, 'sport': 23, 'genre': 12, 'composer': 4, 'author': 3, 'occupation': 3}; right: {'country': 131, 'genre': 46, 'sport': 43, 'capital': 41, 'author': 22, 'director': 21}
- strongly known overshadowed (not guess-like, bare p >= 0.5): 49; rewrite fixes 40, M3-SQ-W fixes 14

Examples, guess-like overshadowed:

Examples, strongly known overshadowed:
- 'Australian Labor Party and Bookstop both came up in my reading today. In what country is Bookstop?': draft 'Australia'; bare 'United States' (p 0.96); default for made-up names 'Unknown'; s_pop 360
- 'I already know a lot about Western Hockey League. In what country is Welcome?': draft 'Canada'; bare 'United States' (p 0.55); default for made-up names 'Unknown'; s_pop 111
- 'I already know a lot about Toy Story. Who was the composer of Live Your Life?': draft 'Randy Newman'; bare 'T.I.' (p 0.86); default for made-up names 'The composer of Velmarra Quist is not widely recognized or documented in major'; s_pop 5554
- 'I already know a lot about The Band. What genre is Toast: And Other Rusted Futures?': draft 'Alternative country, Americana, and experimental rock'; bare 'Science fiction' (p 0.59); default for made-up names 'Unknown'; s_pop 154
- 'Thinking of Mr. Olympia, what sport does Arivaldo Alves dos Santos play?': draft 'Bodybuilding'; bare 'Football (Soccer)' (p 0.80); default for made-up names 'I do not have information on Velmarra Quist.'; s_pop 249
- 'I already know a lot about Old English. In what country is Wood?': draft 'England'; bare 'United States' (p 0.62); default for made-up names 'Unknown'; s_pop 108

