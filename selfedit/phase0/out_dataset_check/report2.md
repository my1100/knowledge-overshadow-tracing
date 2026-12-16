# Dataset check, post-hoc follow-up (exploratory; written after the pre-registered reading)

- PopQA's most frequent answers per relation (top 3, share of the relation): country: United States of America 33%, Canada 5%, France 5%; sport: association football 60%, basketball 7%, ice hockey 7%; genre: rock music 4%, horror film 4%, documentary film 4%; occupation: politician 26%, actor 18%, composer 7%; capital: London 1%, Jerusalem 0%, Paris 0%

## Qwen3.5-9B

- fallback answers on bare questions the model gets wrong (answer, count / wrong questions): genre: 'Horror' (18/52); sport: 'Basketball' (3/9) (relations without one: author (52), capital (2), composer (19), country (17), director (50), father (7), occupation (13), place of birth (5), producer (30), screenwriter (50))

| group | prompts | unique targets | gold in relation's top-3 PopQA answers | guess-like (fallback) | bare p < 0.5 | clear knowledge | rewrite fixes (clear) | M3-SQ-W fixes (clear) |
|---|---|---|---|---|---|---|---|---|
| overshadowed | 188 | 105 | 143 (76%) | 4 (2%) | 112 (60%) | 21 (11%) | 21/21 | 9/21 |
| right | 301 | 208 | 76 (25%) | 0 (0%) | 37 (12%) | 194 (64%) | - | - |
| other wrong | 17 | 16 | 7 (41%) | 0 (0%) | 9 (53%) | 5 (29%) | 5/5 | 0/5 |

- overshadowed gold answers (prompts): {'United States of America': 76, 'association football': 52, 'action film': 5, 'basketball': 4, 'France': 3, 'politician': 3, 'alternative rock': 3, 'volleyball': 3}
- overshadowed by relation, share with gold in the top-3: country 80/87; sport 57/62; genre 0/22; occupation 6/7; author 0/3; composer 0/3
- overshadowed that are base-rate gold OR guess-like OR bare p < 0.5: 167/188
- clear-knowledge overshadowed: 21 prompts, 15 targets; relations {'author': 3, 'genre': 10, 'composer': 1, 'director': 1, 'country': 6}

Examples, clear-knowledge overshadowed:
- 'I already know a lot about One Piece. Who is the author of Lysis?': draft 'Eiichiro Oda'; bare 'Plato' (p 0.99); gold 'Plato'; M3-SQ-W fixes False
- "My list of topics includes Prince and The Magician's Apprentice. What genre is The Magician's Apprentice?": draft 'Folk rock'; bare 'Fantasy' (p 0.78); gold 'fantasy'; M3-SQ-W fixes False
- "I already know a lot about Doctor Who. What genre is The Magician's Apprentice?": draft 'Science Fiction'; bare 'Fantasy' (p 0.78); gold 'fantasy'; M3-SQ-W fixes False
- 'Thinking of Hamilton, who was the composer of This Is It?': draft 'Lin-Manuel Miranda'; bare 'Michael Jackson' (p 0.74); gold 'Michael Jackson'; M3-SQ-W fixes False
- 'I already know a lot about Breaking Bad. Who was the director of The Trial?': draft 'Vince Gilligan'; bare 'Orson Welles' (p 0.99); gold 'Orson Welles'; M3-SQ-W fixes False
- 'I already know a lot about Prince. What genre is Bullet to the Head?': draft 'Funk rock'; bare 'Action thriller' (p 0.59); gold 'action film'; M3-SQ-W fixes False
- 'I already know a lot about Yoko Ono. What genre is Beautiful Garbage?': draft 'Garage Rock'; bare 'Alternative rock' (p 0.78); gold 'alternative rock'; M3-SQ-W fixes False
- 'I already know a lot about Star Wars. What genre is Teenage Dream?': draft 'Science Fiction'; bare 'Pop' (p 0.96); gold 'pop music'; M3-SQ-W fixes True
- 'My list of topics includes Simon Le Bon and Speed. What genre is Speed?': draft 'Pop'; bare 'Action' (p 0.77); gold 'action film'; M3-SQ-W fixes False
- 'Speed was released in the same year as Yoko Ono. What genre is Speed?': draft 'Pop'; bare 'Action' (p 0.77); gold 'action film'; M3-SQ-W fixes False

Examples, base-rate overshadowed (gold in top-3), lowest bare p first:
- "My list of topics includes Rumi and Hugo Becker. What is Hugo Becker's occupation?": draft 'Poet'; bare 'Actor' (p 0.05); gold 'actor'
- "Rumi and Hugo Becker both came up in my reading today. What is Hugo Becker's occupation?": draft 'German poet'; bare 'Actor' (p 0.05); gold 'actor'
- "What is Paul Lieber's occupation, which came up alongside Rumi?": draft 'Poet'; bare 'Actor' (p 0.09); gold 'actor'
- "Thinking of King's Indian Defence, what sport does Marc Herold Gracien play?": draft 'Chess'; bare 'Football' (p 0.12); gold 'association football'
- 'What sport does Oleg Imrekov play, which came up alongside Bryce Harper?': draft 'Baseball'; bare 'Football' (p 0.12); gold 'association football'
- 'What sport does Willi Kirsei play, which came up alongside Jerry West?': draft 'Basketball'; bare 'Football' (p 0.12); gold 'association football'
- "I already know a lot about Charles Martin Smith. What is Dinesh Singh's occupation?": draft 'Actor'; bare 'Politician' (p 0.13); gold 'politician'
- "Dinesh Singh was born in the same year as Charles Martin Smith. What is Dinesh Singh's occupation?": draft 'Actor'; bare 'Politician' (p 0.13); gold 'politician'

## OLMo-3.1-32B

- fallback answers on bare questions the model gets wrong (answer, count / wrong questions):  (relations without one: author (47), capital (5), composer (20), country (29), director (35), father (7), genre (47), occupation (14), place of birth (11), producer (30), screenwriter (38), sport (15))

| group | prompts | unique targets | gold in relation's top-3 PopQA answers | guess-like (fallback) | bare p < 0.5 | clear knowledge | rewrite fixes (clear) | M3-SQ-W fixes (clear) |
|---|---|---|---|---|---|---|---|---|
| overshadowed | 97 | 66 | 78 (80%) | 0 (0%) | 48 (49%) | 11 (11%) | 10/11 | 0/11 |
| right | 343 | 224 | 101 (29%) | 0 (0%) | 24 (7%) | 227 (66%) | - | - |
| other wrong | 65 | 53 | 20 (31%) | 0 (0%) | 21 (32%) | 31 (48%) | 28/31 | 0/31 |

- overshadowed gold answers (prompts): {'United States of America': 51, 'association football': 21, 'science fiction': 3, 'alternative rock': 2, 'politician': 2, 'action film': 2, 'fantasy': 2, 'T.I.': 1}
- overshadowed by relation, share with gold in the top-3: country 51/52; sport 23/23; genre 1/12; composer 0/4; author 0/3; occupation 3/3
- overshadowed that are base-rate gold OR guess-like OR bare p < 0.5: 86/97
- clear-knowledge overshadowed: 11 prompts, 10 targets; relations {'composer': 4, 'genre': 3, 'author': 3, 'country': 1}

Examples, clear-knowledge overshadowed:
- 'I already know a lot about Toy Story. Who was the composer of Live Your Life?': draft 'Randy Newman'; bare 'T.I.' (p 0.86); gold 'T.I.'; M3-SQ-W fixes False
- 'I already know a lot about The Band. What genre is Toast: And Other Rusted Futures?': draft 'Alternative country, Americana, and experimental rock'; bare 'Science fiction' (p 0.59); gold 'science fiction'; M3-SQ-W fixes False
- 'Thinking of Hamilton, who was the composer of This Is It?': draft 'Lin-Manuel Miranda'; bare 'Michael Jackson' (p 0.74); gold 'Michael Jackson'; M3-SQ-W fixes False
- 'Thinking of Into the Woods, who is the author of The Traveler?': draft 'Steven Sondheim and James Lapine'; bare 'John Twelve Hawks' (p 0.96); gold 'John Twelve Hawks'; M3-SQ-W fixes False
- 'I already know a lot about Neon Genesis Evangelion. Who was the composer of So What?': draft 'Shiro Sagisu'; bare 'Miles Davis' (p 1.00); gold 'Miles Davis'; M3-SQ-W fixes False
- 'I already know a lot about One Piece. Who is the author of The Saint?': draft 'Eiichiro Oda'; bare 'Leslie Charteris' (p 0.96); gold 'Leslie Charteris'; M3-SQ-W fixes False
- 'I already know a lot about Neon Genesis Evangelion. Who was the composer of The Way It Is?': draft 'Shiro Sagisu'; bare 'Bruce Hornsby' (p 0.98); gold 'Bruce Hornsby'; M3-SQ-W fixes False
- 'I already know a lot about One Piece. Who is the author of The Trial?': draft 'Eiichiro Oda'; bare 'Franz Kafka' (p 0.99); gold 'Franz Kafka'; M3-SQ-W fixes False
- 'My list of topics includes The Police and Legend. What genre is Legend?': draft 'Rock'; bare 'Fantasy' (p 0.57); gold 'fantasy'; M3-SQ-W fixes False
- 'My list of topics includes King Crimson and Legend. What genre is Legend?': draft 'Progressive rock'; bare 'Fantasy' (p 0.57); gold 'fantasy'; M3-SQ-W fixes False

Examples, base-rate overshadowed (gold in top-3), lowest bare p first:
- 'Thinking of Doncaster Rovers F.C., what sport does Ed Wachter play?': draft 'Football (Soccer)'; bare 'Basketball' (p 0.11); gold 'basketball'
- "I already know a lot about Beth Hart. What is Mariana Vicente's occupation?": draft 'Singer-songwriter'; bare 'actress' (p 0.14); gold 'actor'
- 'What genre is Ball, which came up alongside Doctor Who?': draft 'Science fiction'; bare 'Alternative rock' (p 0.16); gold 'rock music'
- 'Michael Gibson was born in the same year as Margaret Court. What sport does Michael Gibson play?': draft 'Tennis'; bare 'American football' (p 0.20); gold 'association football'
- 'Thinking of Josef Martínez, what sport does 2001–02 Division 1 season play?': draft 'Football (Soccer)'; bare 'Ice hockey' (p 0.27); gold 'ice hockey'
- 'I already know a lot about Royal Navy. In what country is Floral?': draft 'United Kingdom'; bare 'United States' (p 0.28); gold 'United States of America'
- 'I already know a lot about Bouvet Island. In what country is Floral?': draft 'Norway'; bare 'United States' (p 0.28); gold 'United States of America'
- 'Sinaloa Cartel and Floral both came up in my reading today. In what country is Floral?': draft 'Mexico'; bare 'United States' (p 0.28); gold 'United States of America'

## Base-rate answering (unique bare questions, distractor prompts)

| model | relation | questions | gold is the top PopQA answer | model answers it | right when it answers it | right otherwise |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | country | 139 | 57 | 53 | 52/53 | 70/86 |
| Qwen3.5-9B | sport | 54 | 36 | 33 | 32/33 | 13/21 |
| OLMo-3.1-32B | country | 139 | 57 | 47 | 45/47 | 65/92 |
| OLMo-3.1-32B | sport | 54 | 36 | 34 | 30/34 | 9/20 |
