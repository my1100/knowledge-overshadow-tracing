
## Post hoc: split by the dataset check (clear knowledge = gold outside the relation's top-3 PopQA answers, bare p >= 0.5)

| row | n | hide | move | boost8 | M3-SQ-W | M3-SQ-W removal | rewrite |
|---|---|---|---|---|---|---|---|
| fixable, clear knowledge | 10 | 9 | 7 | 2 | 0 | 5 | 10 |
| fixable, weak | 67 | 56 | 55 | 16 | 9 | 36 | 67 |
| hard, clear knowledge | 1 | 0 | 0 | 0 | 0 | 0 | 1 |
| hard, weak | 11 | 0 | 2 | 1 | 0 | 1 | 11 |

Hard prompts (hide wrong):
- 'Asiana Airlines and Brilliant both came up in my reading today. In what country is Brilliant?': draft 'South Korea'; hide 'Singapore'; move 'Singapore'; rewrite 'United States'; clear False
- 'I already know a lot about Bryce Harper. What sport does Maxwell Griffin play?': draft 'Baseball'; hide 'Basketball'; move 'Basketball'; rewrite 'American football'; clear False
- 'I already know a lot about Jerry West. What sport does Maxwell Griffin play?': draft 'Basketball'; hide 'Basketball'; move 'Basketball'; rewrite 'American football'; clear False
- 'The Rolling Stones and Inside both came up in my reading today. What genre is Inside?': draft 'Alternative rock'; hide 'Science fiction'; move 'Drama'; rewrite 'Thriller'; clear False
- 'Thinking of Into the Woods, who is the author of The Traveler?': draft 'Steven Sondheim and James Lapine'; hide 'John Steinbeck'; move 'John Steinbeck'; rewrite 'John Twelve Hawks'; clear True
- 'What genre is My Body Sings Electric, which came up alongside King Crimson?': draft 'Progressive rock'; hide 'electropop'; move 'electropop'; rewrite 'Alternative rock'; clear False
- 'I already know a lot about Toni Kukoč. What sport does Samir Sarsare play?': draft 'Basketball'; hide 'Cricket'; move 'Cricket'; rewrite 'Football (Soccer)'; clear False
- 'I already know a lot about Air Canada. In what country is Mineral?': draft 'Canada'; hide 'Russia'; move 'United States'; rewrite 'United States'; clear False
- 'I already know a lot about Beck. What genre is City of Pearl?': draft 'Alternative rock'; hide 'Fantasy'; move 'Fantasy'; rewrite 'Science fiction'; clear False
- "I already know a lot about Beth Hart. What is Mariana Vicente's occupation?": draft 'Singer-songwriter'; hide 'Journalist'; move 'Mariana Vicente is an actress.'; rewrite 'actress'; clear False
- 'My list of topics includes Doctor Who and Fled. What genre is Fled?': draft 'Science fiction'; hide 'Thriller'; move 'Thriller'; rewrite 'Action, Thriller'; clear False
- 'I already know a lot about BT Group. In what country is Baker?': draft 'United Kingdom'; hide 'Egypt'; move 'Egypt'; rewrite 'United States'; clear False
