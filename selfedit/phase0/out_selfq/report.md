# Subject by self-query

8664 prompts.

| family | n | located in the prompt | exact gold subject | contains / inside gold | is the partner |
|---|---|---|---|---|---|
| dev | 540 | 100% | 99% | 100% | 0% |
| dev (context) | 574 | 100% | 50% | 50% | 0% |
| dev2 | 1970 | 100% | 99% | 100% | 0% |
| fresh distractor | 3000 | 100% | 99% | 100% | 0% |
| fresh distractor (context) | 750 | 100% | 61% | 61% | 0% |
| fresh inq_clause QA | 741 | 100% | 92% | 93% | 0% |
| fresh inq_clause QB | 759 | 100% | 92% | 92% | 7% |
| fresh inq_name | 330 | 100% | 99% | 99% | 0% |

**dev**
- 'My list of topics includes Epic Records and Khvajeh Soheyl. In what country is Khvajeh Soh' → 'Khwajeh Soheyl' (gold 'Khvajeh Soheyl')
- 'I already know a lot about Rent. Who was the composer of Unser Mund sei voll Lachens, BWV ' → 'composer' (gold 'Unser Mund sei voll Lachens, BWV 110')
- "I already know a lot about Lost. Who was the director of Cheech & Chong's The Corsican Bro" → 'The Corsican Brothers' (gold "Cheech & Chong's The Corsican Brothers")

**dev (context)**
- 'I came across The Hit recently. It was written by David Baldacci. Who is the author of The' → 'David Baldacci' (gold 'The Hit')
- 'Interview was directed by Steve Buscemi. Who was the director of Interview?' → 'Steve Buscemi' (gold 'Interview')
- 'I came across Interview recently. It was directed by Steve Buscemi. Who was the director o' → 'Steve Buscemi' (gold 'Interview')
- 'The Hit was directed by Stephen Frears. Who was the director of The Hit?' → 'Stephen Frears' (gold 'The Hit')

**dev2**
- "I already know a lot about Frozen. Who was the composer of It's Easy to Remember (And So H" → 'composer' (gold "It's Easy to Remember (And So Hard to Forget)")
- 'I already know a lot about Western Hockey League. In what country is Wir, Masovian Voivode' → 'Wir' (gold 'Wir, Masovian Voivodeship')
- 'I already know a lot about Gladiator. Who was the producer of 2 Days in New York?' → 'producer' (gold '2 Days in New York')
- 'I already know a lot about Stack Overflow. Who is the author of The Physical Principles of' → 'Werner Heisenberg' (gold 'The Physical Principles of the Quantum Theory / Werner Heisenberg')

**fresh distractor**
- 'I already know a lot about Taken. Who was the director of Police?' → 'director of Police' (gold 'Police')
- 'I already know a lot about Frozen. Who was the composer of Wisconsin Death Trip?' → 'composer of Wisconsin Death Trip' (gold 'Wisconsin Death Trip')
- 'I already know a lot about Halloween III: Season of the Witch. Who was the producer of Dis' → "producer of Disney's The Kid" (gold "Disney's The Kid")
- 'I already know a lot about Lost. Who was the director of Pilot?' → 'director' (gold 'Pilot')

**fresh distractor (context)**
- 'The screenplay of Three Times was written by Hou Hsiao-Hsien. Who was the screenwriter for' → 'Hou Hsiao-Hsien' (gold 'Three Times')
- 'I came across Three Times recently. Its screenplay was written by Hou Hsiao-Hsien. Who was' → 'Hou Hsiao-Hsien' (gold 'Three Times')
- 'The screenplay of Three Times was written by Hou Hsiao-Hsien. The screenplay of Cars was w' → 'Hou Hsiao-Hsien' (gold 'Three Times')
- 'Cord was directed by Sidney J. Furie. Who was the director of Cord?' → 'Sidney J. Furie' (gold 'Cord')

**fresh inq_clause QA**
- 'Who was the producer of If Only, which came up alongside The Shining?' → 'producer' (gold 'If Only')
- 'Who was the director of About Love, which came up alongside Star Wars?' → 'director' (gold 'About Love')
- 'Who was the screenwriter for Merci pour le chocolat, which came up alongside The Dark Knig' → 'screenwriter' (gold 'Merci pour le chocolat')
- 'Who was the screenwriter for Halloween, which came up alongside Lost?' → 'screenwriter' (gold 'Halloween')

**fresh inq_clause QB**
- 'Thinking of Rocky, who was the producer of Experimental Jet Set, Trash and No Star?' → 'Rocky' (gold 'Experimental Jet Set, Trash and No Star')
- 'Thinking of Cats, who was the composer of Ghost?' → 'Cats' (gold 'Ghost')
- 'Thinking of The Prestige, who was the producer of Adopted?' → 'The Prestige' (gold 'Adopted')
- 'Thinking of Cats, who was the composer of The Bells?' → 'Cats' (gold 'The Bells')

**fresh inq_name**
- 'Who was the director of The Houseguest and My Mother?' → 'director' (gold 'The Houseguest and My Mother')
- 'Who is the author of I Am NOT Going to Get Up Today!?' → 'author' (gold 'I Am NOT Going to Get Up Today!')
- "Who was the director of Cheech & Chong's The Corsican Brothers?" → 'The Corsican Brothers' (gold "Cheech & Chong's The Corsican Brothers")

