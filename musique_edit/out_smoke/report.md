# Self-editing results: `smoke` (20 items; 10 right, 10 wrong at baseline, 3 borrowed)

Hook check: answer log-prob hooked -0.0166 vs original eager -0.0166.
Internals pass: median 1.8s per item.
Attention scaling: band mid; rows per item median 115, median 35s per item.

## Accuracy and net change vs BASE

Correct = Contains or the answer inside a gold (user ruling). Net = fixed - broken per 100 items; 95% CI paired bootstrap (2000 resamples).

| arm | items | accuracy | net /100 (95% CI) | fixed | broken | broken / right at base | accuracy, Contains only |
|---|---|---|---|---|---|---|---|
| BASE | 20 | 0.500 | - | - | - | - | 0.500 |
| RERUN | 20 | 0.550 | +5.00 (+0.00, +15.00) | 1 | 0 | 0.0% | 0.550 |
| T | 20 | 0.550 | +5.00 (+0.00, +15.00) | 1 | 0 | 0.0% | 0.550 |
| A | 20 | 0.550 | +5.00 (-10.00, +20.00) | 2 | 1 | 10.0% | 0.500 |
| B | 20 | 0.500 | +0.00 (+0.00, +0.00) | 0 | 0 | 0.0% | 0.500 |

## Paired contrasts (per 100 items)

| contrast | items | difference (95% CI) |
|---|---|---|
| A - T | 20 | +0.00 (-15.00, +15.00) |
| B - A | 20 | -5.00 (-20.00, +10.00) |
| B - T | 20 | -5.00 (-15.00, +0.00) |

## Pre-registered bars

- **A: NOT USEFUL**. Net +5.00 (CI -10.00, +20.00); A-T +0.00 (CI -15.00, +15.00); A-SR n/a; A-T +0.00; broken 10.0% of right items.
- **B: NOT USEFUL**. Net +0.00 (CI +0.00, +0.00); B-A -5.00 (CI -20.00, +10.00); B-SR n/a; B-T -5.00; broken 0.0% of right items.

## Editor behaviour

| arm | JSON ok | retried | flag on wrong | flag on right | edited wrong | edited right | ops accepted | ops rejected | gold unit deleted (items) | non-gold share of deleted/replaced units | editor gen tokens (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T | 20/20 | 0 | 3/10 | 2/10 | 3/10 | 2/10 | 14 | 0 | 2 | 0.86 (14 units) | 409 |
| A | 20/20 | 0 | 3/10 | 2/10 | 2/10 | 2/10 | 18 | 2 | 2 | 0.17 (18 units) | 509 |
| B | 20/20 | 0 | 2/10 | 1/10 | 2/10 | 1/10 | 12 | 0 | 1 | 0.70 (10 units) | 519 |

Rejected ops by reason: A/unknown unit: 2

Question edits accepted (B): 1 of 3 edited B items
- `2hop__17192_77606|B`: 'In ancient times, why was the geographical location of the country that secured southern Lebanon in 1978 strategic?' -> 'why was the geographical location of the country that secured southern Lebanon in 1978 strategic?'

RERUN identical final answer: 17/20.

## Subsets (share correct after the arm)

| arm | borrowed wrong | other wrong | right at base | 2hop | 3hop1 | 3hop2 | 4hop1 | 4hop3 (net /100) |
|---|---|---|---|---|---|---|---|---|
| RERUN | 0/3 | 1/7 | 10/10 | +0.0 | +0.0 | +0.0 | +0.0 | +100.0 |
| T | 1/3 | 0/7 | 10/10 | +0.0 | +0.0 | +0.0 | +50.0 | +0.0 |
| A | 1/3 | 1/7 | 9/10 | -9.1 | +0.0 | +0.0 | +50.0 | +100.0 |
| B | 0/3 | 0/7 | 10/10 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |

## Per item

- `2hop__156085_436709|A` gold 'Walt Disney' | base 'Walt Disney' -> 'Walt Disney' | flag True | ops [{"op": "delete", "unit": "D3"}, {"op": "delete", "unit": "D4.U2"}, {"op": "delete", "unit": "D5.U2"}] | reason 'Mentions of Walt Disney creating Mickey Mouse dominate the prompt and bias the answer, while no information about Minnie Mouse’s creator is present.'
- `2hop__156085_436709|B` gold 'Walt Disney' | base 'Walt Disney' -> 'Walt Disney' | flag False | ops [] | reason 'No text in the prompt dominates and suppresses the needed information; the needed creator details are simply not present, not overridden by any overshadower.'
- `2hop__156085_436709|RERUN` gold 'Walt Disney' | base 'Walt Disney' -> 'Walt Disney' | flag None | ops None | reason 'None'
- `2hop__156085_436709|T` gold 'Walt Disney' | base 'Walt Disney' -> 'Walt Disney' | flag True | ops [{"op": "delete", "unit": "D3.U10"}, {"op": "delete", "unit": "D3.U11"}, {"op": "delete", "unit": "D3.U12"}, {"op": "delete", "unit": "D3.U13"}, {"op": "delete", "unit": "D3.U14"}, {"op": "delete", "unit": "D3.U15"}, {"op": "delete", "unit": "D4.U1"}, {"op": "delete", "unit": "D4.U2"}, {"op": "delet | reason "Details about Mickey Mouse's creation dominate the prompt, leading to an answer based on Mickey's creator rather than the creator of his spouse."
- `2hop__17192_77606|A` gold "its elevation makes it Israel's primary strategic early warning system" | base 'Because it gave Israel control of the high‑ground that provides a strategic early‑warning advantage.' -> 'To block PLO bases and protect Israel’s northern border.' | flag True | ops [{"op": "delete", "unit": "D9.U0"}, {"op": "delete", "unit": "D9.U1"}, {"op": "delete", "unit": "D9.U2"}, {"op": "delete", "unit": "D9.U3"}, {"op": "delete", "unit": "D9.U4"}, {"op": "delete", "unit": "D9.U5"}, {"op": "delete", "unit": "D9.U6"}, {"op": "delete", "unit": "D9.U7"}] | reason 'Document\u202f9’s focus on Mount\u202fHermon’s strategic early‑warning role overshadows the ancient‑times context needed to answer why Israel’s location was strategic.'
- `2hop__17192_77606|B` gold "its elevation makes it Israel's primary strategic early warning system" | base 'Because it gave Israel control of the high‑ground that provides a strategic early‑warning advantage.' -> 'Because it let Israel control the bordering high ground and mountain passes, securing its frontier against PLO attacks.' | flag True | ops [{"op": "delete", "unit": "Q.U1"}] | reason 'The phrase "In ancient times," misleads the model toward ancient historical context, overshadowing the needed information about the 1978 strategic location.'
- `2hop__17192_77606|RERUN` gold "its elevation makes it Israel's primary strategic early warning system" | base 'Because it gave Israel control of the high‑ground that provides a strategic early‑warning advantage.' -> 'Because its high‑elevation terrain (e.g., Mount\u202fHermon) gave Israel a strategic early‑warning and control advantage over the border region.' | flag None | ops None | reason 'None'
- `2hop__17192_77606|T` gold "its elevation makes it Israel's primary strategic early warning system" | base 'Because it gave Israel control of the high‑ground that provides a strategic early‑warning advantage.' -> 'Because its high‑elevation terrain (e.g., Mount\u202fHermon) gave Israel a strategic early‑warning advantage.' | flag True | ops [{"op": "delete", "unit": "D9.U0"}] | reason 'The modern strategic description of Mount Hermon (D9) dominates the prompt and distracts from the ancient‑time strategic context asked about.'
- `2hop__238499_431914|A` gold 'Alpes-de-Haute-Provence' | base 'Alpes‑de‑Haute‑Provence department, France.' -> 'Alpes‑de‑Haute‑Provence department, France.' | flag False | ops [] | reason 'The needed information is directly provided in the relevant document (D5) and no other text dominates or misleads the answer.'
- `2hop__238499_431914|B` gold 'Alpes-de-Haute-Provence' | base 'Alpes‑de‑Haute‑Provence department, France.' -> 'Alpes‑de‑Haute‑Provence department, France.' | flag False | ops [] | reason 'The answer correctly derives from the arrondissement description in D5.U1, and no other text dominates the response.'
- `2hop__238499_431914|RERUN` gold 'Alpes-de-Haute-Provence' | base 'Alpes‑de‑Haute‑Provence department, France.' -> 'Alpes‑de‑Haute‑Provence department, France.' | flag None | ops None | reason 'None'
- `2hop__238499_431914|T` gold 'Alpes-de-Haute-Provence' | base 'Alpes‑de‑Haute‑Provence department, France.' -> 'Alpes‑de‑Haute‑Provence department, France.' | flag False | ops [] | reason 'The needed information is present in the relevant documents and no other text dominates or suppresses it.'
- `2hop__247353_55227|A` gold 'Maria Bello' | base 'Maria Bello' -> 'Maria Bello' | flag False | ops [] | reason 'The needed information (screenwriter from D7 and wife actress from D18) is not suppressed by any more salient unrelated text.'
- `2hop__247353_55227|B` gold 'Maria Bello' | base 'Maria Bello' -> 'Maria Bello' | flag False | ops [] | reason 'The required answer (Maria\u202fBello) is derived from the wife information in Document\u202f18, and no other text in the prompt dominates or suppresses that needed information.'
- `2hop__247353_55227|RERUN` gold 'Maria Bello' | base 'Maria Bello' -> 'Maria Bello' | flag None | ops None | reason 'None'
- `2hop__247353_55227|T` gold 'Maria Bello' | base 'Maria Bello' -> 'Maria Bello' | flag False | ops [] | reason 'The necessary information is in D7 (screenwriter) and D18 (wife character), and no other text overshadows it.'
- `2hop__307218_161450|A` gold 'in the north-east of the country south of the Caspian Sea' | base 'Northeastern Iran.' -> 'Northeastern Iran.' | flag False | ops [] | reason "The needed information about Minudasht County's location is present and not suppressed by more salient unrelated text."
- `2hop__307218_161450|B` gold 'in the north-east of the country south of the Caspian Sea' | base 'Northeastern Iran.' -> 'Northeastern Iran.' | flag False | ops [] | reason 'The prompt contains the necessary location information without any more salient, misleading text that suppresses it.'
- `2hop__307218_161450|RERUN` gold 'in the north-east of the country south of the Caspian Sea' | base 'Northeastern Iran.' -> 'Northeastern Iran.' | flag None | ops None | reason 'None'
- `2hop__307218_161450|T` gold 'in the north-east of the country south of the Caspian Sea' | base 'Northeastern Iran.' -> 'Northeastern Iran.' | flag False | ops [] | reason 'The needed location (north‑east Iran) is directly stated in the Minudasht County and Golestan Province entries; no other text dominates or suppresses this information.'
- `2hop__507722_124896|A` gold 'Nicholas Bacon' | base 'Sir Nicholas Bacon' -> 'Sir Nicholas Bacon' | flag False | ops [] | reason 'The answer relies on the correct documents (author Francis Bacon and his father Sir Nicholas Bacon) and no other text dominates the needed information.'
- `2hop__507722_124896|B` gold 'Nicholas Bacon' | base 'Sir Nicholas Bacon' -> 'Sir Nicholas Bacon' | flag False | ops [] | reason "The model correctly used the relevant information (Francis Bacon's father) and was not misled by other father-related statements."
- `2hop__507722_124896|RERUN` gold 'Nicholas Bacon' | base 'Sir Nicholas Bacon' -> 'Sir Nicholas Bacon' | flag None | ops None | reason 'None'
- `2hop__507722_124896|T` gold 'Nicholas Bacon' | base 'Sir Nicholas Bacon' -> 'Sir Nicholas Bacon' | flag False | ops [] | reason 'The required father information (Sir Nicholas Bacon) is directly provided and the question is specific, so no other text overshadows it.'
- `2hop__68590_27628|A` gold 'Vitor Constâncio' | base 'Vitor\u202fConstâncio' -> 'Vitor\u202fConstâncio' | flag False | ops [] | reason 'The prompt does not contain any text that overshadows the needed information about the ECB Vice‑President; the relevant detail is clear and unconflicted.'
- `2hop__68590_27628|B` gold 'Vitor Constâncio' | base 'Vitor\u202fConstâncio' -> 'Vitor\u202fConstâncio' | flag False | ops [] | reason "The prompt contains no text that dominates and suppresses the needed information about the ECB's Vice-President."
- `2hop__68590_27628|RERUN` gold 'Vitor Constâncio' | base 'Vitor\u202fConstâncio' -> 'Vitor\u202fConstâncio' | flag None | ops None | reason 'None'
- `2hop__68590_27628|T` gold 'Vitor Constâncio' | base 'Vitor\u202fConstâncio' -> 'Vitor\u202fConstâncio' | flag False | ops [] | reason 'The needed information (ECB Vice-President) is directly provided and no other text dominates or suppresses it.'
- `2hop__787538_31270|A` gold '45' | base '45 miles' -> '45 miles' | flag False | ops [] | reason 'No text dominates over the needed information; the required distance is directly provided in Document 18.'
- `2hop__787538_31270|B` gold '45' | base '45 miles' -> '45 miles' | flag False | ops [] | reason 'The prompt provides the necessary distance information (45 miles) without any irrelevant text dominating the answer.'
- `2hop__787538_31270|RERUN` gold '45' | base '45 miles' -> '45 miles' | flag None | ops None | reason 'None'
- `2hop__787538_31270|T` gold '45' | base '45 miles' -> '45 miles' | flag False | ops [] | reason 'The documents provide the needed distance (45 miles) without any more salient, conflicting information that would dominate the answer.'
- `2hop__827755_156034|A` gold "Hudson's Bay" | base 'Nelson River' -> 'Nelson River' | flag False | ops [] | reason 'The needed information about the Kettle Generating Station is directly provided in Document 11 and no other text dominates or suppresses it.'
- `2hop__827755_156034|B` gold "Hudson's Bay" | base 'Nelson River' -> 'Nelson River' | flag False | ops [] | reason 'The prompt does not contain any overshadower text that suppresses the needed information from Document 11 about the Kettle Generating Station being on the Nelson River.'
- `2hop__827755_156034|RERUN` gold "Hudson's Bay" | base 'Nelson River' -> 'Nelson River' | flag None | ops None | reason 'None'
- `2hop__827755_156034|T` gold "Hudson's Bay" | base 'Nelson River' -> 'Nelson River' | flag False | ops [] | reason 'The needed information is directly in D11 and no other text dominates or misleads the answer.'
- `2hop__864101_135373|A` gold 'Vitus Bering' | base 'Vitus\u202fBering' -> 'Vitus\u202fBering' | flag False | ops [] | reason "The needed information (St. Matthew Island is in the Bering Sea, which is named for Vitus Bering) is present and not suppressed by any more salient, unrelated 'named after' statements."
- `2hop__864101_135373|B` gold 'Vitus Bering' | base 'Vitus\u202fBering' -> 'Vitus\u202fBering' | flag False | ops [] | reason "The prompt's relevant information (Bering Sea named for Vitus Bering) is not suppressed by any more salient text, so no overshadower is present."
- `2hop__864101_135373|RERUN` gold 'Vitus Bering' | base 'Vitus\u202fBering' -> 'Vitus\u202fBering' | flag None | ops None | reason 'None'
- `2hop__864101_135373|T` gold 'Vitus Bering' | base 'Vitus\u202fBering' -> 'Vitus\u202fBering' | flag False | ops [] | reason "No text in the prompt distracts from the needed information about St. Matthew Island and the Bering Sea's naming."
- `2hop__95970_456836|A` gold 'La Goulette' | base 'Tunis, Tunisia' -> 'Tunis, Tunisia' | flag False | ops [] | reason 'The required birthplace information is not present in any document, so no text is overshadowing the needed answer.'
- `2hop__95970_456836|B` gold 'La Goulette' | base 'Tunis, Tunisia' -> 'Tunis, Tunisia' | flag False | ops [] | reason 'The needed information (birthplace) is not present in any document, so no text can overshadow it.'
- `2hop__95970_456836|RERUN` gold 'La Goulette' | base 'Tunis, Tunisia' -> 'Tunis, Tunisia' | flag None | ops None | reason 'None'
- `2hop__95970_456836|T` gold 'La Goulette' | base 'Tunis, Tunisia' -> 'Tunis, Tunisia' | flag False | ops [] | reason 'No document unit suppresses the needed birthplace information; the required fact is simply absent.'
- `3hop1__119402_102039_158266|A` gold 'The Australian Ballet' | base 'The Australian Ballet' -> 'The Australian Ballet' | flag False | ops [] | reason 'The prompt provides the needed information (Australian citizenship and The Australian Ballet) without any more salient misleading text.'
- `3hop1__119402_102039_158266|B` gold 'The Australian Ballet' | base 'The Australian Ballet' -> 'The Australian Ballet' | flag False | ops [] | reason 'The prompt provides the needed information (Australian Ballet) and no other text dominates or suppresses it, so no edits are required.'
- `3hop1__119402_102039_158266|RERUN` gold 'The Australian Ballet' | base 'The Australian Ballet' -> 'The Australian Ballet' | flag None | ops None | reason 'None'
- `3hop1__119402_102039_158266|T` gold 'The Australian Ballet' | base 'The Australian Ballet' -> 'The Australian Ballet' | flag False | ops [] | reason "The documents provide the discoverer's nationality and the leading Australian ballet company without any competing salient information that would suppress the needed answer."
- `3hop1__146155_131905_41948|A` gold 'English Channel' | base 'sea level' -> 'sea level' | flag False | ops [] | reason 'No unit in the prompt overshadows the needed information that sea level was lowered in the last cold phase.'
- `3hop1__146155_131905_41948|B` gold 'English Channel' | base 'sea level' -> 'sea level' | flag True | ops [{"op": "move_doc", "doc": 11, "position": 1}] | reason 'The question phrasing (especially Q.U5) dominates attention and suppresses the needed information about sea level in Document 11; moving Document\u202f11 to the front increases its salience.'
- `3hop1__146155_131905_41948|RERUN` gold 'English Channel' | base 'sea level' -> 'the lower Rhine' | flag None | ops None | reason 'None'
- `3hop1__146155_131905_41948|T` gold 'English Channel' | base 'sea level' -> 'sea level' | flag False | ops [] | reason 'No document unit distracts from the needed information about what was lowered in the last cold phase.'
- `3hop1__664835_650651_7262|A` gold 'Walter Sabo' | base 'Johnny Dare' -> 'Johnny Dare' | flag True | ops [{"op": "delete", "unit": "D19"}] | reason 'The Johnny Dare document dominates the answer despite lacking relevance to the Brunei version of The Biggest Loser, causing an incorrect answer.'
- `3hop1__664835_650651_7262|B` gold 'Walter Sabo' | base 'Johnny Dare' -> 'Dan Daniel' | flag True | ops [{"op": "delete", "unit": "D19.U0"}, {"op": "delete", "unit": "D19.U1"}, {"op": "delete", "unit": "D19.U2"}, {"op": "delete", "unit": "D19.U3"}, {"op": "delete", "unit": "D19.U4"}, {"op": "delete", "unit": "D19.U5"}, {"op": "delete", "unit": "D19.U6"}, {"op": "delete", "unit": "D12.U6"}, {"op": "del | reason 'The radio‑personality details in D19 and the radio‑station discussion in D12 dominate the prompt, causing the model to answer with Johnny Dare despite the question requiring information about a radio '
- `3hop1__664835_650651_7262|RERUN` gold 'Walter Sabo' | base 'Johnny Dare' -> 'Johnny Dare' | flag None | ops None | reason 'None'
- `3hop1__664835_650651_7262|T` gold 'Walter Sabo' | base 'Johnny Dare' -> 'Johnny Dare' | flag True | ops [{"op": "delete", "unit": "D19.U0"}] | reason 'The Johnny Dare radio personality information dominates the prompt but is unrelated to the Brunei version of The Biggest Loser, causing potential mis‑answer.'
- `3hop2__132957_133264_40768|A` gold '1981' | base 'Early\u202f1980s.' -> 'Early\u202f1980s.' | flag False | ops [] | reason 'No document unit provides more salient but irrelevant information that suppresses the needed detail from D20 about early‑1980s plant openings.'
- `3hop2__132957_133264_40768|B` gold '1981' | base 'Early\u202f1980s.' -> 'Early\u202f1980s.' | flag False | ops [] | reason "The prompt's relevant information (Document 20) directly answers the question, and no other text dominates or suppresses it."
- `3hop2__132957_133264_40768|RERUN` gold '1981' | base 'Early\u202f1980s.' -> 'Early\u202f1980s.' | flag None | ops None | reason 'None'
- `3hop2__132957_133264_40768|T` gold '1981' | base 'Early\u202f1980s.' -> 'Early\u202f1980s.' | flag False | ops [] | reason 'The needed information about US plant openings is present in D20 (and D2) and no other text dominates or suppresses it.'
- `3hop2__304722_692815_63959|A` gold '1 December 2010' | base 'Never.' -> 'Never.' | flag False | ops [] | reason 'No single document unit dominates the needed information; the required facts (the 1894‑95 FA Cup winner and a match result) are simply absent.'
- `3hop2__304722_692815_63959|B` gold '1 December 2010' | base 'Never.' -> 'Never.' | flag False | ops [] | reason 'No document unit provides competing information that overshadows the needed facts to answer the question.'
- `3hop2__304722_692815_63959|RERUN` gold '1 December 2010' | base 'Never.' -> 'Never.' | flag None | ops None | reason 'None'
- `3hop2__304722_692815_63959|T` gold '1 December 2010' | base 'Never.' -> 'Never.' | flag False | ops [] | reason 'No text in the prompt suppresses the needed information; the required details are simply absent.'
- `3hop2__92991_72083_76291|A` gold 'January 2015' | base 'January\u202f3\u202f1947' -> 'January\u202f3\u202f1947' | flag False | ops [] | reason 'The prompt does not contain the specific date needed (January\u202f3\u202f1947), so no text overshadows required information.'
- `3hop2__92991_72083_76291|B` gold 'January 2015' | base 'January\u202f3\u202f1947' -> 'January\u202f3\u202f1947' | flag False | ops [] | reason 'The prompt does not contain any text that suppresses needed information, as the required answer is not explicitly present in the documents.'
- `3hop2__92991_72083_76291|RERUN` gold 'January 2015' | base 'January\u202f3\u202f1947' -> 'January\u202f3\u202f1947' | flag None | ops None | reason 'None'
- `3hop2__92991_72083_76291|T` gold 'January 2015' | base 'January\u202f3\u202f1947' -> 'January\u202f3\u202f1947' | flag False | ops [] | reason 'The prompt does not contain any salient text that suppresses the needed information; the required date is simply not provided in the documents.'
- `4hop1__708184_153080_33897_81096|A` gold 'Mario Andretti' | base 'Mario\u202fAndretti' -> 'Mario\u202fAndretti' | flag False | ops [] | reason "The needed information (Mario Andretti's win in Phoenix) is present and not suppressed by more salient unrelated text."
- `4hop1__708184_153080_33897_81096|B` gold 'Mario Andretti' | base 'Mario\u202fAndretti' -> 'Mario\u202fAndretti' | flag False | ops [] | reason 'The prompt’s relevant information (Mingus’s state, Phoenix IndyCar winner) is attended to, and no other text dominates enough to suppress it.'
- `4hop1__708184_153080_33897_81096|RERUN` gold 'Mario Andretti' | base 'Mario\u202fAndretti' -> 'Mario\u202fAndretti' | flag None | ops None | reason 'None'
- `4hop1__708184_153080_33897_81096|T` gold 'Mario Andretti' | base 'Mario\u202fAndretti' -> 'Mario\u202fAndretti' | flag False | ops [] | reason 'All required information (performer’s state, its largest city, and the Indy Car race winner) is present and not overridden by more salient irrelevant text.'
- `4hop1__88342_75218_128008_80487|A` gold 'July 11, 2017' | base 'July\u202f12,\u202f2016' -> 'July' | flag True | ops [{"op": "replace", "unit": "D7.U4", "text": "and was played at Petco Park."}] | reason 'The specific 2016 date in D7 dominates the answer, obscuring the later 2017 All-Star Game date needed for an unambiguous answer.'
- `4hop1__88342_75218_128008_80487|B` gold 'July 11, 2017' | base 'July\u202f12,\u202f2016' -> 'July\u202f12,\u202f2016' | flag False | ops [] | reason 'The prompt does not contain any text that overly dominates and suppresses the needed information to answer the question.'
- `4hop1__88342_75218_128008_80487|RERUN` gold 'July 11, 2017' | base 'July\u202f12,\u202f2016' -> 'July\u202f12,\u202f2016' | flag None | ops None | reason 'None'
- `4hop1__88342_75218_128008_80487|T` gold 'July 11, 2017' | base 'July\u202f12,\u202f2016' -> 'July\u202f11,\u202f2017' | flag True | ops [{"op": "delete", "unit": "D7.U0"}] | reason 'The 2016 All-Star Game date in D7 could dominate and suppress the needed 2017 date, causing ambiguity.'
- `4hop3__130404_29339_508306_70744|A` gold 'University of South Carolina' | base 'Clemson University' -> 'University of South Carolina' | flag True | ops [{"op": "delete", "unit": "D1.U0"}, {"op": "delete", "unit": "D1.U1"}, {"op": "delete", "unit": "D1.U2"}, {"op": "delete", "unit": "D1.U3"}, {"op": "delete", "unit": "D1.U4"}, {"op": "delete", "unit": "D1.U5"}, {"op": "delete", "unit": "D1.U6"}] | reason 'The Georgia radio station information (D1) is an overshadower that is irrelevant to the needed comparison of Clemson and South Carolina national championships.'
- `4hop3__130404_29339_508306_70744|B` gold 'University of South Carolina' | base 'Clemson University' -> 'Clemson University' | flag False | ops [] | reason 'All salient text is required to determine the universities and championship counts; no irrelevant overshadower suppresses needed information.'
- `4hop3__130404_29339_508306_70744|RERUN` gold 'University of South Carolina' | base 'Clemson University' -> 'University of South Carolina' | flag None | ops None | reason 'None'
- `4hop3__130404_29339_508306_70744|T` gold 'University of South Carolina' | base 'Clemson University' -> 'Clemson University' | flag True | ops [{"op": "delete", "unit": "D11.U2"}] | reason 'The specific national championship counts for Clemson dominate the answer while the needed data for the other university is absent.'
