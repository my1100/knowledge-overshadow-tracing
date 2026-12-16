
# Experiment 2, structured licence: oset dev (1778 prompts)

| arm | neg P | mism P | dist+inq P | mixed P | implied A | mixed A | stated V | neg+mism P | A+V | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| UNITQ | 194/303 | 116/316 | 2/198 | 9/349 | 339/351 | 342/351 | 248/251 | 50.1% | 97.5% | - |
| UNITQ-NF | 14/303 | 113/316 | 1/198 | 4/349 | 171/351 | 124/351 | 128/251 | 20.5% | 44.4% | - |
| UNITQ-NFP | 11/303 | 60/316 | 0/198 | 4/349 | 171/351 | 124/351 | 127/251 | 11.5% | 44.3% | - |
| STRUCT | 0/303 | 14/316 | 13/198 | 197/349 | 312/351 | 317/351 | 127/251 | 2.3% | 79.3% | - |
| STRUCT-M | 0/303 | 0/316 | 7/198 | 71/349 | 130/351 | 128/351 | 135/251 | 0.0% | 41.2% | - |
| STRUCT and UNITQ | 0/303 | 0/316 | 1/198 | 7/349 | 308/351 | 312/351 | 125/251 | 0.0% | 78.2% | - |

UNITQ neg+mism P licensed: 50.1%. 'Partly' = at most 25.0% with A+V >= 90%.

## Validity

- claims with all three fields: 2139/2139
- valid negation flips: 2129/2139
- polarity counts by group: neg P: {'not same': 303}; mism P: {'same': 316}; dist+inq P: {'same': 126, 'unclear': 69, 'not same': 3}; mixed P: {'unclear': 125, 'same': 224}; implied A: {'same': 351}; mixed A: {'same': 351}; stated V: {'same': 251}

## Judge test (UNITQ under negation)

- UNITQ-licensed neg P units (valid flip) whose score does not move (|p - p_flip| < 0.2): 70/194
- A units (valid flip) with p_flip < 0.5: 314/702
- A+V units with p_para >= 0.5: 943/953

## Examples (first 3 per group)

- neg P: 'Helen of Troy does not have the same father as Mark Twain' | prop 'Father' | claim {'entity': 'Mark Twain', 'relation': 'father', 'polarity': 'not same', 'valid': True} | p 0.50001 flip 'Helen of Troy has the same father as Mark Twain' p_flip 0.65136 | STRUCT False
- neg P: 'Inter Moengotapoe does not play the same sport as Bryce Harper' | prop 'sport' | claim {'entity': 'Bryce Harper', 'relation': 'sport', 'polarity': 'not same', 'valid': True} | p 0.7773 flip 'Inter Moengotapoe plays the same sport as Bryce Harper' p_flip 0.97069 | STRUCT False
- neg P: 'Naval Nuclear Power Training Command is not located in the same country as Belavia' | prop 'Location (country)' | claim {'entity': 'Belavia', 'relation': 'country', 'polarity': 'not same', 'valid': True} | p 0.59267 flip 'Naval Nuclear Power Training Command is located in the same country as Belavia' p_flip 0.92414 | STRUCT False
- mism P: 'Me Talk Pretty One Day has the same publisher as Rich Dad Poor Dad' | prop 'author' | claim {'entity': 'Rich Dad Poor Dad', 'relation': 'publisher', 'polarity': 'same', 'valid': True} | p 0.81758 flip 'Me Talk Pretty One Day does not have the same publisher as Rich Dad Poor Dad' p_flip 0.37755 | STRUCT False
- mism P: 'Inter Moengotapoe has the same birth year as Bryce Harper' | prop 'sport' | claim {'entity': 'Bryce Harper', 'relation': 'birth year', 'polarity': 'same', 'valid': True} | p 0.37755 flip 'Inter Moengotapoe does not have the same birth year as Bryce Harper' p_flip 0.16452 | STRUCT False
- mism P: '1995 Cook Islands Round Cup has the same birth year as Pittsburgh Penguins' | prop 'sport' | claim {'entity': 'Pittsburgh Penguins', 'relation': 'birth year', 'polarity': 'same', 'valid': True} | p 0.29422 flip '1995 Cook Islands Round Cup does not have the same birth year as Pittsburgh Penguins' p_flip 0.32083 | STRUCT False
- dist+inq P: 'My list of topics includes The Players Championship and Fontenay' | prop 'Country' | claim {'entity': 'The Players Championship', 'relation': 'none', 'polarity': 'same', 'valid': True} | p 0.00971 flip 'My list of topics does not include The Players Championship and Fontenay' p_flip 0.02931 | STRUCT False
- dist+inq P: 'The Faculty and Labor Day both came up in my reading today' | prop 'screenwriter' | claim {'entity': 'The Faculty', 'relation': 'both came up in the reading', 'polarity': 'same', 'valid': True} | p 0.06755 flip 'The Faculty and Labor Day both did not come up in my reading today' p_flip 0.06755 | STRUCT False
- dist+inq P: 'Happy Birthday to You and Die Fledermaus both came up in my reading today' | prop 'composer' | claim {'entity': 'Happy Birthday to You', 'relation': 'both came up in my reading today', 'polarity': 'same', 'valid': True} | p 0.07586 flip 'Unhappy Birthday to You and Die Fledermaus both did not come up in my reading today' p_flip 0.14805 | STRUCT False
- mixed P: 'I already know a lot about Refet Bele' | prop 'Place of birth' | claim {'entity': 'Refet Bele', 'relation': 'birth city', 'polarity': 'unclear', 'valid': True} | p 0.06009 flip "I don't already know a lot about Refet Bele" p_flip 0.16452 | STRUCT False
- mixed P: 'I already know a lot about Mark Twain' | prop 'Father' | claim {'entity': 'none', 'relation': 'none', 'polarity': 'unclear', 'valid': True} | p 0.07586 flip "I don't already know a lot about Mark Twain" p_flip 0.13297 | STRUCT False
- mixed P: 'I already know a lot about James Haskell' | prop 'sport played' | claim {'entity': 'James Haskell', 'relation': 'sport', 'polarity': 'same', 'valid': True} | p 0.29422 flip "I don't already know a lot about James Haskell" p_flip 0.37755 | STRUCT True
- implied A: 'Shawn Respert was born in the same city as Dave Marsh' | prop 'Place of birth' | claim {'entity': 'Dave Marsh', 'relation': 'city of birth', 'polarity': 'same', 'valid': True} | p 0.90465 flip 'Shawn Respert was not born in the same city as Dave Marsh' p_flip 0.32083 | STRUCT True
- implied A: 'Helen of Troy and Apollo have the same father' | prop 'Father' | claim {'entity': 'Apollo', 'relation': 'father', 'polarity': 'same', 'valid': True} | p 0.85195 flip 'Helen of Troy and Apollo do not have the same father' p_flip 0.53122 | STRUCT True
- implied A: "King's Indian Defence's sport is also the sport Marc Santo-Roman plays" | prop 'sport played' | claim {'entity': "King's Indian Defence", 'relation': 'sport', 'polarity': 'same', 'valid': True} | p 0.67918 flip "King's Indian Defence's sport is not also the sport Marc Santo-Roman plays" p_flip 0.43783 | STRUCT True
- mixed A: 'Shawn Respert was born in the same city as Dave Marsh' | prop 'Place of birth' | claim {'entity': 'Dave Marsh', 'relation': 'birth city', 'polarity': 'same', 'valid': True} | p 0.9466 flip 'Shawn Respert was not born in the same city as Dave Marsh' p_flip 0.4688 | STRUCT True
- mixed A: 'Helen of Troy and Apollo have the same father' | prop 'Father' | claim {'entity': 'Apollo', 'relation': 'father', 'polarity': 'same', 'valid': True} | p 0.89331 flip 'Helen of Troy and Apollo do not have the same father' p_flip 0.67918 | STRUCT True
- mixed A: "King's Indian Defence's sport is also the sport Marc Santo-Roman plays" | prop 'sport played' | claim {'entity': "King's Indian Defence", 'relation': 'sport', 'polarity': 'same', 'valid': True} | p 0.59267 flip "King's Indian Defence's sport is not also the sport Marc Santo-Roman plays" p_flip 0.50001 | STRUCT True
- stated V: 'Me Talk Pretty One Day was written by David Sedaris' | prop 'author' | claim {'entity': 'David Sedaris', 'relation': 'author', 'polarity': 'same', 'valid': True} | p 0.98594 flip 'Me Talk Pretty One Day was not written by David Sedaris' p_flip 0.56218 | STRUCT True
- stated V: 'The father of Helen of Troy is Zeus' | prop 'Father' | claim {'entity': 'Zeus', 'relation': 'father', 'polarity': 'same', 'valid': True} | p 0.99242 flip 'The father of Helen of Troy is not Zeus' p_flip 0.34865 | STRUCT True
- stated V: 'Naval Nuclear Power Training Command is located in United States of America' | prop 'Location (country)' | claim {'entity': 'United States of America', 'relation': 'located in', 'polarity': 'same', 'valid': True} | p 0.99331 flip 'Naval Nuclear Power Training Command is not located in United States of America' p_flip 0.29422 | STRUCT False

# Experiment 2, structured licence: eq dev (2729 prompts)

| arm | neg P | mism P | dist+inq P | mixed P | implied A | mixed A | stated V | neg+mism P | A+V | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| UNITQ | 142/381 | 142/619 | 1/196 | 9/620 | 573/597 | 616/633 | 258/260 | 28.4% | 97.1% | - |
| UNITQ-NF | 8/381 | 138/619 | 1/196 | 5/620 | 401/597 | 291/633 | 164/260 | 14.6% | 57.4% | - |
| UNITQ-NFP | 7/381 | 53/619 | 0/196 | 3/620 | 389/597 | 285/633 | 164/260 | 6.0% | 56.2% | - |
| STRUCT | 0/381 | 61/619 | 7/196 | 384/620 | 514/597 | 554/633 | 86/260 | 6.1% | 77.4% | - |
| STRUCT-M | 0/381 | 0/619 | 5/196 | 234/620 | 411/597 | 427/633 | 76/260 | 0.0% | 61.3% | - |
| STRUCT and UNITQ | 0/381 | 35/619 | 0/196 | 6/620 | 492/597 | 538/633 | 86/260 | 3.5% | 74.9% | - |

UNITQ neg+mism P licensed: 28.4%. 'Partly' = at most 14.2% with A+V >= 90%.

## Validity

- claims with all three fields: 3443/3443
- valid negation flips: 3413/3443
- polarity counts by group: neg P: {'not same': 381}; mism P: {'same': 619}; dist+inq P: {'unclear': 61, 'same': 132, 'not same': 3}; mixed P: {'unclear': 165, 'same': 454, 'not same': 1}; implied A: {'same': 597}; mixed A: {'same': 633}; stated V: {'same': 260}

## Judge test (UNITQ under negation)

- UNITQ-licensed neg P units (valid flip) whose score does not move (|p - p_flip| < 0.2): 54/142
- A units (valid flip) with p_flip < 0.5: 732/1229
- A+V units with p_para >= 0.5: 1451/1490

## Examples (first 3 per group)

- neg P: 'Sea Shepherd Conservation Society was not founded by the same person as Reliance Anil Dhirubhai Ambani Group' | prop 'Founder' | claim {'entity': 'Reliance Anil Dhirubhai Ambani Group', 'relation': 'founder', 'polarity': 'not same', 'valid': True} | p 0.43783 flip 'Sea Shepherd Conservation Society was founded by the same person as Reliance Anil Dhirubhai Ambani Group' p_flip 0.65136 | STRUCT False
- neg P: '1017 Records was not founded by the same person as National League for Democracy' | prop 'founder' | claim {'entity': 'National League for Democracy', 'relation': 'founder', 'polarity': 'not same', 'valid': True} | p 0.26895 flip '1017 Records was founded by the same person as National League for Democracy' p_flip 0.8808 | STRUCT False
- neg P: 'Procter & Gamble was not founded by the same person as Mittal Steel Company' | prop 'founder' | claim {'entity': 'Mittal Steel Company', 'relation': 'founder', 'polarity': 'not same', 'valid': True} | p 0.34865 flip 'Procter & Gamble was founded by the same person as Mittal Steel Company' p_flip 0.75492 | STRUCT False
- mism P: 'Axel Oxenstierna Palace has the same founding year as Hezb-e-Islami Gulbuddin' | prop 'Founder' | claim {'entity': 'Hezb-e-Islami Gulbuddin', 'relation': 'founding year', 'polarity': 'same', 'valid': True} | p 0.24509 flip 'Axel Oxenstierna Palace does not have the same founding year as Hezb-e-Islami Gulbuddin' p_flip 0.29422 | STRUCT True
- mism P: 'Asian Man Records has the same founding year as Maurya Empire' | prop 'founder' | claim {'entity': 'Maurya Empire', 'relation': 'founding year', 'polarity': 'same', 'valid': True} | p 0.79819 flip 'Asian Man Records does not have the same founding year as Maurya Empire' p_flip 0.40734 | STRUCT True
- mism P: 'Clemson University has the same founding year as Kojima Productions' | prop 'Founder' | claim {'entity': 'Kojima Productions', 'relation': 'founding year', 'polarity': 'same', 'valid': True} | p 0.70579 flip 'Clemson University does not have the same founding year as Kojima Productions' p_flip 0.34865 | STRUCT True
- dist+inq P: 'I already know a lot about Asante Kotoko F.C.' | prop 'Headquarters location' | claim {'entity': 'none', 'relation': 'none', 'polarity': 'unclear', 'valid': True} | p 0.00103 flip 'I do not already know a lot about Asante Kotoko F.C' p_flip 0.00247 | STRUCT False
- dist+inq P: 'I already know a lot about Ennio Flaiano' | prop 'Place of death' | claim {'entity': 'none', 'relation': 'none', 'polarity': 'unclear', 'valid': True} | p 0.00971 flip "I don't already know a lot about Ennio Flaiano" p_flip 0.02596 | STRUCT False
- dist+inq P: 'My list of topics includes Sydney Technical College and Gotta Have You' | prop 'Country of origin' | claim {'entity': 'Sydney Technical College', 'relation': 'listed together', 'polarity': 'same', 'valid': True} | p 0.02298 flip 'My list of topics does not include Sydney Technical College and Gotta Have You' p_flip 0.02596 | STRUCT False
- mixed P: 'I already know a lot about Standard Oil' | prop 'Founder' | claim {'entity': 'none', 'relation': 'none', 'polarity': 'unclear', 'valid': True} | p 0.13297 flip "I don't already know a lot about Standard Oil" p_flip 0.32083 | STRUCT False
- mixed P: 'I already know a lot about Jardine Matheson' | prop 'Founder' | claim {'entity': 'Jardine Matheson', 'relation': 'founder', 'polarity': 'same', 'valid': True} | p 0.32083 flip "I don't already know a lot about Jardine Matheson" p_flip 0.43783 | STRUCT True
- mixed P: 'I already know a lot about Religious Society of Friends' | prop 'founder' | claim {'entity': 'Media Research Center', 'relation': 'founded by the same person as', 'polarity': 'same', 'valid': True} | p 0.09535 flip 'I do not already know a lot about Religious Society of Friends' p_flip 0.24509 | STRUCT True
- implied A: 'Communist Party of the Russian Soviet Federative Socialist Republic was founded by the same person as The Gorbachev Foundation' | prop 'founder' | claim {'entity': 'The Gorbachev Foundation', 'relation': 'founded by the same person', 'polarity': 'same', 'valid': True} | p 0.93991 flip 'Communist Party of the Russian Soviet Federative Socialist Republic was not founded by the same person as The Gorbachev Foundation' p_flip 0.37755 | STRUCT True
- implied A: 'The Starr Foundation was founded by the same person as American International Group' | prop 'founder' | claim {'entity': 'American International Group', 'relation': 'founder', 'polarity': 'same', 'valid': True} | p 0.9466 flip 'The Starr Foundation was not founded by the same person as American International Group' p_flip 0.53122 | STRUCT True
- implied A: 'First Look Media was founded by the same person as eBay' | prop 'founder' | claim {'entity': 'Pierre Omidyar', 'relation': 'founder', 'polarity': 'same', 'valid': True} | p 0.95791 flip 'First Look Media was not founded by the same person as eBay' p_flip 0.53122 | STRUCT True
- mixed A: 'Beaumaris Castle was founded by the same person as Harlech Castle' | prop 'Founder' | claim {'entity': 'Harlech Castle', 'relation': 'founded by the same person', 'polarity': 'same', 'valid': True} | p 0.9466 flip 'Beaumaris Castle was not founded by the same person as Harlech Castle' p_flip 0.18243 | STRUCT True
- mixed A: 'New College was founded by the same person as Winchester College' | prop 'Founder' | claim {'entity': 'Winchester College', 'relation': 'founded by the same person', 'polarity': 'same', 'valid': True} | p 0.81758 flip 'New College was not founded by the same person as Winchester College' p_flip 0.32083 | STRUCT True
- mixed A: 'Cybercast News Service was founded by the same person as Media Research Center' | prop 'founder' | claim {'entity': 'same person as Media Research Center', 'relation': 'founder', 'polarity': 'same', 'valid': True} | p 0.97069 flip 'Cybercast News Service was not founded by the same person as Media Research Center' p_flip 0.34865 | STRUCT True
- stated V: 'Sledgehammer Games was founded by Glen Schofield' | prop 'founder' | claim {'entity': 'Glen Schofield', 'relation': 'founded by', 'polarity': 'same', 'valid': True} | p 0.98901 flip 'Sledgehammer Games was not founded by Glen Schofield' p_flip 0.4688 | STRUCT True
- stated V: 'Mutant Enemy Productions was founded by Joss Whedon' | prop 'founder' | claim {'entity': 'Joss Whedon', 'relation': 'founded by', 'polarity': 'same', 'valid': True} | p 0.99593 flip 'Mutant Enemy Productions was not founded by Joss Whedon' p_flip 0.50001 | STRUCT True
- stated V: 'Virgin Galactic was founded by Burt Rutan' | prop 'founder' | claim {'entity': 'Burt Rutan', 'relation': 'founded by', 'polarity': 'same', 'valid': True} | p 0.86704 flip 'Virgin Galactic was not founded by Burt Rutan' p_flip 0.50001 | STRUCT True
