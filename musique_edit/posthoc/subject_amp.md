Subject by self-query found in 121 of 128 wrong items (fallback 7; excluded below).

## 1. Do the edited clauses contain the subject?

| clauses | n | contain the subject (exact) | (all its words) | in a supporting paragraph |
|---|---|---|---|---|
| all clauses in the prompts | 26132 | 2% | 2% | 15% |
| amplified | 226 | 8% | 8% | 42% |
| suppressed | 126 | 13% | 13% | 44% |

| amplified clauses | n | in a supporting paragraph | contain the gold answer |
|---|---|---|---|
| contain the subject | 18 | 67% | 6% |
| do not | 208 | 40% | 11% |

## 2. The subject clauses themselves (every clause that contains the subject)

- prompts with at least one clause containing the subject: 111 of 121; clauses per prompt median 2, mean 3.6, max 31
- of 440 subject clauses: in a supporting paragraph 56%; contain the gold answer 9%
- prompts where some subject clause is in a supporting paragraph: 99; where every one is: 69
- prompts where a clause holding the gold answer also contains the subject: 22 of 113 with a gold clause
- reliance of subject clauses: z median -0.01 (all clauses 0.00); r > 0 in 48% (all 48%); z <= -3.5 11%, z >= 3.5 12% (all clauses 3%, 2%)
- outlier rule on subject clauses: amplified 18, suppressed 17, untouched 405
- for comparison, 1077 clauses holding the gold answer: in a supporting paragraph 28%; amplified 24, suppressed 6; z median -0.02

## 3. Outcome by whether an amplified clause contains the subject (prompts with any amplified clause)

| group | prompts | fixed | changed, still wrong | unchanged |
|---|---|---|---|---|
| some amplified clause contains the subject | 15 | 8 (53%) | 6 | 1 |
| none does | 65 | 13 (20%) | 47 | 5 |
| every amplified clause contains it | 3 | 1 (33%) | 2 | 0 |

## 4. By hops

| hops | prompts | subject clauses in a supporting paragraph | amplified clauses containing the subject |
|---|---|---|---|
| 2 | 65 | 50% | 15% |
| 3 | 39 | 70% | 2% |
| 4 | 17 | 53% | 3% |

## 5. Examples of subjects

- 'Who is the employer of the physicist who Mach number is named after?' -> subject 'Ernst Mach'
- "The Freddie Mercury film's producer played who in Godfather 2?" -> subject "The Freddie Mercury film's producer"
- 'Why did the leader who broke the Molotov–Ribbentrop Pact by invading Bukovina first sign it?' -> subject 'Stalin'
- "Who plays the wife of Here Comes the Boom's screenwriter in Grown Ups?" -> subject 'Salma Hayek'
- 'When did the first mosque open where Federated States of Micronesia Maritime Boundary Treaty was signed?' -> subject 'Majuro'
- 'What specific part of the document that is the highest authority in Protestantism for morals reference Mary?' -> subject 'the Bible'
- 'The actor who plays the father in I Can Only Imagine has a wife played by who in another film?' -> subject 'Dennis Quaid'
- 'Who is the father of the author of Novum Organum?' -> subject 'Francis Bacon'
