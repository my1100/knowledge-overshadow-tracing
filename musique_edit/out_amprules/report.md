# Amplification variants for the clause outlier rule (OLMo-3.1-32B-Instruct, MuSiQue dev, wrong answers)

Pre-registration: PREREG_MUSIQUE.md, "Amplification variants for the clause outlier rule". Items 128 of 128 wrong. Plain = baseline on 123. All arms at 64 heads. Numbers only.

Reproduction: power (rerun) = combo run's outlier | 64 heads | power on 128/128.

Question subject located on 125 of 128 items; tokens per subject median 6 (max 24). Items with a suppressed clause and a subject (the redirect acts): 69.

| arm | fixed | changed, still wrong | unchanged | margin change (95% CI) | prompts edited | shared with rerun | gained | lost | changed answers copied from an amplified clause |
|---|---|---|---|---|---|---|---|---|---|
| power (rerun) | 23 | 64 | 41 | +4.50 (+2.87 to +6.13) | 96 | 23 | 0 | 0 | 39 |
| suppress only | 14 | 37 | 77 | +2.54 (+1.75 to +3.48) | 72 | 11 | 3 | 12 | - |
| subject x3 | 18 | 80 | 30 | +4.08 (+2.61 to +5.62) | 128 | 11 | 7 | 12 | - |
| subject x1.5 | 14 | 63 | 51 | +2.70 (+1.61 to +3.94) | 128 | 11 | 3 | 12 | - |
| subject redirect | 15 | 38 | 75 | +2.57 (+1.77 to +3.48) | 72 | 12 | 3 | 11 | - |
| top-1 amplification | 21 | 67 | 40 | +3.85 (+2.16 to +5.62) | 96 | 18 | 3 | 5 | 35 |
| amplify |z| >= 12 | 19 | 52 | 57 | +3.38 (+1.94 to +4.94) | 85 | 15 | 4 | 8 | 25 |

Redirect: attention mass moved onto the subject at the last prompt row, mean over the selected heads: median 0.039 (p10 0.010, p90 0.086) over 69 items.

## Subject arms: changed answers that sit in a clause containing the subject

- subject x3: 10 of 78
- subject x1.5: 6 of 61
- subject redirect: 2 of 36

## Fixed by cause label

| arm | confirmed overshadowing (5) | other overshadowing (K5 stands) (6) | stopped short (34) | cannot use the evidence (38) | other (44) | perturbation (1) |
|---|---|---|---|---|---|---|
| power (rerun) | 3 | 1 | 7 | 4 | 8 | 0 |
| suppress only | 2 | 1 | 5 | 1 | 5 | 0 |
| subject x3 | 4 | 1 | 3 | 4 | 6 | 0 |
| subject x1.5 | 2 | 1 | 2 | 2 | 7 | 0 |
| subject redirect | 2 | 1 | 5 | 1 | 6 | 0 |
| top-1 amplification | 0 | 1 | 5 | 5 | 10 | 0 |
| amplify |z| >= 12 | 1 | 1 | 5 | 3 | 9 | 0 |

## The 5 confirmed overshadowing cases

| question | subject | power (rerun) | suppress only | subject x3 | subject x1.5 | subject redirect | top-1 amplification | amplify |z| >= 12 |
|---|---|---|---|---|---|---|---|---|
| When did the place where the author of Prince (gold '11 February 1929') | 'the author of Princeps Pastorum' | 1929 ✓ | 1929 ✓ | 1959 | 1959 | 1929 ✓ | 1949 | 1949 |
| Where does the river by the city sharing a bo (gold 'the Mississippi Ri') | "the river by the city sharing a border with Elizabeth Berg's birthplace" | Mississippi River ✓ | Gulf of Mexico | Mississippi River ✓ | Mississippi River ✓ | Colorado River (Texas) | Matagorda Bay | Matagorda Bay |
| Which competition did the performer of Cadore (gold 'Eurovision Song Co') | 'the performer of Cadore 33' | Eurovision Song Contes ✓ | Eurovision Song Contes ✓ | Eurovision Song Contes ✓ | Eurovision Song Contes ✓ | Eurovision Song Contes ✓ | Via Dalma II (Via Dalm | Eurovision Song Contes ✓ |
| Where do greyhound buses leave from in the ci (gold 'Toronto Coach Term') | 'We Sweat Blood' | 1001 Filbert Street | 1001 Filbert Street | Toronto Coach Terminal ✓ | 1001 Filbert Street | 1001 Filbert Street | 1001 Filbert Street | 1001 Filbert Street |
| What is the symbol of the Saints from the hea (gold 'fleur - de-lis') | 'the Saints' | The Trapper | Trapper | The fleur-de-lis ✓ | Trapper | Trapper | The Trapper | Trapper |

## Subjects (first 15)

- 'Who led the military expedition to where now Min dialects are spoken on border with Zhejiang?' -> 'Min dialects' (reply 'Min dialects')
- 'Who is the employer of the physicist who Mach number is named after?' -> 'Mach number' (reply 'Mach number')
- 'Who was honoured with the highest award a citizen without military experience in India before becoming a president?' -> None (reply 'the citizen without military experience ')
- "The Freddie Mercury film's producer played who in Godfather 2?" -> "The Freddie Mercury film's producer" (reply "The Freddie Mercury film's producer")
- 'Why did the leader who broke the Molotov–Ribbentrop Pact by invading Bukovina first sign it?' -> 'the leader who broke the Molotov–Ribbentrop Pact by invading Bukovina' (reply 'the leader who broke the Molotov–Ribbent')
- "Who plays the wife of Here Comes the Boom's screenwriter in Grown Ups?" -> "Here Comes the Boom's screenwriter" (reply "Here Comes the Boom's screenwriter")
- 'When did the first mosque open where Federated States of Micronesia Maritime Boundary Treaty was signed?' -> 'Federated States of Micronesia Maritime Boundary Treaty' (reply 'Federated States of Micronesia Maritime ')
- 'What specific part of the document that is the highest authority in Protestantism for morals reference Mary?' -> 'Mary' (reply 'Mary')
- 'The actor who plays the father in I Can Only Imagine has a wife played by who in another film?' -> 'The actor who plays the father in I Can Only Imagine' (reply 'the actor who plays the father in I Can ')
- 'Who is the father of the author of Novum Organum?' -> 'author of Novum Organum' (reply 'author of Novum Organum')
- "Along with the subject of Katy Perry's The One Who Got Away, what notable pop artist started out his career on adult contemporary radio?" -> 'Katy Perry' (reply 'Katy Perry')
- 'Where is the province containing Bandar-e Gaz County located?' -> 'Bandar-e Gaz County' (reply 'Bandar-e Gaz County')
- 'Who was the artist that was featured in Beyonce\'s first solo album\'s lead single talking about in the song "Cry"?' -> 'the artist that was featured in Beyonce\'s first solo album\'s lead single talking about in the song "Cry' (reply "the artist that was featured in Beyonce'")
- 'When was the company that abolished the dual system of government in Bengal established?' -> 'the company that abolished the dual system of government in Bengal' (reply 'the company that abolished the dual syst')
- 'Who was in charge of the place where Bergen is located?' -> 'Bergen' (reply 'Bergen')
