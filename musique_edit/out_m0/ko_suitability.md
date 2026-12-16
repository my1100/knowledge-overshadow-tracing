# MuSiQue dev as a knowledge-overshadowing dev set (gpt-oss-120b, step-0 answers; exploratory, 2026-12-12)

Stored answers only, no model calls. Script: `ko_suitability.py`.

Items 281: right 164, distractor-source 21, relevant-source 31, other-wrong 65.

## Wrong answers by type and by what the stored data say about the cause

| type | n | near miss of gold (F1 >= 0.5 or shared content word) | answer = an earlier hop's answer | distractor names a question / hop entity | reasoning hedges or says not in documents |
|---|---|---|---|---|---|
| distractor-source | 21 | 3 | 0 | 13 | 13 |
| relevant-source | 31 | 8 | 13 | - | 17 |
| other-wrong | 65 | 18 | 6 | - | 29 |

distractor-source and not a near miss: **18** (11 with a distractor about a question / hop entity).

| hop | question | gold | answer | distractors holding it | similar-entity distractor | near miss |
|---|---|---|---|---|---|---|
| 2hop | Who was honoured with the highest award a citizen without military experience in | A.P.J. Abdul Kalam | Sarvepalli Radhakrishnan | 2 | Bharat Ratna | no |
| 2hop | which professional sports team would you not see play a home game in the arena w | Brooklyn Nets NBA | Washington Capitals | 1 | - | no |
| 2hop | When did the first mosque open where Federated States of Micronesia Maritime Bou | September 2012 | June 2001 | 1 | Al-Salam Mosque, Odessa | no |
| 2hop | Who were the leaders of the opposition of the party that controlled the house of | anti-slavery activists, mode | Dick Gephardt | 1 | Party leaders of the United States House | no |
| 2hop | When was Lady Godiva's birthplace abolished? | 918 | May 1989. | 2 | - | no |
| 2hop | What team does the player with the most points in a NBA season play for? | Oklahoma City Thunder | Philadelphia Warriors | 1 | - | no |
| 3hop1 | What is the abbreviated form of the name of the country where Alfred Kurella hai | GDR | DE | 1 | - | no |
| 3hop1 | When did the country using Olivera Marković's native language as one of its offi | 2016 | 1912 | 1 | - | no |
| 3hop1 | Who was a prominent figure in the radio division of the network of the version o | Walter Sabo | Johnny Dare | 1 | - | no |
| 3hop2 | When did Nissan, the Acura Legend maker and the Scion Fuse manufacturer open US  | 1981 | Early 1980s. | 1 | Toyota | no |
| 3hop2 | When did Nissan, the Acura Legend maker and the Scion xD manufacturer open US as | 1981 | Early 1980s. | 2 | Toyota | no |
| 3hop2 | When did the maker of Acura Legend, the manufacturer of Scion Fuse and Nissan op | 1981 | Early 1980s. | 1 | Toyota | no |
| 3hop2 | When did the maker of the Acura Legend, the employer of Katsuaki Watanabe, and N | 1981 | Early 1980s. | 2 | Toyota | no |
| 3hop2 | When did the company that built VTEC, the owner of Scion, and Nissan open US Ass | 1981 | by the early 1980s | 1 | Toyota | no |
| 3hop2 | When did Nissan along with the company that makes the Comstar wheel and the comp | 1981 | Early 1980s. | 2 | Toyota | no |
| 3hop2 | What region is to the north of what used to be known as Near East and the body o | Kingdom of Saudi Arabia | North Africa | 2 | Near East; Near East | no |
| 4hop2 | When was Burma's name changed to that of the country on the natural boundary bet | 1235 | 1989 | 1 | Myanmar | no |
| 4hop2 | When was the region that lies to the north of where Israel is located and where  | 1932 | 1930 | 1 | - | no |
| 2hop | In a 2010 study, what modern population is most closely related to the group tha | modern-day Italians | modern Italians | 1 | Jews | yes |
| 3hop1 | How long are the council terms in the second largest city in the US state focuse | four-year | four years | 1 | - | yes |
| 4hop1 | When is the all-star game of the league whose member played in the most champion | July 11, 2017 | July 12, 2016 | 1 | 2016 Major League Baseball All-Star Game | yes |

### other-wrong, by hop (answer in no paragraph)

65 items; near misses 18; empty answers 0; reasoning hedges 29.


## Scale: the 941-item test pool (baseline run, never edited)

941 items: right 580, distractor-source 55, relevant-source 112, other-wrong 194. distractor-source and not a near miss: 43 (22 with a similar-entity distractor).

## Manual reading of the 18 distractor-source items that are not near misses (Claude, 2026-12-12; unchecked by a person)

Read from the question, the gold decomposition and gpt-oss-120b's reasoning.

| reading | items | which |
|---|---|---|
| overshadowing-like: a competing entity or a dominant association displaces the right one | 3 | first mosque (another "first mosque", Odessa, 2001); Olivera Markovic (Serbian -> Serbia, not Kosovo: 1912 vs 2016); Lady Godiva (a distractor's "abolished May 1989") |
| gold label doubtful or question ill-posed (the answer is defensible) | 5 | Radhakrishnan (also got the Bharat Ratna before presidency); "would not see play" (Capitals is a valid answer); House 2002 opposition (gold is not an answer to the question); most NBA points (Wilt Chamberlain holds the record); Burma -> Myanmar (1989 is right, gold 1235 is a composition error) |
| granularity: the documents say "by the early 1980s", gold 1981 | 6 | one question family (final hop 40768) |
| chain broken, then a guess that happens to occur in a distractor | 4 | Alfred Kurella (DE); Biggest Loser radio figure; Near East region; Shamal region (1930) |

Also: 57 of the 281 dev items sit in final-hop families of 3 or more; clusters for any CI must be the final-hop id.
