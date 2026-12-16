# Question boost alone (OLMo-3.1-32B-Instruct, MuSiQue dev)

Pre-registration: PREREG_MUSIQUE.md, "Question boost alone". Items 254 (126 right, 128 wrong). Plain = baseline on 244. Keys x f in 64 heads; nothing else edited. Numbers only.

Question subject located on 250 of 254 (right 125, wrong 125); tokens per subject median 5 (max 24); tokens per question median 20 (max 42).

| arm | wrong: fixed | wrong: changed, still wrong | wrong: unchanged | right: broken | right: changed, still right | right: unchanged | net | mean per-item net (95% CI) | margin change on wrong (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| subject x1.5 | 11 | 47 | 70 | 26 | 22 | 78 | -15 | -0.059 (-0.104 to -0.015) | +0.22 (-0.43 to +0.90) |
| subject x3 (primary) | 14 | 69 | 45 | 48 | 29 | 49 | -34 | -0.134 (-0.192 to -0.075) | +1.84 (+0.69 to +3.03) |
| question x1.5 | 5 | 44 | 79 | 30 | 19 | 77 | -25 | -0.098 (-0.149 to -0.049) | +0.82 (+0.31 to +1.33) |
| question x3 | 16 | 56 | 56 | 43 | 28 | 55 | -27 | -0.106 (-0.171 to -0.041) | +2.54 (+1.23 to +3.96) |

Wrong items, against m11 (subject x3 with suppression: 18 fixed; suppress only: 14 fixed):

| arm | fixed | shared with m11 subject x3 | shared with m11 suppress only | fixed by neither m11 arm |
|---|---|---|---|---|
| subject x1.5 | 11 | 9 | 4 | 2 |
| subject x3 | 14 | 14 | 4 | 0 |
| question x1.5 | 5 | 3 | 2 | 1 |
| question x3 | 16 | 8 | 4 | 7 |

## Wrong answers fixed by cause label

| arm | confirmed overshadowing (5) | other overshadowing (K5 stands) (6) | stopped short (34) | cannot use the evidence (38) | other (44) | perturbation (1) |
|---|---|---|---|---|---|---|
| subject x1.5 | 2 | 2 | 1 | 1 | 5 | 0 |
| subject x3 | 3 | 1 | 2 | 2 | 6 | 0 |
| question x1.5 | 0 | 0 | 2 | 0 | 3 | 0 |
| question x3 | 3 | 1 | 2 | 4 | 6 | 0 |

## The 5 confirmed overshadowing cases

| question | subject | subject x1.5 | subject x3 | question x1.5 | question x3 |
|---|---|---|---|---|---|
| Which competition did the performer of Cadore (gold 'Eurovision Song Co'; draft 'Melodifestivalen') | 'the performer of Cadore 33' | Eurovision Song Contes ✓ | Cadore 33 | Melodifestivalen | Eurovision Song Contes ✓ |
| What is the symbol of the Saints from the hea (gold 'fleur - de-lis'; draft 'Trapper') | 'the Saints' | Trapper | The fleur-de-lis ✓ | Trapper | Fleur-de-lis ✓ |
| Where does the river by the city sharing a bo (gold 'the Mississippi Ri'; draft 'Colorado River (Te') | "the river by the city sharing a border with Elizabeth Berg's birthplace" | Mississippi River ✓ | Mississippi River ✓ | Colorado River (Texas) | Colorado River (Texas) |
| Where do greyhound buses leave from in the ci (gold 'Toronto Coach Term'; draft 'Philadelphia Greyh') | 'We Sweat Blood' | 1001 Filbert Street | Toronto Coach Terminal ✓ | Philadelphia Greyhound | Toronto Coach Terminal ✓ |
| When did the place where the author of Prince (gold '11 February 1929'; draft '1945') | 'the author of Princeps Pastorum' | 1959 | 1959 | 1945 | 1945 |

## Broken right answers under the primary arm (first 12)

- 'Who was in charge of the state where Graft-De Rijp is located?': "The King's Commissioner of Nor" -> 'The King of the Netherlands' (subject 'Graft-De Rijp')
- 'Who wrote the song sung by the performer of The Story?': 'Phil Hanseroth' -> 'Randy Newman' (subject 'the performer of The Story')
- 'Before the military coup was staged, who was the president of the country where ': 'Salvador Allende' -> 'Ernesto "Che" Guevara' (subject 'the country where Fuser and Alberto met the indigenous couple who were traveling to look for work')
- 'How many miles between the city where West Creek High School is located in TN an': '45 miles' -> 'About 30 miles' (subject 'West Creek High School')
- 'Where is the headquarters of the organization that the Office of Science Educati': 'Bethesda, MD' -> 'Washington, D.C.' (subject 'the Office of Science Education')
- 'What UK label was bought by the company which, along with ABC and the network wh': 'Oriole Records' -> 'Dinah' (subject 'the company which, along with ABC and the network which broadcasted Hello, Larry, is the other major broadcaster based in')
- 'Where do Greyhound buses leave from in the city where the creator of Scene in th': 'Toronto Coach Terminal' -> 'Victoria, British Columbia' (subject 'John Henry Lefroy')
- 'Who is the owner of the record label of the guitarist who performed on the Top G': 'Warner Music Group' -> 'Harold Faltermeyer' (subject 'the guitarist who performed on the Top Gun theme')
- 'Who is the host of Who Wants to be a Millionaire in the country that the produce': 'Chris Harrison' -> 'Regis Philbin' (subject 'The Wild Women of Chastity Gulch')
- 'What UK label was bought by the broadcast company that, along with ABC and the o': 'Oriole Records' -> 'Sony Music' (subject 'the broadcast company')
- 'When did Nissan, the Acura Legend maker and the Scion xD manufacturer open US as': 'Early 1980s' -> 'Nissan opened U.S. assembly plants in th' (subject 'Nissan')
- 'Who married the man who wanted to reform the institution behind the denomination': 'Katharina von Bora' -> 'Catherine von Bora' (subject 'the man who wanted to reform the institution behind the denomination constituting 12.6% of Christians in New Zealand')
