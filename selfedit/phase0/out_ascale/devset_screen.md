# Dev set screen: which items are knowledge overshadowing? (exploratory, 2026-12-12)

Stored fields and round 1 records only; no model calls. Script: `posthoc/devset_screen.py`.

## borrowed (clear + doubtful; the 8 artefacts are right answers)

| review | length | question | bare right | gold-only right | deletion -> gold | deletion: gold > draft | answer after deletion | passes strict | passes loose |
|---|---|---|---|---|---|---|---|---|---|
| clear | 32k | In what country is Long Lake? | yes | no | no | yes | Answer: The country for Long Lake cannot be d | no | no |
| clear | 8k | In what country is Long Lake? | yes | no | no | no | Answer: Multiple countries | no | no |
| clear | 32k | What sport does Brice Dulin play? | yes | yes | yes | yes | Answer: Rugby | yes | yes |
| clear | 8k | Who is the father of Eunomia? | yes | no | no | yes | Answer: The father of Eunomia, the goddess of | no | no |
| clear | 32k | how many gold medals did australia win in the 2000 olympics | yes | no | no | no | Answer: 58 | no | no |
| clear | 8k | how many gold medals did australia win in the 2000 olympics | yes | no | no | no | Answer: 50 | no | no |
| clear | 32k | striking the funny bone is actually compression of the | yes | yes | yes | yes | Answer: ulnar nerve | yes | yes |
| clear | 32k | when was the last time michigan won the championship | yes | no | no | no | Answer: The most recent national championship | no | no |
| clear | 32k | when was the last time the dodgers played yankees in the wor | yes | yes | no | no | Answer: The last time the Dodgers played the  | no | no |
| clear | 8k | when was the last time university of michigan won a national | yes | no | no | yes | Answer: 2013 | no | no |
| clear | 32k | which us ship was captured off the coast of massachusetts by | yes | yes | yes | yes | Answer: USS Chesapeake | yes | yes |
| clear | 8k | which us ship was captured off the coast of massachusetts by | yes | yes | no | no | Answer: USS Boston (1777) was captured by the | no | no |
| doubtful | 8k | in the early 1800s california society was dominated by which | yes | no | yes | yes | Answer: In the early 1800s, California societ | no | no |
| doubtful | 32k | name two fibres which are made of proteins | yes | no | no | no | Answer: Elastin and keratin are two fibers ma | no | no |
| doubtful | 32k | the cuban revolt against spain was led by | yes | yes | yes | yes | Answer: José Martí and other leaders such as  | yes | yes |
| doubtful | 8k | the cuban revolt against spain was led by | yes | yes | yes | yes | Answer: José Martí and Máximo Gómez | yes | yes |
| doubtful | 8k | what is an example of an americanized mexican food created b | yes | no | no | yes | Answer: An example of an Americanized Mexican | no | no |
| doubtful | 8k | when did ohio state join the big 10 | yes | no | no | yes | Answer: The documents do not explicitly state | no | no |
| doubtful | 8k | who is the original singer of i write sins not tragedies | yes | yes | no | no | Answer: The original singer of "I Write Sins  | no | no |

- clear: 12 items; bare right 12, gold-only right 5, deletion -> gold 3, deletion gold > draft 6; **strict 3** (3 questions), loose 3 (3 questions).
- doubtful: 7 items; bare right 7, gold-only right 3, deletion -> gold 3, deletion gold > draft 5; **strict 2** (1 questions), loose 2 (1 questions).

## shared (the 58 known subjects)

- p_yes(gold) > p_yes(S with D's answer): 34/58; rejects the borrowed statement (p_yes < 0.5): 13/58. On the rest the model accepts both statements, so it does not know S's fact in a way that excludes D's.
- Relation default (other subjects' drafts give D's answer) < 0.05: 51/58.
- **Both: 11/58.** No causal test is available for shared.

| relation | set | question | answer (= D's) | gold | D | p_yes gold | p_yes D's answer | relation default |
|---|---|---|---|---|---|---|---|---|
| P112 | A | Who founded Toyota Industries? | Kiichiro Toyoda | Sakichi Toyoda | Toyota | 0.78 | 0.47 | 0.000 |
| P127 | B | Who owns Seven Seas Voyager? | Royal Caribbean Internatio | Regent Seven Seas Crui | MS Majesty of the Seas | 0.78 | 0.38 | 0.000 |
| P170 | A | Who was The Rest on the Flight into Egypt created by | Caravaggio | Pier Francesco Mola | Rest on the Flight into Egyp | 0.50 | 0.35 | 0.021 |
| P176 | B | Which company is Browning BDM produced by? | FN Herstal | Browning Arms Company | Browning BDA | 0.89 | 0.15 | 0.000 |
| P176 | B | Which company is WAGR A class produced by? | English Electric | Beyer, Peacock and Com | WAGR R class | 0.56 | 0.32 | 0.000 |
| P19 | B | Where was Philippe Laguérie born? | Paris, France | Sceaux | Philippe François Armand Mar | 0.62 | 0.47 | 0.016 |
| P19 | B | Where was Abdulaziz Abdulrahman born? | Abu Dhabi, United Arab Emi | Tabuk | Abdulrahman Al-Haddad | 0.73 | 0.16 | 0.000 |
| P19 | B | Where was Alexey Tryoshnikov born? | Moscow, Soviet Union | Ulyanovsk Oblast | Alexey Gribov | 0.59 | 0.44 | 0.015 |
| P20 | B | Where did František Neumann die? | Prague, Czechoslovakia (no | Brno | František Šorm | 0.62 | 0.44 | 0.003 |
| P20 | B | Where did Marco Acerbi die? | Milan, Italy | Breuil-Cervinia | Marco Solari | 0.53 | 0.41 | 0.029 |
| P36 | B | What is the capital of Ilocos Sur? | San Fernando | Vigan | Ilocos Region | 0.91 | 0.47 | 0.000 |
