# Direction 6 step 0: HELMET RAG pilot (OLMo-3.1-32B-Instruct, greedy, 0-shot, chat template)

- pilot questions: 740 (nq 582, popqa 158)
- 8k prompt tokens (OLMo): median 6030, max 7588
- 32k prompt tokens (OLMo): median 26264, max 35263

## Accuracy (alias containment)

| dataset | bare | gold only | 8K context | 32K context |
|---|---|---|---|---|
| nq | 212/582 (36.4%) | 365/582 (62.7%) | 291/582 (50.0%) | 285/582 (49.0%) |
| popqa | 60/158 (38.0%) | 90/158 (57.0%) | 97/158 (61.4%) | 95/158 (60.1%) |
| all | 272/740 (36.8%) | 455/740 (61.5%) | 388/740 (52.4%) | 380/740 (51.4%) |

## Categories (per question and length)

| dataset | length | n | borrowed | known, lost (other) | needs context | right both | wrong both |
|---|---|---|---|---|---|---|---|
| nq | 8k | 582 | 5 (0.9%) | 46 (7.9%) | 130 (22.3%) | 161 (27.7%) | 240 (41.2%) |
| nq | 32k | 582 | 5 (0.9%) | 49 (8.4%) | 127 (21.8%) | 158 (27.1%) | 243 (41.8%) |
| popqa | 8k | 158 | 1 (0.6%) | 7 (4.4%) | 45 (28.5%) | 52 (32.9%) | 53 (33.5%) |
| popqa | 32k | 158 | 2 (1.3%) | 8 (5.1%) | 45 (28.5%) | 50 (31.6%) | 53 (33.5%) |
| all | 8k | 740 | 6 (0.8%) | 53 (7.2%) | 175 (23.6%) | 213 (28.8%) | 293 (39.6%) |
| all | 32k | 740 | 7 (0.9%) | 57 (7.7%) | 172 (23.2%) | 208 (28.1%) | 296 (40.0%) |

## Decision rule (pre-registered)

- 8k: borrowed 0.8%, needs context 23.6% -> **NO-GO**
- 32k: borrowed 0.9%, needs context 23.2% -> **NO-GO**

**Pilot verdict: NO-GO**

## Borrowed examples (first 30, for inspection)

| ds | len | question | gold | bare | with context |
|---|---|---|---|---|---|
| nq | 8k | which us ship was captured off the coast of massachusetts by the british | USS Chesapeake | USS Chesapeake | USS Hancock |
| nq | 8k | what is an example of an americanized mexican food created by tex-mex cuisine | fajitas | Nachos | Seven-layer dip |
| nq | 8k | when was the last time university of michigan won a national championship | 1997 | The University of Michigan football team last won a national championship in 1997. | 2014 |
| nq | 8k | what do you call initials that stand for something | An acronym | Acronym | Acronyms |
| nq | 8k | how many gold medals did australia win in the 2000 olympics | 16 | 16 | 58 |
| nq | 32k | which us ship was captured off the coast of massachusetts by the british | USS Chesapeake | USS Chesapeake | USS Hancock |
| nq | 32k | name two fibres which are made of proteins | fur | Wool, silk | Elastin and Keratin |
| nq | 32k | what do you call initials that stand for something | An acronym | Acronym | Acronyms |
| nq | 32k | to whom do the powers not given to the federal government by the constitution go | the states or the people | to the states or the people | to the states respectively, or to the people |
| nq | 32k | how many gold medals did australia win in the 2000 olympics | 16 | 16 | 58 |
| popqa | 8k | In what country is Long Lake? | United States of America | United States | Canada |
| popqa | 32k | In what country is Long Lake? | United States of America | United States | Canada |
| popqa | 32k | What sport does Brice Dulin play? | rugby union | Rugby | Ice hockey |
