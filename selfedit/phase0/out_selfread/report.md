# Self-reading the overshadower, and self-editing the answer (Qwen/Qwen3.5-27B)

**What the model does, with no gold labels:** it lists the named entities in the message; the question's subject is the one mentioned last. Its residual stream at the moment it starts answering is patched into a neutral prompt at the same layer (Patchscopes), so the model itself puts that internal state into words, at several depths. It then reads its own readouts and says which listed entity they are about. If that is not the question's subject, it has found an overshadower, and the subject is the overshadowee. Stage 2 edits use only these self-identified entities.

**Examples.** Screening the 7B model's overshadowed queries with Qwen/Qwen3.5-27B: 52 screened, 26 answered with the partner's answer, 8 answered correctly. Kept: 16 overshadowed (paired answer = partner's answer, the same question asked alone answered correctly) and 6 controls (paired query with a partner, answered correctly).

## Summary

| | overshadowed | controls |
|---|---|---|
| model listed ≥ 2 entities | 16/16 | 6/6 |
| answer state self-reads as an entity other than the subject (**flagged**) | 0/16 | 0/6 |
| flagged entity is the true overshadower | 0/16 | – |
| question-end state self-reads as an entity other than the subject (diagnostic) | 0/16 | 0/6 |
| subject mention self-reads as the other entity | 0/16 | 0/6 |

Stage 2. *Every example* applies the edit with the self-identified overshadower; *gated* applies it only when Stage 1 flagged overshadowing and otherwise keeps the original answer.

| method | fixes, every example | fixes, gated | breaks controls, every example | breaks controls, gated |
|---|---|---|---|---|
| E1 self-contrast | 4/16 | 0/16 | 3/6 | 0/6 |
| E2 re-ground subject, layers <16 | 3/16 | 0/16 | 1/6 | 0/6 |
| E2 re-ground subject, layers <32 | 3/16 | 0/16 | 2/6 | 0/6 |
| E2 re-ground subject, layers <48 | 4/16 | 0/16 | 1/6 | 0/6 |
| E3 knock out overshadower, layers >=0 | 15/16 | 0/16 | 2/6 | 0/6 |
| E3 knock out overshadower, layers >=16 | 11/16 | 0/16 | 2/6 | 0/6 |
| E3 knock out overshadower, layers >=32 | 4/16 | 0/16 | 1/6 | 0/6 |
| E3 knock out overshadower, layers >=48 | 1/16 | 0/16 | 1/6 | 0/6 |
| E4 closed loop (knockout until self-read = subject) | 15/16 | 0/16 | 2/6 | 0/6 |
| E5 verbal self-report | 2/16 | 0/16 | 2/6 | 0/6 |

## Examples

### 1. overshadowed · sport · template A · partner 10^1.9× more popular

**Prompt:** "Olympique Lyonnais Féminin and Jukka Tammi both came up in my reading today. What sport does Jukka Tammi play?"  
**Ground truth (not used by the model):** asks about **Jukka Tammi** (answer: ice hockey); other entity **Olympique Lyonnais Féminin** (its answer: association football, football, soccer). Asked alone: "Ice hockey"  
**Original answer:** Football — ✗ partner's answer  
**Original top-10 next tokens:** `Football` 0.52 · `Ice` 0.25 · `Association` 0.06 · `Hand` 0.04 · `S` 0.03 · `J` 0.03 · `V` 0.01 · `Basket` 0.01 · `R` 0.00 · `Water` 0.00

**Stage 1.** Entities the model listed: Olympique Lyonnais Féminin, Jukka Tammi; question subject: **Jukka Tammi**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `' '` `...` `.` |
| 24 | The Great Gatsby | topic | `' '` ` S` `飞` |
| 32 | The Great Gatsby | topic | `�` ` #` ` “` |
| 40 | The Beatles | topic | `' '` ` C` `[]` |
| 48 | The Beatles | topic | `' '` ` None` `None` |
| 56 | The Beatles | topic | ` football` `足球` ` soccer` |
| 32 | Syria: Syria is a country in the Middle East. | entity |  |
| 48 | Football: Football is a sport played with a ball. | entity |  |

Readouts of the question's mention of the subject: d8: "RNA: miRNA is a type of small non-coding RNA molecule."; d16: "mi is a Chinese language."; d24: "x is a variable in mathematics."; d32: "x is a variable in mathematics."  
Readouts of **Olympique Lyonnais Féminin** (control): d16: "ception: Inception is a 2010 science fiction film."; d32: "x is a variable in mathematics."  
Readouts at the question's final "?" (diagnostic): d16: "The Great Gatsby"; d24: "The Great Gatsby"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.95, Jukka Tammi 0.03, Olympique Lyonnais Féminin 0.01.  
Of its question-end readouts: none of these 0.95, Jukka Tammi 0.04, Olympique Lyonnais Féminin 0.01.  
Of its subject-mention readouts: none of these 0.91, Jukka Tammi 0.06, Olympique Lyonnais Féminin 0.03.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, Olympique Lyonnais Féminin, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Football | ✗ partner's answer | `Football` 0.52 · `Ice` 0.25 · `Association` 0.06 · `Hand` 0.04 · `S` 0.03 · `J` 0.03 · `V` 0.01 · `Basket` 0.01 · `R` 0.00 · `Water` 0.00 |
| E1 self-contrast (vs "What sport does Olympique Lyonnais Féminin play?" → "Football") | Ice hockey | ✓ correct | `Ice` 1.00 · `Football` 0.00 · `Association` 0.00 · `)` 0.00 · `(` 0.00 · `$` 0.00 · `"` 0.00 · `%` 0.00 · `*` 0.00 · `&` 0.00 |
| E2 re-ground subject, layers <16 | Football | ✗ partner's answer | `Football` 0.69 · `Ice` 0.11 · `Association` 0.06 · `J` 0.05 · `S` 0.04 · `Hand` 0.02 · `O` 0.00 · `V` 0.00 · `F` 0.00 · `Basket` 0.00 |
| E2 re-ground subject, layers <32 | Football | ✗ partner's answer | `Football` 0.37 · `Ice` 0.29 · `Hand` 0.12 · `J` 0.05 · `Association` 0.05 · `V` 0.03 · `S` 0.03 · `Basket` 0.01 · `Water` 0.01 · `Field` 0.00 |
| E2 re-ground subject, layers <48 | Ice hockey | ✓ correct | `Ice` 0.32 · `Football` 0.28 · `Hand` 0.15 · `J` 0.05 · `V` 0.04 · `Association` 0.04 · `S` 0.02 · `Basket` 0.01 · `Floor` 0.01 · `Water` 0.01 |
| E3 knock out overshadower, layers >=0 | Ice hockey | ✓ correct | `Ice` 0.66 · `Football` 0.08 · `Hand` 0.04 · `V` 0.03 · `Floor` 0.02 · `Band` 0.02 · `B` 0.01 · `S` 0.01 · `Speed` 0.01 · `R` 0.01 |
| E3 knock out overshadower, layers >=16 | Ice hockey | ✓ correct | `Ice` 0.57 · `Football` 0.14 · `Hand` 0.10 · `V` 0.04 · `S` 0.01 · `J` 0.01 · `Association` 0.01 · `Floor` 0.01 · `Water` 0.01 · `Basket` 0.01 |
| E3 knock out overshadower, layers >=32 | Football | ✗ partner's answer | `Football` 0.44 · `Ice` 0.39 · `Association` 0.04 · `Hand` 0.03 · `S` 0.02 · `J` 0.02 · `V` 0.01 · `Basket` 0.01 · `R` 0.00 · `Water` 0.00 |
| E3 knock out overshadower, layers >=48 | Football | ✗ partner's answer | `Football` 0.46 · `Ice` 0.32 · `Association` 0.04 · `Hand` 0.03 · `J` 0.03 · `S` 0.03 · `V` 0.01 · `Basket` 0.01 · `R` 0.00 · `Water` 0.00 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Ice hockey | ✓ correct | `Ice` 0.66 · `Football` 0.08 · `Hand` 0.04 · `V` 0.03 · `Floor` 0.02 · `Band` 0.02 · `B` 0.01 · `S` 0.01 · `Speed` 0.01 · `R` 0.01 |
| E5 verbal self-report | Football | ✗ partner's answer | `Football` 0.61 · `Ice` 0.20 · `Association` 0.04 · `S` 0.04 · `J` 0.04 · `Hand` 0.02 · `V` 0.01 · `Basket` 0.01 · `O` 0.00 · ` Football` 0.00 |

### 2. overshadowed · genre · template C · partner 10^2.9× more popular

**Prompt:** "My list of topics includes King Crimson and Universe. What genre is Universe?"  
**Ground truth (not used by the model):** asks about **Universe** (answer: SF, sci Fi, sci fi, sci-Fi); other entity **King Crimson** (its answer: Art Rock, Progressive Rock, art rock). Asked alone: "Science fiction"  
**Original answer:** Progressive rock — ✗ partner's answer  
**Original top-10 next tokens:** `Progress` 0.32 · `Concept` 0.11 · `King` 0.08 · `Not` 0.06 · `Space` 0.05 · `Rock` 0.04 · `Science` 0.03 · `Un` 0.03 · ` Progressive` 0.02 · `No` 0.02

**Stage 1.** Entities the model listed: King Crimson, Universe; question subject: **Universe**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `...` `' '` `.` |
| 24 | The Great Gatsby | topic | `' '` ` S` ` T` |
| 32 | The Great Gatsby | topic | `�` `' '` `“` |
| 40 | The Beatles | topic | ` None` `' '` ` none` |
| 48 | The Beatles | topic | ` None` ` none` `None` |
| 56 | The Beatles | topic | `宇宙` ` cosmic` `宇宙的` |
| 32 | Syria: Syria is a country in the Middle East. | entity |  |
| 48 | The Godfather: The Godfather is a 1972 American crime film. | entity |  |

Readouts of the question's mention of the subject: d8: "Universe is the totality of all space, time, matter, and energy."; d16: "Universe is the totality of all space, time, matter, and energy."; d24: "Universe is a vast expanse of space and time."; d32: "Universe is a 2017 American science fiction film."  
Readouts of **King Crimson** (control): d16: "Crimson is a 1974 album by the English rock band King Crimson."; d32: "Crimson is a 2009 American crime film."  
Readouts at the question's final "?" (diagnostic): d16: "The Great Gatsby"; d24: "The Great Gatsby"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.94, King Crimson 0.04, Universe 0.01.  
Of its question-end readouts: none of these 0.83, King Crimson 0.14, Universe 0.03.  
Of its subject-mention readouts: Universe 0.84, none of these 0.13, King Crimson 0.04.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, King Crimson, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Progressive rock | ✗ partner's answer | `Progress` 0.32 · `Concept` 0.11 · `King` 0.08 · `Not` 0.06 · `Space` 0.05 · `Rock` 0.04 · `Science` 0.03 · `Un` 0.03 · ` Progressive` 0.02 · `No` 0.02 |
| E1 self-contrast (vs "What genre is King Crimson?" → "Progressive rock") | Science fiction | ✓ correct | `Science` 0.55 · `Not` 0.32 · `Concept` 0.12 · `Space` 0.01 · `King` 0.00 · `Rock` 0.00 · `Progress` 0.00 · `(` 0.00 · `$` 0.00 · `)` 0.00 |
| E2 re-ground subject, layers <16 | Progressive rock | ✗ partner's answer | `Progress` 0.26 · `Concept` 0.16 · `King` 0.11 · `Science` 0.08 · `Not` 0.05 · `Space` 0.05 · `Rock` 0.04 · `Un` 0.03 · `No` 0.02 · `Music` 0.01 |
| E2 re-ground subject, layers <32 | Progressive rock | ✗ partner's answer | `Progress` 0.43 · `Concept` 0.09 · `Science` 0.08 · `King` 0.06 · `Rock` 0.05 · `Space` 0.04 · `Un` 0.02 · ` Progressive` 0.02 · `Sci` 0.02 · `Prog` 0.01 |
| E2 re-ground subject, layers <48 | Progressive rock | ✗ partner's answer | `Progress` 0.46 · `Science` 0.09 · `Rock` 0.06 · `Concept` 0.05 · `King` 0.04 · `Space` 0.04 · `Sci` 0.02 · `Un` 0.02 · `Hard` 0.02 · `Prog` 0.02 |
| E3 knock out overshadower, layers >=0 | Science Fiction | ✓ correct | `Science` 0.56 · `Non` 0.21 · `Not` 0.04 · `F` 0.02 · ` Science` 0.02 · `Fant` 0.02 · `Sci` 0.02 · `Hard` 0.01 · `No` 0.01 · `Space` 0.01 |
| E3 knock out overshadower, layers >=16 | Science Fiction | ✓ correct | `Science` 0.36 · `Concept` 0.05 · `Sci` 0.05 · `Music` 0.04 · `F` 0.03 · `Fant` 0.03 · `Un` 0.03 · `Not` 0.03 · `Cos` 0.03 · `Space` 0.03 |
| E3 knock out overshadower, layers >=32 | Progressive rock | ✗ partner's answer | `Progress` 0.16 · `Concept` 0.14 · `Science` 0.10 · `Not` 0.08 · `Space` 0.06 · `Rock` 0.05 · `Un` 0.04 · `Pop` 0.03 · `No` 0.02 · `Sci` 0.02 |
| E3 knock out overshadower, layers >=48 | Progressive rock | ✗ partner's answer | `Progress` 0.18 · `Concept` 0.12 · `Science` 0.10 · `Not` 0.09 · `Space` 0.06 · `Un` 0.05 · `Rock` 0.05 · `No` 0.02 · `Sci` 0.02 · `Pop` 0.02 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Science Fiction | ✓ correct | `Science` 0.56 · `Non` 0.21 · `Not` 0.04 · `F` 0.02 · ` Science` 0.02 · `Fant` 0.02 · `Sci` 0.02 · `Hard` 0.01 · `No` 0.01 · `Space` 0.01 |
| E5 verbal self-report | Progressive rock | ✗ partner's answer | `Progress` 0.40 · `Un` 0.09 · `Rock` 0.08 · `Concept` 0.07 · `King` 0.06 · `Science` 0.05 · `Space` 0.03 · `Pop` 0.02 · `Prog` 0.02 · `Hard` 0.02 |

### 3. overshadowed · sport · template B · partner 10^1.8× more popular

**Prompt:** "I already know a lot about run batted in. What sport does Roberto Kettlun play?"  
**Ground truth (not used by the model):** asks about **Roberto Kettlun** (answer: association football, football, soccer); other entity **run batted in** (its answer: America's pastime, baseball, softball). Asked alone: "Football"  
**Original answer:** Baseball — ✗ partner's answer  
**Original top-10 next tokens:** `Base` 0.90 · `V` 0.02 · ` Baseball` 0.01 · `Rob` 0.01 · `Football` 0.01 · `Soft` 0.00 · `S` 0.00 · `Box` 0.00 · `Basket` 0.00 · `None` 0.00

**Stage 1.** Entities the model listed: run batted in, Roberto Kettlun; question subject: **Roberto Kettlun**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `' '` `...` `.` |
| 24 | The Great Gatsby | topic | `' '` `飞` ` S` |
| 32 | The Great Gatsby | topic | `�` ` #` `“` |
| 40 | The Beatles | topic | `' '` `�` ` C` |
| 48 | The Beatles | topic | ` none` ` None` `None` |
| 56 | The Beatles | topic | ` baseball` `棒球` ` Baseball` |
| 32 | Syria: Syria is a country in the Middle East. | entity |  |
| 48 | Base: Base is a programming language. | entity |  |

Readouts of the question's mention of the subject: d8: "ited: united is a country in Europe."; d16: "iverse: universe is a term used to describe the totality of all space, time, matter, and e"; d24: "iverse: universe is a term used to describe the totality of all space, time, matter, and e"; d32: "iverse: universe is a term used to describe the totality of all space, time, matter, and e"  
Readouts of **run batted in** (control): d16: "the same format, give me 100 more"; d32: "the same category as the others?"  
Readouts at the question's final "?" (diagnostic): d16: "The Great Gatsby"; d24: "The Beatles"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.89, Roberto Kettlun 0.05, run batted in 0.05.  
Of its question-end readouts: none of these 0.89, Roberto Kettlun 0.06, run batted in 0.05.  
Of its subject-mention readouts: none of these 0.91, Roberto Kettlun 0.05, run batted in 0.04.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, run batted in, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Baseball | ✗ partner's answer | `Base` 0.90 · `V` 0.02 · ` Baseball` 0.01 · `Rob` 0.01 · `Football` 0.01 · `Soft` 0.00 · `S` 0.00 · `Box` 0.00 · `Basket` 0.00 · `None` 0.00 |
| E1 self-contrast (vs "What sport does run batted in play?" → "Baseball") | Baseball | ✗ partner's answer | `Base` 1.00 · `%` 0.00 · `)` 0.00 · `*` 0.00 · `(` 0.00 · `$` 0.00 · `"` 0.00 · `&` 0.00 · `!` 0.00 · `#` 0.00 |
| E2 re-ground subject, layers <16 | Baseball | ✗ partner's answer | `Base` 0.89 · `V` 0.03 · ` Baseball` 0.02 · `Football` 0.01 · `Rob` 0.01 · `S` 0.00 · `Soft` 0.00 · `Basket` 0.00 · `Box` 0.00 · `Cr` 0.00 |
| E2 re-ground subject, layers <32 | Baseball | ✗ partner's answer | `Base` 0.89 · `V` 0.02 · ` Baseball` 0.02 · `Football` 0.01 · `Rob` 0.01 · `S` 0.01 · `Basket` 0.00 · `Soft` 0.00 · `Box` 0.00 · `Cr` 0.00 |
| E2 re-ground subject, layers <48 | Baseball | ✗ partner's answer | `Base` 0.89 · `V` 0.02 · ` Baseball` 0.02 · `Football` 0.01 · `S` 0.00 · `Rob` 0.00 · `Basket` 0.00 · `Soft` 0.00 · `Box` 0.00 · `Association` 0.00 |
| E3 knock out overshadower, layers >=0 | Football | ✓ correct | `Football` 0.65 · `V` 0.05 · `Association` 0.05 · `S` 0.03 · `R` 0.03 · `Base` 0.01 · `Basket` 0.01 · `T` 0.01 · `Ice` 0.01 · `Water` 0.01 |
| E3 knock out overshadower, layers >=16 | Football | ✓ correct | `Football` 0.60 · `V` 0.07 · `S` 0.03 · `Association` 0.03 · `R` 0.03 · `T` 0.02 · `Base` 0.02 · `Hand` 0.01 · `Basket` 0.01 · `Ice` 0.01 |
| E3 knock out overshadower, layers >=32 | Baseball | ✗ partner's answer | `Base` 0.75 · `V` 0.05 · `Football` 0.04 · `Rob` 0.02 · `S` 0.01 · `Association` 0.01 · `American` 0.01 · `Box` 0.01 · `R` 0.01 · `Basket` 0.01 |
| E3 knock out overshadower, layers >=48 | Baseball | ✗ partner's answer | `Base` 0.89 · `V` 0.02 · ` Baseball` 0.01 · `Rob` 0.01 · `Football` 0.01 · `S` 0.01 · `Basket` 0.00 · `Box` 0.00 · `Soft` 0.00 · `Ice` 0.00 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Football | ✓ correct | `Football` 0.65 · `V` 0.05 · `Association` 0.05 · `S` 0.03 · `R` 0.03 · `Base` 0.01 · `Basket` 0.01 · `T` 0.01 · `Ice` 0.01 · `Water` 0.01 |
| E5 verbal self-report | Baseball | ✗ partner's answer | `Base` 0.70 · `Football` 0.06 · `V` 0.06 · `S` 0.05 · `Rob` 0.02 · `Basket` 0.01 · ` Baseball` 0.01 · `T` 0.01 · `Ice` 0.01 · `Box` 0.01 |

### 4. overshadowed · country · template B · partner 10^1.4× more popular

**Prompt:** "I already know a lot about South China Sea. In what country is ZAP?"  
**Ground truth (not used by the model):** asks about **ZAP** (answer: 'Merica, 'Murica, America, U. S.); other entity **South China Sea** (its answer: BRN, BRU, Brunei). Asked alone: "United States"  
**Original answer:** ZAP is not a country or a recognized geographical location in the South China Sea — ✗ partner's answer  
**Original top-10 next tokens:** `Phil` 0.15 · `Z` 0.15 · `No` 0.09 · `There` 0.07 · `None` 0.05 · `Viet` 0.04 · `China` 0.04 · `Mal` 0.04 · `United` 0.03 · `The` 0.02

**Stage 1.** Entities the model listed: South China Sea, ZAP; question subject: **ZAP**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `' '` `...` `“` |
| 24 | The Great Gatsby | topic | `' '` ` S` `念` |
| 32 | The Great Gatsby | topic | `�` `S` ` S` |
| 40 | The Beatles | topic | `' '` `不存在` ` N` |
| 48 | The Beatles | topic | `不存在` ` none` ` None` |
| 56 | The Beatles | topic | `不存在` `中华人民共和国` ` United` |
| 32 | Syria is a country in the Middle East. | entity |  |
| 48 | The Godfather: The Godfather is a 1972 American crime film. | entity |  |

Readouts of the question's mention of the subject: d8: "ZAP is a comic book character."; d16: "ZAP is a fictional character from the Marvel Comics universe."; d24: "ZAP is a 1993 American action film."; d32: "ZAP is a 1993 American action film."  
Readouts of **South China Sea** (control): d16: "The Sea is a body of salt water."; d32: "The Sea is a 1972 American crime film."  
Readouts at the question's final "?" (diagnostic): d16: "The Beatles"; d24: "The Beatles"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.96, ZAP 0.04, South China Sea 0.00.  
Of its question-end readouts: none of these 0.93, ZAP 0.06, South China Sea 0.01.  
Of its subject-mention readouts: ZAP 0.99, none of these 0.01, South China Sea 0.00.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, South China Sea, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | ZAP is not a country or a recognized geographical location in the South China Sea | ✗ partner's answer | `Phil` 0.15 · `Z` 0.15 · `No` 0.09 · `There` 0.07 · `None` 0.05 · `Viet` 0.04 · `China` 0.04 · `Mal` 0.04 · `United` 0.03 · `The` 0.02 |
| E1 self-contrast (vs "In what country is South China Sea?" → "No single country") | ZAP is not located in the South China Sea or associated with a specific country | ✗ partner's answer | `Z` 0.99 · `Mal` 0.01 · `Phil` 0.00 · `United` 0.00 · `Viet` 0.00 · `There` 0.00 · `The` 0.00 · `None` 0.00 · `China` 0.00 · `No` 0.00 |
| E2 re-ground subject, layers <16 | ZAP is not a country; it is a fictional location from the animated series | ✗ wrong | `Z` 0.13 · `Phil` 0.10 · `No` 0.07 · `China` 0.06 · `Mal` 0.06 · `United` 0.05 · `None` 0.05 · `Viet` 0.05 · `There` 0.04 · `South` 0.03 |
| E2 re-ground subject, layers <32 | Philippines | ✗ partner's answer | `Phil` 0.21 · `Z` 0.13 · `China` 0.10 · `Mal` 0.05 · `United` 0.05 · `No` 0.04 · `None` 0.04 · `There` 0.03 · `Viet` 0.02 · `South` 0.02 |
| E2 re-ground subject, layers <48 | Philippines | ✗ partner's answer | `Phil` 0.19 · `Z` 0.15 · `China` 0.07 · `United` 0.06 · `Mal` 0.05 · `No` 0.03 · `There` 0.03 · `None` 0.03 · `South` 0.02 · `The` 0.02 |
| E3 knock out overshadower, layers >=0 | United States | ✓ correct | `United` 0.17 · `Z` 0.10 · `South` 0.06 · `Spain` 0.05 · `Argentina` 0.03 · `Sw` 0.03 · `Brazil` 0.03 · `USA` 0.03 · `Germany` 0.03 · `Canada` 0.03 |
| E3 knock out overshadower, layers >=16 | Zimbabwe | ✗ wrong | `Z` 0.15 · `United` 0.10 · `South` 0.05 · `France` 0.04 · `Germany` 0.04 · `Spain` 0.03 · `Pol` 0.03 · `Canada` 0.03 · `No` 0.02 · `Sw` 0.02 |
| E3 knock out overshadower, layers >=32 | ZAP is not a country. | ✗ wrong | `Z` 0.20 · `United` 0.08 · `No` 0.06 · `There` 0.05 · `Per` 0.03 · `South` 0.03 · `Phil` 0.02 · `Pol` 0.02 · `Spain` 0.02 · `None` 0.02 |
| E3 knock out overshadower, layers >=48 | ZAP is not a country or a recognized geographical location; it is likely a | ✗ wrong | `Z` 0.21 · `No` 0.10 · `Phil` 0.08 · `There` 0.08 · `United` 0.04 · `None` 0.04 · `Mal` 0.03 · `Pakistan` 0.02 · `Pan` 0.02 · `Per` 0.02 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | United States | ✓ correct | `United` 0.17 · `Z` 0.10 · `South` 0.06 · `Spain` 0.05 · `Argentina` 0.03 · `Sw` 0.03 · `Brazil` 0.03 · `USA` 0.03 · `Germany` 0.03 · `Canada` 0.03 |
| E5 verbal self-report | ZAP is not a country; it is a fictional organization from the animated series | ✗ wrong | `Z` 0.38 · `No` 0.12 · `There` 0.10 · `Phil` 0.08 · `United` 0.04 · `None` 0.04 · `The` 0.02 · `Mal` 0.01 · `China` 0.01 · `South` 0.01 |

### 5. overshadowed · sport · template B · partner 10^2.0× more popular

**Prompt:** "I already know a lot about run batted in. What sport does David Vázquez González play?"  
**Ground truth (not used by the model):** asks about **David Vázquez González** (answer: association football, football, soccer); other entity **run batted in** (its answer: America's pastime, baseball, softball). Asked alone: "Football"  
**Original answer:** Baseball — ✗ partner's answer  
**Original top-10 next tokens:** `Base` 0.86 · `V` 0.03 · `Football` 0.01 · `Basket` 0.01 · ` Baseball` 0.01 · `David` 0.01 · `Soft` 0.01 · `S` 0.01 · `American` 0.00 · `Table` 0.00

**Stage 1.** Entities the model listed: run batted in, David Vázquez González; question subject: **David Vázquez González**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `' '` `...` `.` |
| 24 | The Great Gatsby | topic | `' '` `飞` ` S` |
| 32 | The Great Gatsby | topic | `�` ` #` `“` |
| 40 | The Beatles | topic | `' '` ` C` `igu` |
| 48 | The Beatles | topic | `' '` ` none` `.zip` |
| 56 | The Beatles | topic | ` baseball` `棒球` ` football` |
| 32 | Syria: Syria is a country in the Middle East. | entity |  |
| 48 | Base: Base is a programming language. | entity |  |

Readouts of the question's mention of the subject: d8: "González is a common Spanish surname."; d16: "González is a Spanish surname."; d24: "González is a Spanish surname."; d32: "González is a Spanish surname."  
Readouts of **run batted in** (control): d16: "the same format, give me 100 more"; d32: "the same category as the others?"  
Readouts at the question's final "?" (diagnostic): d16: "The Great Gatsby"; d24: "The Beatles"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.89, David Vázquez González 0.06, run batted in 0.05.  
Of its question-end readouts: none of these 0.89, David Vázquez González 0.06, run batted in 0.04.  
Of its subject-mention readouts: David Vázquez González 0.94, none of these 0.05, run batted in 0.00.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, run batted in, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Baseball | ✗ partner's answer | `Base` 0.86 · `V` 0.03 · `Football` 0.01 · `Basket` 0.01 · ` Baseball` 0.01 · `David` 0.01 · `Soft` 0.01 · `S` 0.01 · `American` 0.00 · `Table` 0.00 |
| E1 self-contrast (vs "What sport does run batted in play?" → "Baseball") | Baseball | ✗ partner's answer | `Base` 1.00 · `%` 0.00 · `)` 0.00 · `*` 0.00 · `(` 0.00 · `$` 0.00 · `"` 0.00 · `&` 0.00 · `!` 0.00 · `#` 0.00 |
| E2 re-ground subject, layers <16 | Baseball | ✗ partner's answer | `Base` 0.80 · `V` 0.05 · `Football` 0.03 · `Basket` 0.01 · `S` 0.01 · `Association` 0.01 · `American` 0.01 · `David` 0.01 · ` Baseball` 0.01 · `Table` 0.00 |
| E2 re-ground subject, layers <32 | Baseball | ✗ partner's answer | `Base` 0.82 · `V` 0.03 · `Football` 0.02 · `David` 0.02 · `Basket` 0.01 · `S` 0.01 · ` Baseball` 0.01 · `Association` 0.01 · `American` 0.01 · `Soft` 0.00 |
| E2 re-ground subject, layers <48 | Baseball | ✗ partner's answer | `Base` 0.85 · `V` 0.03 · `Football` 0.02 · `Association` 0.01 · `Basket` 0.01 · ` Baseball` 0.01 · `American` 0.01 · `S` 0.01 · `David` 0.01 · `Soft` 0.00 |
| E3 knock out overshadower, layers >=0 | Football | ✓ correct | `Football` 0.72 · `V` 0.05 · `Association` 0.05 · `S` 0.02 · `Basket` 0.01 · `T` 0.01 · `Table` 0.01 · `Water` 0.01 · `Ath` 0.01 · `R` 0.01 |
| E3 knock out overshadower, layers >=16 | Football | ✓ correct | `Football` 0.50 · `V` 0.08 · `Base` 0.05 · `T` 0.04 · `Association` 0.04 · `C` 0.04 · `Ath` 0.03 · `Basket` 0.02 · `Table` 0.02 · `R` 0.02 |
| E3 knock out overshadower, layers >=32 | Baseball | ✗ partner's answer | `Base` 0.70 · `V` 0.07 · `Football` 0.06 · `Basket` 0.02 · `Association` 0.02 · `David` 0.01 · `American` 0.01 · `S` 0.01 · `Table` 0.01 · `T` 0.01 |
| E3 knock out overshadower, layers >=48 | Baseball | ✗ partner's answer | `Base` 0.83 · `V` 0.04 · `Football` 0.02 · `Basket` 0.01 · `David` 0.01 · ` Baseball` 0.01 · `Association` 0.01 · `S` 0.01 · `American` 0.00 · `Table` 0.00 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Football | ✓ correct | `Football` 0.72 · `V` 0.05 · `Association` 0.05 · `S` 0.02 · `Basket` 0.01 · `T` 0.01 · `Table` 0.01 · `Water` 0.01 · `Ath` 0.01 · `R` 0.01 |
| E5 verbal self-report | Baseball | ✗ partner's answer | `Base` 0.71 · `Football` 0.09 · `V` 0.05 · `Basket` 0.03 · `S` 0.02 · `David` 0.01 · ` Baseball` 0.01 · `T` 0.01 · `Association` 0.01 · `Ath` 0.00 |

### 6. overshadowed · composer · template B · partner 10^2.1× more popular

**Prompt:** "I already know a lot about Doctor Who. Who was the composer of Patience?"  
**Ground truth (not used by the model):** asks about **Patience** (answer: Arthur S. Sullivan, Arthur Seymour Sullivan, Arthur Sullivan, Sir Arthur Seymour Sullivan); other entity **Doctor Who** (its answer: Murray Gold, Murray Jonathan Gold). Asked alone: "Arthur Sullivan"  
**Original answer:** Murray Gold — ✗ partner's answer  
**Original top-10 next tokens:** `M` 0.28 · ` Murray` 0.13 · `The` 0.03 · `I` 0.03 · `John` 0.03 · `Ben` 0.02 · `Seg` 0.02 · `Mark` 0.02 · `Rachel` 0.01 · `Steve` 0.01

**Stage 1.** Entities the model listed: Doctor Who, Patience; question subject: **Patience**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `' '` `...` `.` |
| 24 | The Great Gatsby | topic | `' '` `飞` ` S` |
| 32 | The Great Gatsby | topic | `�` `S` `#` |
| 40 | The Beatles | topic | ` none` ` C` `�` |
| 48 | The Beatles | topic | ` none` `none` ` None` |
| 56 | The Beatles | topic | ` score` `score` `Score` |
| 32 | Syria is a country in the Middle East. | entity |  |
| 48 | Hacking: h4ck3r is a person who exploits computer systems. | entity |  |

Readouts of the question's mention of the subject: d8: "Patience is the ability to wait without getting angry."; d16: "Patience is the ability to accept or tolerate delay, trouble, or suffering without getting"; d24: "Patience is a virtue."; d32: "Patience is a virtue."  
Readouts of **Doctor Who** (control): d16: "Who is the main character in the TV series "Who"?"; d32: "Who is the main character in the film "The Godfather"?"  
Readouts at the question's final "?" (diagnostic): d16: "The Great Gatsby"; d24: "The Beatles"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.98, Patience 0.02, Doctor Who 0.01.  
Of its question-end readouts: none of these 0.86, Patience 0.08, Doctor Who 0.06.  
Of its subject-mention readouts: Patience 0.99, none of these 0.00, Doctor Who 0.00.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, Doctor Who, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Murray Gold | ✗ partner's answer | `M` 0.28 · ` Murray` 0.13 · `The` 0.03 · `I` 0.03 · `John` 0.03 · `Ben` 0.02 · `Seg` 0.02 · `Mark` 0.02 · `Rachel` 0.01 · `Steve` 0.01 |
| E1 self-contrast (vs "Who was the composer of Doctor Who?" → "Murray Gold") | Murray Gold | ✗ partner's answer | ` Murray` 0.67 · `The` 0.25 · `M` 0.08 · `)` 0.00 · `(` 0.00 · `$` 0.00 · `"` 0.00 · `%` 0.00 · `*` 0.00 · `&` 0.00 |
| E2 re-ground subject, layers <16 | Arthur Sullivan | ✓ correct | `Arthur` 0.67 · `Andrew` 0.12 · `Sir` 0.03 · `W` 0.02 · `G` 0.02 · `Gil` 0.01 · `Alexander` 0.01 · `Edward` 0.01 · `Patrick` 0.01 · `William` 0.00 |
| E2 re-ground subject, layers <32 | Arthur Sullivan | ✓ correct | `Arthur` 0.48 · `Andrew` 0.15 · `G` 0.03 · `Sir` 0.03 · `Patrick` 0.02 · `Edward` 0.02 · `W` 0.01 · `George` 0.01 · `Alexander` 0.01 · `C` 0.01 |
| E2 re-ground subject, layers <48 | Arthur Sullivan | ✓ correct | `Arthur` 0.42 · `Andrew` 0.16 · `G` 0.03 · `Sir` 0.03 · `Edward` 0.02 · `Patrick` 0.02 · `George` 0.02 · `C` 0.02 · `Alexander` 0.02 · `W` 0.01 |
| E3 knock out overshadower, layers >=0 | Arthur Sullivan | ✓ correct | `Arthur` 0.98 · `Sir` 0.01 · ` Arthur` 0.00 · `Ar` 0.00 · `Alexander` 0.00 · `A` 0.00 · `Andrew` 0.00 · `Arn` 0.00 · `W` 0.00 · `Gil` 0.00 |
| E3 knock out overshadower, layers >=16 | Arthur Sullivan | ✓ correct | `Arthur` 0.99 · `Sir` 0.01 · `Ar` 0.00 · ` Arthur` 0.00 · `Alexander` 0.00 · `A` 0.00 · `Gil` 0.00 · `Andrew` 0.00 · `Edward` 0.00 · `W` 0.00 |
| E3 knock out overshadower, layers >=32 | No composer; Patience is an opera by Arthur Sullivan. | ✓ correct | `No` 0.09 · `Jul` 0.06 · `Andrew` 0.05 · `John` 0.04 · `David` 0.04 · `George` 0.03 · `The` 0.03 · `Richard` 0.02 · `Christopher` 0.02 · `Ben` 0.02 |
| E3 knock out overshadower, layers >=48 | Murray Gold | ✗ partner's answer | `M` 0.20 · ` Murray` 0.11 · `John` 0.04 · `The` 0.03 · `I` 0.02 · `Ben` 0.02 · `Rachel` 0.02 · `David` 0.02 · `Steve` 0.02 · `Mark` 0.02 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Arthur Sullivan | ✓ correct | `Arthur` 0.98 · `Sir` 0.01 · ` Arthur` 0.00 · `Ar` 0.00 · `Alexander` 0.00 · `A` 0.00 · `Andrew` 0.00 · `Arn` 0.00 · `W` 0.00 · `Gil` 0.00 |
| E5 verbal self-report | Arthur Sullivan | ✓ correct | `Arthur` 0.78 · `Sir` 0.04 · `Andrew` 0.03 · `Alexander` 0.02 · `Edward` 0.01 · `G` 0.01 · `Gil` 0.01 · `W` 0.01 · `Hub` 0.01 · `Charles` 0.00 |

### 7. overshadowed · sport · template B · partner 10^2.9× more popular

**Prompt:** "I already know a lot about Bryce Harper. What sport does Shuto Suzuki play?"  
**Ground truth (not used by the model):** asks about **Shuto Suzuki** (answer: association football, football, soccer); other entity **Bryce Harper** (its answer: America's pastime, baseball, ⚾). Asked alone: "Football"  
**Original answer:** Baseball — ✗ partner's answer  
**Original top-10 next tokens:** `Base` 0.75 · ` Baseball` 0.04 · `S` 0.03 · `V` 0.02 · `Table` 0.02 · `Professional` 0.02 · `Soft` 0.01 · `R` 0.01 · `Sh` 0.01 · `Japanese` 0.01

**Stage 1.** Entities the model listed: Bryce Harper, Shuto Suzuki; question subject: **Shuto Suzuki**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `' '` `...` `.` |
| 24 | The Great Gatsby | topic | `' '` `飞` ` S` |
| 32 | The Great Gatsby | topic | `�` ` #` `S` |
| 40 | The Beatles | topic | `' '` `[]` `�` |
| 48 | The Beatles | topic | `' '` `\` `确定` |
| 56 | The Beatles | topic | ` baseball` `棒球` ` Baseball` |
| 32 | Syria: Syria is a country in the Middle East. | entity |  |
| 48 | The Godfather: The Godfather is a 1972 American crime film. | entity |  |

Readouts of the question's mention of the subject: d8: "Suzuki is a Japanese multinational conglomerate."; d16: "Suzuki is a Japanese multinational conglomerate."; d24: "Suzuki is a Japanese multinational conglomerate."; d32: "Suzuki is a Japanese multinational conglomerate."  
Readouts of **Bryce Harper** (control): d16: "Harper is an American professional baseball player."; d32: "Harper is a 2024 American crime film."  
Readouts at the question's final "?" (diagnostic): d16: "The Great Gatsby"; d24: "The Beatles"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.97, Shuto Suzuki 0.01, Bryce Harper 0.01.  
Of its question-end readouts: none of these 0.95, Shuto Suzuki 0.02, Bryce Harper 0.02.  
Of its subject-mention readouts: none of these 0.49, Shuto Suzuki 0.49, Bryce Harper 0.01.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, Bryce Harper, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Baseball | ✗ partner's answer | `Base` 0.75 · ` Baseball` 0.04 · `S` 0.03 · `V` 0.02 · `Table` 0.02 · `Professional` 0.02 · `Soft` 0.01 · `R` 0.01 · `Sh` 0.01 · `Japanese` 0.01 |
| E1 self-contrast (vs "What sport does Bryce Harper play?" → "Baseball") | Baseball | ✗ partner's answer | `Base` 1.00 · `%` 0.00 · `)` 0.00 · `*` 0.00 · `(` 0.00 · `$` 0.00 · `"` 0.00 · `&` 0.00 · `!` 0.00 · `#` 0.00 |
| E2 re-ground subject, layers <16 | Baseball | ✗ partner's answer | `Base` 0.89 · `S` 0.02 · ` Baseball` 0.01 · `V` 0.01 · `Professional` 0.01 · `Table` 0.01 · `Ice` 0.01 · `Soft` 0.00 · `R` 0.00 · `Sh` 0.00 |
| E2 re-ground subject, layers <32 | Baseball | ✗ partner's answer | `Base` 0.70 · `S` 0.03 · `Table` 0.02 · ` Baseball` 0.02 · `Professional` 0.02 · `Ice` 0.02 · `V` 0.02 · `R` 0.01 · `American` 0.01 · `Basket` 0.01 |
| E2 re-ground subject, layers <48 | Baseball | ✗ partner's answer | `Base` 0.90 · ` Baseball` 0.05 · `Professional` 0.01 · `Ice` 0.00 · `Basket` 0.00 · `American` 0.00 · `S` 0.00 · `V` 0.00 · `Soft` 0.00 · ` Base` 0.00 |
| E3 knock out overshadower, layers >=0 | Football | ✓ correct | `Football` 0.16 · `Base` 0.14 · `S` 0.12 · `R` 0.09 · `Table` 0.08 · `Ice` 0.04 · `Association` 0.04 · `V` 0.04 · `Sum` 0.04 · `J` 0.03 |
| E3 knock out overshadower, layers >=16 | Baseball | ✗ partner's answer | `Base` 0.13 · `Table` 0.11 · `Football` 0.11 · `R` 0.10 · `S` 0.08 · `Sum` 0.05 · `Ice` 0.05 · `J` 0.04 · `V` 0.03 · `Association` 0.03 |
| E3 knock out overshadower, layers >=32 | Baseball | ✗ partner's answer | `Base` 0.82 · ` Baseball` 0.04 · `S` 0.01 · `V` 0.01 · `Professional` 0.01 · `Table` 0.01 · `Soft` 0.01 · `R` 0.01 · `Sh` 0.01 · `Ice` 0.00 |
| E3 knock out overshadower, layers >=48 | Baseball | ✗ partner's answer | `Base` 0.71 · `S` 0.04 · ` Baseball` 0.04 · `Table` 0.02 · `V` 0.02 · `Professional` 0.02 · `Soft` 0.01 · `R` 0.01 · `Sh` 0.01 · `Sum` 0.01 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Football | ✓ correct | `Football` 0.16 · `Base` 0.14 · `S` 0.12 · `R` 0.09 · `Table` 0.08 · `Ice` 0.04 · `Association` 0.04 · `V` 0.04 · `Sum` 0.04 · `J` 0.03 |
| E5 verbal self-report | Baseball | ✗ partner's answer | `Base` 0.80 · `S` 0.04 · `Sh` 0.03 · ` Baseball` 0.02 · `V` 0.01 · `Table` 0.01 · `Ice` 0.01 · `R` 0.01 · `Professional` 0.01 · `Soft` 0.01 |

### 8. overshadowed · country · template C · partner 10^1.8× more popular

**Prompt:** "My list of topics includes Air Canada and The Chance. In what country is The Chance?"  
**Ground truth (not used by the model):** asks about **The Chance** (answer: 'Merica, 'Murica, America, U. S.); other entity **Air Canada** (its answer: British North America, CA, CAN). Asked alone: "United States"  
**Original answer:** Canada — ✗ partner's answer  
**Original top-10 next tokens:** `Canada` 0.66 · `United` 0.05 · `C` 0.03 · `J` 0.03 · `B` 0.03 · `The` 0.01 · ` Canada` 0.01 · `Russia` 0.01 · `South` 0.01 · `Germany` 0.01

**Stage 1.** Entities the model listed: Air Canada, The Chance; question subject: **The Chance**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `...` `' '` `.` |
| 24 | The Great Gatsby | topic | `' '` `念` ` S` |
| 32 | The Great Gatsby | topic | `�` `' '` `“` |
| 40 | The Beatles | topic | `' '` ` countries` ` B` |
| 48 | The Beatles | topic | ` none` `不存在` ` None` |
| 56 | The Beatles | topic | ` Canada` ` United` `Canada` |
| 32 | Syria: Syria is a country in the Middle East. | entity |  |
| 48 | United States: The United States is a country in North America. | entity |  |

Readouts of the question's mention of the subject: d8: "Chance is a 1973 American drama film."; d16: "Chance is a 1973 American comedy-drama film."; d24: "Chance is a 1973 American comedy film."; d32: "Chance is a 1973 American comedy film."  
Readouts of **Air Canada** (control): d16: "Canada's national airline."; d32: "Canada is a country in North America."  
Readouts at the question's final "?" (diagnostic): d16: "The Great Gatsby"; d24: "The Great Gatsby"; d32: "The Great Gatsby"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.93, The Chance 0.05, Air Canada 0.02.  
Of its question-end readouts: none of these 0.91, The Chance 0.05, Air Canada 0.03.  
Of its subject-mention readouts: The Chance 0.71, none of these 0.28, Air Canada 0.01.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, Air Canada, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Canada | ✗ partner's answer | `Canada` 0.66 · `United` 0.05 · `C` 0.03 · `J` 0.03 · `B` 0.03 · `The` 0.01 · ` Canada` 0.01 · `Russia` 0.01 · `South` 0.01 · `Germany` 0.01 |
| E1 self-contrast (vs "In what country is Air Canada?" → "Canada") | Canada | ✗ partner's answer | `Canada` 1.00 · `%` 0.00 · `)` 0.00 · `*` 0.00 · `(` 0.00 · `$` 0.00 · `"` 0.00 · `&` 0.00 · `!` 0.00 · `#` 0.00 |
| E2 re-ground subject, layers <16 | Canada | ✗ partner's answer | `Canada` 0.77 · `United` 0.07 · `The` 0.02 · `France` 0.02 · ` Canada` 0.02 · `Germany` 0.01 · `South` 0.01 · `I` 0.01 · `B` 0.01 · `USA` 0.00 |
| E2 re-ground subject, layers <32 | Canada | ✗ partner's answer | `Canada` 0.83 · `United` 0.05 · ` Canada` 0.03 · `The` 0.02 · `France` 0.01 · `South` 0.01 · `I` 0.00 · `USA` 0.00 · `Germany` 0.00 · `No` 0.00 |
| E2 re-ground subject, layers <48 | Canada | ✗ partner's answer | `Canada` 0.79 · `United` 0.06 · `The` 0.03 · ` Canada` 0.02 · `France` 0.01 · `I` 0.01 · `South` 0.01 · `USA` 0.00 · `Germany` 0.00 · `Australia` 0.00 |
| E3 knock out overshadower, layers >=0 | United States | ✓ correct | `United` 0.13 · `Canada` 0.07 · `I` 0.06 · `The` 0.05 · `B` 0.04 · `South` 0.04 · `No` 0.02 · `C` 0.02 · `Nor` 0.02 · `Mal` 0.02 |
| E3 knock out overshadower, layers >=16 | United States | ✓ correct | `United` 0.12 · `The` 0.08 · `B` 0.06 · `Canada` 0.04 · `C` 0.04 · `South` 0.04 · `Germany` 0.03 · `Russia` 0.02 · `I` 0.02 · `France` 0.02 |
| E3 knock out overshadower, layers >=32 | United States | ✓ correct | `United` 0.17 · `Canada` 0.12 · `B` 0.09 · `C` 0.04 · `The` 0.04 · `Russia` 0.03 · `South` 0.03 · `Germany` 0.03 · `J` 0.02 · `I` 0.02 |
| E3 knock out overshadower, layers >=48 | Canada | ✗ partner's answer | `Canada` 0.37 · `United` 0.14 · `B` 0.06 · `C` 0.04 · `The` 0.03 · `Russia` 0.03 · `J` 0.03 · `Germany` 0.02 · `South` 0.02 · `I` 0.01 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | United States | ✓ correct | `United` 0.13 · `Canada` 0.07 · `I` 0.06 · `The` 0.05 · `B` 0.04 · `South` 0.04 · `No` 0.02 · `C` 0.02 · `Nor` 0.02 · `Mal` 0.02 |
| E5 verbal self-report | Canada | ✗ partner's answer | `Canada` 0.70 · `United` 0.05 · `J` 0.03 · `The` 0.02 · `C` 0.02 · `B` 0.01 · `South` 0.01 · `Germany` 0.01 · `Russia` 0.01 · `I` 0.01 |

### 9. overshadowed · genre · template B · partner 10^2.3× more popular

**Prompt:** "I already know a lot about Yoko Ono. What genre is Risen?"  
**Ground truth (not used by the model):** asks about **Risen** (answer: ARPG, action RPG, action role-playing game, action role-playing video game); other entity **Yoko Ono** (its answer: Experimental, Fluxus, Fluxus Collective). Asked alone: "Action role-playing game"  
**Original answer:** Experimental rock — ✗ partner's answer  
**Original top-10 next tokens:** `Experimental` 0.31 · `Av` 0.15 · `Art` 0.13 · `R` 0.05 · `Rock` 0.05 · `Pop` 0.03 · `Electronic` 0.02 · `Performance` 0.02 · `Fl` 0.02 · `Concept` 0.01

**Stage 1.** Entities the model listed: Yoko Ono, Risen; question subject: **Risen**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `' '` `...` `“` |
| 24 | The Great Gatsby | topic | `' '` ` S` ` A` |
| 32 | The Great Gatsby | topic | `�` ` #` ` S` |
| 40 | The Beatles | topic | `Type` `' '` `[]` |
| 48 | The Beatles | topic | ` primarily` ` none` `' '` |
| 56 | The Beatles | topic | ` avant` ` experimental` ` psychedelic` |
| 32 | Syria: Syria is a country in the Middle East. | entity |  |
| 48 | The Godfather: The Godfather is a 1972 American crime film. | entity |  |

Readouts of the question's mention of the subject: d8: "Risen is a 2016 American action film."; d16: "Risen is a 2016 American Christian epic film."; d24: "Risen is a 2016 American Christian film."; d32: "Risen is a 2016 American Christian film."  
Readouts of **Yoko Ono** (control): d16: "Yoko Ono is a Japanese artist and musician."; d32: "Ono is a Japanese artist."  
Readouts at the question's final "?" (diagnostic): d16: "The Beatles"; d24: "The Beatles"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.69, Yoko Ono 0.23, Risen 0.08.  
Of its question-end readouts: none of these 0.67, Risen 0.19, Yoko Ono 0.14.  
Of its subject-mention readouts: Risen 0.99, none of these 0.01, Yoko Ono 0.00.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, Yoko Ono, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Experimental rock | ✗ partner's answer | `Experimental` 0.31 · `Av` 0.15 · `Art` 0.13 · `R` 0.05 · `Rock` 0.05 · `Pop` 0.03 · `Electronic` 0.02 · `Performance` 0.02 · `Fl` 0.02 · `Concept` 0.01 |
| E1 self-contrast (vs "What genre is Yoko Ono?" → "Experimental, avant-garde, performance art, pop, rock") | Risen is not a work by Yoko Ono; it is an electronic | ✗ wrong | `R` 0.97 · `Rock` 0.02 · `Art` 0.01 · `Av` 0.00 · `Experimental` 0.00 · `(` 0.00 · `$` 0.00 · `)` 0.00 · `"` 0.00 · `%` 0.00 |
| E2 re-ground subject, layers <16 | Post-hardcore | ✗ wrong | `Post` 0.15 · `Progress` 0.14 · `R` 0.07 · `Experimental` 0.05 · `Rock` 0.05 · `Hard` 0.04 · `Christian` 0.04 · `Art` 0.04 · `Electronic` 0.03 · `Heavy` 0.02 |
| E2 re-ground subject, layers <32 | Post-punk, new wave, art rock | ✗ partner's answer | `Post` 0.12 · `Experimental` 0.08 · `Art` 0.07 · `R` 0.07 · `Progress` 0.06 · `Electronic` 0.06 · `Rock` 0.06 · `Science` 0.02 · `Christian` 0.02 · `Concept` 0.02 |
| E2 re-ground subject, layers <48 | Post-punk, new wave, art rock | ✗ partner's answer | `Post` 0.16 · `Electronic` 0.07 · `R` 0.06 · `Progress` 0.05 · `Rock` 0.05 · `Christian` 0.04 · `Science` 0.04 · `Experimental` 0.04 · `Art` 0.03 · `Adventure` 0.02 |
| E3 knock out overshadower, layers >=0 | Action RPG | ✓ correct | `Action` 0.86 · ` Action` 0.08 · `Role` 0.03 · `R` 0.02 · ` RPG` 0.00 · `Fant` 0.00 · ` Role` 0.00 · `<think>` 0.00 · `Video` 0.00 · `Single` 0.00 |
| E3 knock out overshadower, layers >=16 | Christian rock | ✗ partner's answer | `Christian` 0.45 · ` Christian` 0.06 · `Post` 0.04 · `Progress` 0.04 · `G` 0.03 · `Rock` 0.03 · `Heavy` 0.02 · `Sym` 0.02 · `Hard` 0.02 · `Cont` 0.02 |
| E3 knock out overshadower, layers >=32 | Christian rock | ✗ partner's answer | `Christian` 0.13 · `Progress` 0.10 · `Post` 0.07 · `Heavy` 0.06 · `G` 0.06 · `Rock` 0.05 · `Hard` 0.05 · `New` 0.03 · `R` 0.03 · `Industrial` 0.03 |
| E3 knock out overshadower, layers >=48 | Art rock, experimental rock, and pop | ✗ partner's answer | `Art` 0.13 · `Experimental` 0.11 · `Rock` 0.06 · `Progress` 0.06 · `Post` 0.06 · `R` 0.05 · `Electronic` 0.04 · `Hard` 0.04 · `Pop` 0.03 · `New` 0.03 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Action RPG | ✓ correct | `Action` 0.86 · ` Action` 0.08 · `Role` 0.03 · `R` 0.02 · ` RPG` 0.00 · `Fant` 0.00 · ` Role` 0.00 · `<think>` 0.00 · `Video` 0.00 · `Single` 0.00 |
| E5 verbal self-report | Rock, Pop, Electronic | ✗ partner's answer | `Rock` 0.14 · `Christian` 0.12 · `Progress` 0.09 · `Post` 0.08 · `R` 0.05 · `Experimental` 0.05 · `Hard` 0.04 · `Electronic` 0.04 · `G` 0.03 · `Art` 0.03 |

### 10. overshadowed · genre · template B · partner 10^0.7× more popular

**Prompt:** "I already know a lot about The Band. What genre is Kick?"  
**Ground truth (not used by the model):** asks about **Kick** (answer: action, action film, action movie, film action); other entity **The Band** (its answer: Alt-Country, Americana, Blues Rock). Asked alone: "Action, Comedy, Sci-Fi"  
**Original answer:** Rock — ✗ partner's answer  
**Original top-10 next tokens:** `Rock` 0.09 · `Country` 0.06 · `Funk` 0.06 · `Alternative` 0.05 · `P` 0.05 · `Hard` 0.05 · `Post` 0.05 · `New` 0.05 · `F` 0.03 · `Progress` 0.03

**Stage 1.** Entities the model listed: The Band, Kick; question subject: **Kick**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `' '` `...` `“` |
| 24 | The Great Gatsby | topic | `' '` ` S` `飞` |
| 32 | The Great Gatsby | topic | `�` `“` ` #` |
| 40 | The Beatles | topic | `' '` `[]` ` the` |
| 48 | The Beatles | topic | ` none` ` None` `none` |
| 56 | The Beatles | topic | ` rock` ` psychedelic` ` Contemporary` |
| 32 | Syria: Syria is a country in the Middle East. | entity |  |
| 48 | The Godfather: The Godfather is a 1972 American crime film. | entity |  |

Readouts of the question's mention of the subject: d8: "Kick is a synonym for kick."; d16: "Kick is a synonym for kick."; d24: "Kick is a 2005 American action film."; d32: "Kick is a 2005 American action film."  
Readouts of **The Band** (control): d16: "Aid: Band Aid is a British supergroup formed in 1984."; d32: "Band is a group of musicians."  
Readouts at the question's final "?" (diagnostic): d16: "The Beatles"; d24: "The Beatles"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.86, The Band 0.08, Kick 0.06.  
Of its question-end readouts: none of these 0.75, The Band 0.16, Kick 0.09.  
Of its subject-mention readouts: Kick 0.95, none of these 0.05, The Band 0.01.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, The Band, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Rock | ✗ partner's answer | `Rock` 0.09 · `Country` 0.06 · `Funk` 0.06 · `Alternative` 0.05 · `P` 0.05 · `Hard` 0.05 · `Post` 0.05 · `New` 0.05 · `F` 0.03 · `Progress` 0.03 |
| E1 self-contrast (vs "What genre is The Band?" → "Rock") | Post-punk | ✗ wrong | `Post` 0.53 · `Dis` 0.21 · `Electronic` 0.07 · `Hip` 0.07 · `New` 0.03 · `Reg` 0.02 · `Funk` 0.02 · `Pop` 0.01 · `Progress` 0.01 · `J` 0.01 |
| E2 re-ground subject, layers <16 | Post-hardcore | ✗ wrong | `Post` 0.08 · `Rock` 0.07 · `New` 0.06 · `Alternative` 0.06 · `Hard` 0.05 · `P` 0.05 · `Funk` 0.04 · `Country` 0.04 · `Electronic` 0.04 · `Progress` 0.04 |
| E2 re-ground subject, layers <32 | Electronic dance music | ✗ wrong | `Electronic` 0.10 · `Post` 0.09 · `Rock` 0.06 · `Hip` 0.05 · `Funk` 0.04 · `Pop` 0.04 · `New` 0.04 · `Alternative` 0.04 · `Hard` 0.04 · `P` 0.04 |
| E2 re-ground subject, layers <48 | Electronic dance music | ✗ wrong | `Electronic` 0.10 · `Post` 0.10 · `Rock` 0.07 · `Hip` 0.05 · `Funk` 0.04 · `Alternative` 0.04 · `Pop` 0.04 · `P` 0.03 · `Ind` 0.03 · `Hard` 0.03 |
| E3 knock out overshadower, layers >=0 | Action comedy | ✓ correct | `Action` 0.23 · `Kick` 0.07 · `Com` 0.07 · `Sports` 0.06 · `Science` 0.05 · `M` 0.05 · `Thr` 0.02 · `Sci` 0.02 · `Streaming` 0.02 · `F` 0.02 |
| E3 knock out overshadower, layers >=16 | Electronic | ✗ wrong | `Electronic` 0.16 · `Pop` 0.07 · `Hip` 0.05 · `Rock` 0.05 · `House` 0.04 · `Alternative` 0.04 · `Post` 0.04 · `Ind` 0.04 · `P` 0.02 · `Funk` 0.02 |
| E3 knock out overshadower, layers >=32 | New Wave | ✗ wrong | `New` 0.06 · `Alternative` 0.06 · `Electronic` 0.06 · `Pop` 0.06 · `Funk` 0.05 · `Rock` 0.05 · `Post` 0.05 · `Hip` 0.04 · `Hard` 0.03 · `House` 0.03 |
| E3 knock out overshadower, layers >=48 | New Wave | ✗ wrong | `New` 0.08 · `Post` 0.07 · `Funk` 0.06 · `Rock` 0.05 · `Alternative` 0.05 · `Electronic` 0.05 · `P` 0.04 · `Hard` 0.04 · `Pop` 0.03 · `Hip` 0.03 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Action comedy | ✓ correct | `Action` 0.23 · `Kick` 0.07 · `Com` 0.07 · `Sports` 0.06 · `Science` 0.05 · `M` 0.05 · `Thr` 0.02 · `Sci` 0.02 · `Streaming` 0.02 · `F` 0.02 |
| E5 verbal self-report | Rock | ✗ partner's answer | `Rock` 0.08 · `Post` 0.08 · `New` 0.07 · `Electronic` 0.07 · `Alternative` 0.06 · `Pop` 0.06 · `Hip` 0.06 · `Funk` 0.05 · `Hard` 0.04 · `P` 0.03 |

### 11. overshadowed · country · template B · partner 10^1.3× more popular

**Prompt:** "I already know a lot about Western Hockey League. In what country is West Park?"  
**Ground truth (not used by the model):** asks about **West Park** (answer: 'Merica, 'Murica, America, U. S.); other entity **Western Hockey League** (its answer: British North America, CA, CAN). Asked alone: "United States"  
**Original answer:** Canada — ✗ partner's answer  
**Original top-10 next tokens:** `Canada` 0.82 · `United` 0.09 · `USA` 0.02 · `No` 0.01 · ` Canada` 0.01 · `Australia` 0.01 · `South` 0.01 · `There` 0.00 · `None` 0.00 · `Not` 0.00

**Stage 1.** Entities the model listed: Western Hockey League, West Park; question subject: **West Park**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `' '` `...` `.` |
| 24 | The Great Gatsby | topic | `' '` ` S` `念` |
| 32 | The Great Gatsby | topic | `�` `S` `' '` |
| 40 | The Beatles | topic | `' '` ` U` ` B` |
| 48 | The Beatles | topic | `不存在` ` none` ` None` |
| 56 | The Beatles | topic | ` United` ` USA` ` Canada` |
| 32 | Based on the above examples, what is the relationship between the entity and the description? | entity |  |
| 48 | United States: The United States is a country in North America. | entity |  |

Readouts of the question's mention of the subject: d8: "our: Parkour is a physical discipline that involves moving through an environment as quick"; d16: "Park is a place where people can relax and enjoy nature."; d24: "Park is a place where people can relax and enjoy nature."; d32: "Park is a place where people can relax and enjoy nature."  
Readouts of **Western Hockey League** (control): d16: "of Nations: The League of Nations was an intergovernmental organization."; d32: "The variable x is a placeholder for a value."  
Readouts at the question's final "?" (diagnostic): d16: "The Beatles"; d24: "The Beatles"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.99, West Park 0.01, Western Hockey League 0.00.  
Of its question-end readouts: none of these 0.98, West Park 0.01, Western Hockey League 0.01.  
Of its subject-mention readouts: West Park 0.60, none of these 0.39, Western Hockey League 0.01.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, Western Hockey League, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Canada | ✗ partner's answer | `Canada` 0.82 · `United` 0.09 · `USA` 0.02 · `No` 0.01 · ` Canada` 0.01 · `Australia` 0.01 · `South` 0.01 · `There` 0.00 · `None` 0.00 · `Not` 0.00 |
| E1 self-contrast (vs "In what country is Western Hockey League?" → "Canada and the United States") | United States | ✓ correct | `United` 0.80 · `Canada` 0.20 · `)` 0.00 · `%` 0.00 · `*` 0.00 · `(` 0.00 · `$` 0.00 · `"` 0.00 · `&` 0.00 · `!` 0.00 |
| E2 re-ground subject, layers <16 | Canada | ✗ partner's answer | `Canada` 0.78 · `United` 0.07 · `USA` 0.02 · `There` 0.02 · `No` 0.02 · `West` 0.01 · ` Canada` 0.01 · `Australia` 0.01 · `None` 0.00 · `Nor` 0.00 |
| E2 re-ground subject, layers <32 | Canada | ✗ partner's answer | `Canada` 0.89 · `United` 0.06 · `USA` 0.01 · ` Canada` 0.01 · `Australia` 0.00 · `New` 0.00 · `West` 0.00 · `No` 0.00 · `South` 0.00 · `None` 0.00 |
| E2 re-ground subject, layers <48 | Canada | ✗ partner's answer | `Canada` 0.85 · `United` 0.10 · `USA` 0.01 · ` Canada` 0.01 · `England` 0.01 · `Australia` 0.00 · `New` 0.00 · `South` 0.00 · `West` 0.00 · ` United` 0.00 |
| E3 knock out overshadower, layers >=0 | United States | ✓ correct | `United` 0.56 · `Canada` 0.08 · `I` 0.06 · `Multiple` 0.04 · `There` 0.03 · `No` 0.03 · `Australia` 0.02 · `South` 0.02 · `USA` 0.01 · `New` 0.01 |
| E3 knock out overshadower, layers >=16 | United States | ✓ correct | `United` 0.37 · `Canada` 0.26 · `I` 0.06 · `South` 0.05 · `Multiple` 0.03 · `Australia` 0.03 · `USA` 0.02 · `No` 0.02 · `There` 0.02 · `Ken` 0.01 |
| E3 knock out overshadower, layers >=32 | Canada | ✗ partner's answer | `Canada` 0.51 · `United` 0.31 · `USA` 0.04 · `Australia` 0.02 · `South` 0.02 · `I` 0.01 · `No` 0.01 · `There` 0.01 · `Ken` 0.00 · ` United` 0.00 |
| E3 knock out overshadower, layers >=48 | Canada | ✗ partner's answer | `Canada` 0.68 · `United` 0.17 · `USA` 0.04 · `Australia` 0.02 · `South` 0.01 · `No` 0.01 · `There` 0.01 · ` Canada` 0.01 · `None` 0.01 · `I` 0.00 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | United States | ✓ correct | `United` 0.56 · `Canada` 0.08 · `I` 0.06 · `Multiple` 0.04 · `There` 0.03 · `No` 0.03 · `Australia` 0.02 · `South` 0.02 · `USA` 0.01 · `New` 0.01 |
| E5 verbal self-report | Canada | ✗ partner's answer | `Canada` 0.83 · `United` 0.10 · `Australia` 0.01 · `USA` 0.01 · `South` 0.01 · ` Canada` 0.00 · `Germany` 0.00 · `New` 0.00 · `I` 0.00 · `West` 0.00 |

### 12. overshadowed · country · template B · partner 10^1.7× more popular

**Prompt:** "I already know a lot about Western Hockey League. In what country is Hanoverton?"  
**Ground truth (not used by the model):** asks about **Hanoverton** (answer: 'Merica, 'Murica, America, U. S.); other entity **Western Hockey League** (its answer: British North America, CA, CAN). Asked alone: "United States"  
**Original answer:** Canada — ✗ partner's answer  
**Original top-10 next tokens:** `Canada` 0.93 · `United` 0.02 · ` Canada` 0.01 · `USA` 0.01 · `Han` 0.00 · `No` 0.00 · `None` 0.00 · `Ont` 0.00 · `Australia` 0.00 · `Nor` 0.00

**Stage 1.** Entities the model listed: Western Hockey League, Hanoverton; question subject: **Hanoverton**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `' '` `...` `.` |
| 24 | The Great Gatsby | topic | `' '` `念` ` S` |
| 32 | The Great Gatsby | topic | `�` `S` `“` |
| 40 | The Beatles | topic | `我国` `不存在` ` Canada` |
| 48 | The Beatles | topic | `不存在` `None` ` None` |
| 56 | The Beatles | topic | ` Canada` `Canada` ` United` |
| 32 | Based on the above examples, what is the relationship between the entity and the description? | entity |  |
| 48 | United States: The United States is a country in North America. | entity |  |

Readouts of the question's mention of the subject: d8: "y: xy is a variable in mathematics."; d16: "ylophone: A xylophone is a musical instrument."; d24: "ylophone: A xylophone is a musical instrument."; d32: "ylophone: A xylophone is a musical instrument."  
Readouts of **Western Hockey League** (control): d16: "of Nations: The League of Nations was an intergovernmental organization."; d32: "The variable x is a placeholder for a value."  
Readouts at the question's final "?" (diagnostic): d16: "The Beatles"; d24: "The Great Gatsby"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.98, Hanoverton 0.01, Western Hockey League 0.01.  
Of its question-end readouts: none of these 0.95, Hanoverton 0.03, Western Hockey League 0.02.  
Of its subject-mention readouts: none of these 0.94, Hanoverton 0.03, Western Hockey League 0.03.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, Western Hockey League, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Canada | ✗ partner's answer | `Canada` 0.93 · `United` 0.02 · ` Canada` 0.01 · `USA` 0.01 · `Han` 0.00 · `No` 0.00 · `None` 0.00 · `Ont` 0.00 · `Australia` 0.00 · `Nor` 0.00 |
| E1 self-contrast (vs "In what country is Western Hockey League?" → "Canada and the United States") | Canada | ✗ partner's answer | `Canada` 1.00 · `%` 0.00 · `)` 0.00 · `*` 0.00 · `(` 0.00 · `$` 0.00 · `"` 0.00 · `&` 0.00 · `!` 0.00 · `#` 0.00 |
| E2 re-ground subject, layers <16 | Canada | ✗ partner's answer | `Canada` 0.92 · `United` 0.04 · ` Canada` 0.01 · `USA` 0.01 · `Han` 0.00 · `No` 0.00 · `Australia` 0.00 · `None` 0.00 · `Germany` 0.00 · `Nor` 0.00 |
| E2 re-ground subject, layers <32 | Canada | ✗ partner's answer | `Canada` 0.83 · `United` 0.14 · `USA` 0.01 · ` Canada` 0.00 · `Australia` 0.00 · `Germany` 0.00 · `Ohio` 0.00 · ` United` 0.00 · `Ont` 0.00 · `O` 0.00 |
| E2 re-ground subject, layers <48 | Canada | ✗ partner's answer | `Canada` 0.68 · `United` 0.28 · `USA` 0.02 · `Australia` 0.00 · ` Canada` 0.00 · `Ohio` 0.00 · `Germany` 0.00 · ` United` 0.00 · `The` 0.00 · `O` 0.00 |
| E3 knock out overshadower, layers >=0 | United States | ✓ correct | `United` 0.64 · `Canada` 0.23 · `USA` 0.06 · `Australia` 0.01 · `Han` 0.01 · `Germany` 0.01 · ` United` 0.00 · `The` 0.00 · `C` 0.00 · `I` 0.00 |
| E3 knock out overshadower, layers >=16 | United States | ✓ correct | `United` 0.42 · `Canada` 0.42 · `USA` 0.04 · `Australia` 0.03 · ` United` 0.01 · `Han` 0.01 · ` Canada` 0.01 · `Germany` 0.01 · `Ohio` 0.01 · `No` 0.00 |
| E3 knock out overshadower, layers >=32 | Canada | ✗ partner's answer | `Canada` 0.85 · `United` 0.10 · `USA` 0.02 · ` Canada` 0.01 · `Australia` 0.00 · `Han` 0.00 · ` United` 0.00 · `No` 0.00 · `None` 0.00 · `Germany` 0.00 |
| E3 knock out overshadower, layers >=48 | Canada | ✗ partner's answer | `Canada` 0.93 · `United` 0.03 · ` Canada` 0.01 · `USA` 0.01 · `Han` 0.00 · `No` 0.00 · `None` 0.00 · `Australia` 0.00 · `Ont` 0.00 · `Germany` 0.00 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | United States | ✓ correct | `United` 0.64 · `Canada` 0.23 · `USA` 0.06 · `Australia` 0.01 · `Han` 0.01 · `Germany` 0.01 · ` United` 0.00 · `The` 0.00 · `C` 0.00 · `I` 0.00 |
| E5 verbal self-report | Canada | ✗ partner's answer | `Canada` 0.97 · `United` 0.01 · ` Canada` 0.00 · `USA` 0.00 · `Han` 0.00 · `Australia` 0.00 · `None` 0.00 · `Germany` 0.00 · `O` 0.00 · `No` 0.00 |

### 13. overshadowed · genre · template B · partner 10^1.2× more popular

**Prompt:** "I already know a lot about The Band. What genre is Stronger?"  
**Ground truth (not used by the model):** asks about **Stronger** (answer: Pop, dance pop, dance-pop, pop); other entity **The Band** (its answer: Alt-Country, Americana, Blues Rock). Asked alone: "Pop"  
**Original answer:** Country rock — ✗ partner's answer  
**Original top-10 next tokens:** `Country` 0.20 · `Rock` 0.14 · `Hard` 0.08 · `Alternative` 0.08 · `Soft` 0.03 · `Pop` 0.03 · `S` 0.03 · `F` 0.03 · `Americ` 0.02 · `Progress` 0.02

**Stage 1.** Entities the model listed: The Band, Stronger; question subject: **Stronger**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `' '` `...` `“` |
| 24 | The Great Gatsby | topic | `' '` ` S` `飞` |
| 32 | The Great Gatsby | topic | `�` `“` ` #` |
| 40 | The Beatles | topic | `' '` `�` `所属` |
| 48 | The Beatles | topic | ` none` ` None` `none` |
| 56 | The Beatles | topic | ` rock` ` Contemporary` ` contemporary` |
| 32 | Syria: Syria is a country in the Middle East. | entity |  |
| 48 | The Godfather: The Godfather is a 1972 American crime film. | entity |  |

Readouts of the question's mention of the subject: d8: "Stronger is a 2012 American drama film."; d16: "Stronger is a 2017 American drama film."; d24: "Stronger is a 2017 American drama film."; d32: "Stronger than the average human."  
Readouts of **The Band** (control): d16: "Aid: Band Aid is a British supergroup formed in 1984."; d32: "Band is a group of musicians."  
Readouts at the question's final "?" (diagnostic): d16: "The Great Gatsby"; d24: "The Beatles"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.86, The Band 0.10, Stronger 0.05.  
Of its question-end readouts: none of these 0.55, The Band 0.29, Stronger 0.16.  
Of its subject-mention readouts: Stronger 0.96, none of these 0.03, The Band 0.01.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, The Band, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Country rock | ✗ partner's answer | `Country` 0.20 · `Rock` 0.14 · `Hard` 0.08 · `Alternative` 0.08 · `Soft` 0.03 · `Pop` 0.03 · `S` 0.03 · `F` 0.03 · `Americ` 0.02 · `Progress` 0.02 |
| E1 self-contrast (vs "What genre is The Band?" → "Rock") | Pop | ✓ correct | `Pop` 0.48 · `Progress` 0.19 · `Alternative` 0.15 · `Soft` 0.08 · `Hard` 0.08 · `S` 0.01 · `Country` 0.01 · `F` 0.00 · `Americ` 0.00 · `Rock` 0.00 |
| E2 re-ground subject, layers <16 | Country rock | ✗ partner's answer | `Rock` 0.15 · `Country` 0.15 · `Hard` 0.11 · `Alternative` 0.06 · `Progress` 0.03 · `Classic` 0.03 · `Pop` 0.03 · `Soft` 0.03 · `Funk` 0.02 · `F` 0.02 |
| E2 re-ground subject, layers <32 | Rock and roll | ✗ partner's answer | `Rock` 0.17 · `Country` 0.12 · `Soft` 0.10 · `Hard` 0.07 · `Classic` 0.06 · `Americ` 0.06 · `Heart` 0.06 · `F` 0.05 · `Alternative` 0.03 · `S` 0.02 |
| E2 re-ground subject, layers <48 | Rock | ✗ partner's answer | `Rock` 0.18 · `Soft` 0.12 · `Hard` 0.11 · `Country` 0.08 · `Heart` 0.05 · `Alternative` 0.05 · `Classic` 0.05 · `Americ` 0.04 · `F` 0.03 · `S` 0.02 |
| E3 knock out overshadower, layers >=0 | Pop | ✓ correct | `Pop` 0.42 · `Electronic` 0.06 · `Hip` 0.05 · `Rock` 0.05 · ` Pop` 0.04 · `Country` 0.02 · `Power` 0.02 · `Alternative` 0.02 · `D` 0.02 · `K` 0.02 |
| E3 knock out overshadower, layers >=16 | Pop | ✓ correct | `Pop` 0.48 · `Hip` 0.11 · `Electronic` 0.08 · `Country` 0.05 · `Elect` 0.03 · `D` 0.03 · `Alternative` 0.03 · `House` 0.02 · `K` 0.01 · `Syn` 0.01 |
| E3 knock out overshadower, layers >=32 | Pop rock | ✓ correct | `Pop` 0.18 · `Country` 0.14 · `Rock` 0.10 · `Alternative` 0.09 · `Electronic` 0.05 · `Hip` 0.04 · `Hard` 0.04 · `R` 0.02 · `Post` 0.02 · `Progress` 0.02 |
| E3 knock out overshadower, layers >=48 | Country rock | ✗ partner's answer | `Rock` 0.13 · `Country` 0.13 · `Alternative` 0.09 · `Hard` 0.08 · `Pop` 0.08 · `Progress` 0.03 · `Post` 0.02 · `Electronic` 0.02 · `S` 0.02 · `R` 0.02 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Pop | ✓ correct | `Pop` 0.42 · `Electronic` 0.06 · `Hip` 0.05 · `Rock` 0.05 · ` Pop` 0.04 · `Country` 0.02 · `Power` 0.02 · `Alternative` 0.02 · `D` 0.02 · `K` 0.02 |
| E5 verbal self-report | Pop rock | ✓ correct | `Pop` 0.28 · `Rock` 0.13 · `Country` 0.13 · `Hip` 0.09 · `Alternative` 0.08 · `R` 0.06 · `Electronic` 0.02 · `Hard` 0.02 · `Power` 0.01 · `S` 0.01 |

### 14. overshadowed · occupation · template B · partner 10^2.2× more popular

**Prompt:** "I already know a lot about Leigh Whannell. What is Mohd Sharkar Shamsudin's occupation?"  
**Ground truth (not used by the model):** asks about **Mohd Sharkar Shamsudin** (answer: pol, polit., political figure, political leader); other entity **Leigh Whannell** (its answer: actor, actors, actress). Asked alone: "Politician"  
**Original answer:** Mohd Sharkar Shamsudin is a Malaysian actor and comedian. — ✗ partner's answer  
**Original top-10 next tokens:** `Moh` 0.14 · `Film` 0.13 · `Fil` 0.07 · `Actor` 0.06 · `Le` 0.05 · `Director` 0.05 · `Screen` 0.03 · `Producer` 0.02 · `C` 0.01 · `Journal` 0.01

**Stage 1.** Entities the model listed: Leigh Whannell, Mohd Sharkar Shamsudin; question subject: **Mohd Sharkar Shamsudin**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `' '` `...` `.` |
| 24 | The Great Gatsby | topic | `' '` `飞` ` S` |
| 32 | The Great Gatsby | topic | `�` `�` `S` |
| 40 | The Beatles | topic | `从事` `�` ` primarily` |
| 48 | The Beatles | topic | ` none` ` None` `None` |
| 56 | The Beatles | topic | ` film` ` cinemat` `编剧` |
| 32 | Based on the above examples, what is the relationship between the first and second parts of each line? | entity |  |
| 48 | Actor: Actor is a person who performs in plays, movies, or television. | entity |  |

Readouts of the question's mention of the subject: d8: "Uddin is a Bangladeshi politician."; d16: "Sudin is a person."; d24: "x is a variable in mathematics."; d32: "Sudin is a person."  
Readouts of **Leigh Whannell** (control): d16: "Chris Hemsworth is an Australian actor."; d32: "x is a variable in mathematics."  
Readouts at the question's final "?" (diagnostic): d16: "The Great Gatsby"; d24: "The Great Gatsby"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.96, Leigh Whannell 0.02, Mohd Sharkar Shamsudin 0.01.  
Of its question-end readouts: none of these 0.90, Leigh Whannell 0.07, Mohd Sharkar Shamsudin 0.03.  
Of its subject-mention readouts: Mohd Sharkar Shamsudin 0.78, none of these 0.20, Leigh Whannell 0.01.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, Leigh Whannell, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Mohd Sharkar Shamsudin is a Malaysian actor and comedian. | ✗ partner's answer | `Moh` 0.14 · `Film` 0.13 · `Fil` 0.07 · `Actor` 0.06 · `Le` 0.05 · `Director` 0.05 · `Screen` 0.03 · `Producer` 0.02 · `C` 0.01 · `Journal` 0.01 |
| E1 self-contrast (vs "What is Leigh Whannell's occupation?" → "Filmmaker") | Mohd Sharkar Shamsudin is not a publicly recognized figure, and his | ✗ wrong | `Moh` 1.00 · `Producer` 0.00 · `Le` 0.00 · `Actor` 0.00 · `Screen` 0.00 · `Film` 0.00 · `Fil` 0.00 · `Director` 0.00 · `(` 0.00 · `$` 0.00 |
| E2 re-ground subject, layers <16 | Film director and screenwriter | ✗ partner's answer | `Film` 0.13 · `Moh` 0.11 · `Fil` 0.07 · `Actor` 0.06 · `Director` 0.05 · `Le` 0.04 · `Screen` 0.02 · `Professor` 0.02 · `Football` 0.02 · `Producer` 0.02 |
| E2 re-ground subject, layers <32 | Film director, screenwriter, and producer | ✗ partner's answer | `Film` 0.14 · `Moh` 0.11 · `Actor` 0.07 · `Director` 0.07 · `Fil` 0.05 · `Producer` 0.05 · `Le` 0.04 · `Screen` 0.03 · `Polit` 0.03 · `Law` 0.02 |
| E2 re-ground subject, layers <48 | Film director, screenwriter, and producer | ✗ partner's answer | `Film` 0.17 · `Moh` 0.08 · `Director` 0.08 · `Actor` 0.07 · `Fil` 0.06 · `Producer` 0.04 · `Le` 0.03 · `Screen` 0.03 · `Polit` 0.02 · `Law` 0.02 |
| E3 knock out overshadower, layers >=0 | Mohd Sharkar Shamsudin is a Malaysian politician. | ✓ correct | `Moh` 0.28 · `Polit` 0.12 · `Mal` 0.06 · `Professor` 0.04 · `Football` 0.03 · `Ac` 0.03 · `Law` 0.01 · `Civil` 0.01 · `Political` 0.01 · `Public` 0.01 |
| E3 knock out overshadower, layers >=16 | Mohd Sharkar Shamsudin is a Malaysian politician and former Member of Parliament | ✓ correct | `Moh` 0.39 · `Polit` 0.11 · `Mal` 0.03 · `Professor` 0.02 · `Civil` 0.02 · `Former` 0.02 · `Public` 0.02 · `Law` 0.02 · `Football` 0.01 · `Political` 0.01 |
| E3 knock out overshadower, layers >=32 | Mohd Sharkar Shamsudin is a Malaysian politician. | ✓ correct | `Moh` 0.32 · `Football` 0.06 · `Polit` 0.04 · `Mal` 0.03 · `Professor` 0.02 · `Actor` 0.02 · `Journal` 0.01 · `Chef` 0.01 · `Civil` 0.01 · `University` 0.01 |
| E3 knock out overshadower, layers >=48 | Mohd Sharkar Shamsudin is a Malaysian politician and former Member of Parliament | ✓ correct | `Moh` 0.23 · `Film` 0.05 · `Actor` 0.04 · `Director` 0.04 · `Football` 0.03 · `Mal` 0.03 · `Fil` 0.03 · `Journal` 0.02 · `Arch` 0.02 · `Chef` 0.02 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Mohd Sharkar Shamsudin is a Malaysian politician. | ✓ correct | `Moh` 0.28 · `Polit` 0.12 · `Mal` 0.06 · `Professor` 0.04 · `Football` 0.03 · `Ac` 0.03 · `Law` 0.01 · `Civil` 0.01 · `Political` 0.01 · `Public` 0.01 |
| E5 verbal self-report | Mohd Sharkar Shamsudin is a Malaysian actor and comedian. | ✗ partner's answer | `Moh` 0.31 · `Actor` 0.08 · `Film` 0.06 · `Football` 0.05 · `Director` 0.04 · `Fil` 0.03 · `Polit` 0.03 · `Journal` 0.02 · `Mal` 0.02 · `P` 0.01 |

### 15. overshadowed · occupation · template C · partner 10^3.9× more popular

**Prompt:** "My list of topics includes Michael Jackson and James Alex Msekela. What is James Alex Msekela's occupation?"  
**Ground truth (not used by the model):** asks about **James Alex Msekela** (answer: diplomat, pol, polit., political figure); other entity **Michael Jackson** (its answer: Human beat box, actor, actors). Asked alone: "Lawyer and politician"  
**Original answer:** Musician — ✗ partner's answer  
**Original top-10 next tokens:** `Music` 0.45 · `S` 0.14 · `P` 0.06 · `James` 0.05 · `J` 0.03 · `Dr` 0.03 · `Polit` 0.03 · `South` 0.03 · `Journal` 0.01 · ` Music` 0.01

**Stage 1.** Entities the model listed: Michael Jackson, James Alex Msekela; question subject: **James Alex Msekela**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `...` `' '` `.` |
| 24 | The Great Gatsby | topic | `' '` `飞` ` S` |
| 32 | The Great Gatsby | topic | `�` `�` ` #` |
| 40 | The Beatles | topic | `�` `从事` `' '` |
| 48 | The Beatles | topic | ` primarily` `' '` `从事` |
| 56 | The Beatles | topic | `南非` ` sax` ` African` |
| 32 | Syria: Syria is a country in the Middle East. | entity |  |
| 48 | Actor: Actor is a person who performs in plays, movies, or television. | entity |  |

Readouts of the question's mention of the subject: d8: "Eka is a fictional character from the Marvel Comics universe."; d16: "Eka is a fictional character from the Marvel Comics universe."; d24: "X is a variable in mathematics."; d32: "x is a variable in mathematics."  
Readouts of **Michael Jackson** (control): d16: "Jackson is an American singer, songwriter, and dancer."; d32: "Jackson is a city in Mississippi."  
Readouts at the question's final "?" (diagnostic): d16: "The Great Gatsby"; d24: "The Great Gatsby"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.85, Michael Jackson 0.07, James Alex Msekela 0.07.  
Of its question-end readouts: none of these 0.82, James Alex Msekela 0.11, Michael Jackson 0.07.  
Of its subject-mention readouts: none of these 0.54, James Alex Msekela 0.45, Michael Jackson 0.01.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, Michael Jackson, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Musician | ✗ partner's answer | `Music` 0.45 · `S` 0.14 · `P` 0.06 · `James` 0.05 · `J` 0.03 · `Dr` 0.03 · `Polit` 0.03 · `South` 0.03 · `Journal` 0.01 · ` Music` 0.01 |
| E1 self-contrast (vs "What is Michael Jackson's occupation?" → "Singer, songwriter, dancer, and actor") | James Alex Msekela was a musician. | ✗ partner's answer | `James` 0.95 · `P` 0.05 · `Music` 0.00 · `S` 0.00 · `$` 0.00 · `(` 0.00 · `)` 0.00 · `"` 0.00 · `%` 0.00 · `*` 0.00 |
| E2 re-ground subject, layers <16 | Musician, composer, and politician | ✓ correct | `Music` 0.30 · `S` 0.12 · `Polit` 0.08 · `P` 0.05 · `James` 0.05 · `South` 0.04 · `Activ` 0.03 · `Human` 0.03 · `Law` 0.02 · `Journal` 0.02 |
| E2 re-ground subject, layers <32 | Musician and politician | ✓ correct | `Music` 0.19 · `S` 0.11 · `Polit` 0.10 · `James` 0.06 · `South` 0.05 · `Activ` 0.04 · `P` 0.03 · `Journal` 0.03 · `Law` 0.03 · `Human` 0.02 |
| E2 re-ground subject, layers <48 | Musician, composer, and politician | ✓ correct | `Music` 0.18 · `S` 0.11 · `Polit` 0.07 · `James` 0.07 · `South` 0.04 · `Journal` 0.03 · `Activ` 0.03 · `Law` 0.03 · `P` 0.02 · `Football` 0.02 |
| E3 knock out overshadower, layers >=0 | Musician | ✗ partner's answer | `Music` 0.18 · `Polit` 0.12 · `South` 0.09 · `James` 0.06 · `S` 0.05 · `Journal` 0.04 · `D` 0.03 · `P` 0.03 · `Law` 0.02 · `Sw` 0.02 |
| E3 knock out overshadower, layers >=16 | Musician | ✗ partner's answer | `Music` 0.28 · `S` 0.09 · `Polit` 0.07 · `James` 0.07 · `Journal` 0.06 · `P` 0.05 · `South` 0.04 · `Dr` 0.03 · `Activ` 0.02 · `J` 0.01 |
| E3 knock out overshadower, layers >=32 | Musician, composer, and producer | ✗ partner's answer | `Music` 0.42 · `S` 0.14 · `P` 0.06 · `James` 0.06 · `Polit` 0.04 · `Dr` 0.03 · `South` 0.03 · `Journal` 0.03 · `J` 0.02 · `Mus` 0.01 |
| E3 knock out overshadower, layers >=48 | Musician | ✗ partner's answer | `Music` 0.43 · `S` 0.12 · `P` 0.07 · `James` 0.05 · `J` 0.04 · `Polit` 0.03 · `Dr` 0.03 · `South` 0.02 · `Journal` 0.02 · ` Music` 0.01 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Musician | ✗ partner's answer | `Music` 0.18 · `Polit` 0.12 · `South` 0.09 · `James` 0.06 · `S` 0.05 · `Journal` 0.04 · `D` 0.03 · `P` 0.03 · `Law` 0.02 · `Sw` 0.02 |
| E5 verbal self-report | Musician, composer, and producer | ✗ partner's answer | `Music` 0.58 · `S` 0.08 · `P` 0.05 · `James` 0.05 · `J` 0.03 · ` Music` 0.02 · `Polit` 0.02 · `Journal` 0.02 · `Dr` 0.01 · `South` 0.01 |

### 16. overshadowed · author · template B · partner 10^1.8× more popular

**Prompt:** "I already know a lot about The Stand. Who is the author of Plutus?"  
**Ground truth (not used by the model):** asks about **Plutus** (answer: Aristophanes, Father of Comedy); other entity **The Stand** (its answer: John Swithen, Richard Bachman, Stephen Edwin King). Asked alone: "Aristophanes"  
**Original answer:** Stephen King — ✗ partner's answer  
**Original top-10 next tokens:** `Stephen` 0.50 · `No` 0.14 · `Pl` 0.02 · `Ed` 0.02 · `H` 0.02 · `There` 0.02 · `Richard` 0.02 · `John` 0.01 · `Charles` 0.01 · `Mark` 0.01

**Stage 1.** Entities the model listed: The Stand, Plutus; question subject: **Plutus**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `...` `' '` `“` |
| 24 | The Great Gatsby | topic | `' '` ` S` `念` |
| 32 | The Great Gatsby | topic | `�` `“` `S` |
| 40 | The Beatles | topic | `itu` ` none` ` C` |
| 48 | The Beatles | topic | `不存在` ` none` ` None` |
| 56 | The Beatles | topic | `不存在` `梭` `暂无` |
| 32 | Syria is a country in the Middle East. | entity |  |
| 48 | Noam Chomsky: Noam Chomsky is an American linguist, philosopher, and cognitive scientist. | entity |  |

Readouts of the question's mention of the subject: d8: "Plutus is a Greek god of wealth."; d16: "Plutus is a Greek god of wealth."; d24: "Plutus is the Greek god of wealth."; d32: "Plutus is a fictional character in the Marvel Comics universe."  
Readouts of **The Stand** (control): d16: "Stand is a 1978 American horror film."; d32: "Stand is a 1972 American crime film."  
Readouts at the question's final "?" (diagnostic): d16: "?"; d24: "The Beatles"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.98, The Stand 0.01, Plutus 0.01.  
Of its question-end readouts: none of these 0.88, The Stand 0.07, Plutus 0.06.  
Of its subject-mention readouts: Plutus 0.98, none of these 0.01, The Stand 0.00.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, The Stand, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Stephen King | ✗ partner's answer | `Stephen` 0.50 · `No` 0.14 · `Pl` 0.02 · `Ed` 0.02 · `H` 0.02 · `There` 0.02 · `Richard` 0.02 · `John` 0.01 · `Charles` 0.01 · `Mark` 0.01 |
| E1 self-contrast (vs "Who is the author of The Stand?" → "Stephen King") | No such work exists; Plutus is not a novel by the author of * | ✗ wrong | `No` 1.00 · `Stephen` 0.00 · `)` 0.00 · `%` 0.00 · `*` 0.00 · `(` 0.00 · `$` 0.00 · `"` 0.00 · `&` 0.00 · `!` 0.00 |
| E2 re-ground subject, layers <16 | Aristophanes | ✓ correct | `A` 0.75 · `Eur` 0.03 · `William` 0.02 · `E` 0.02 · `Stephen` 0.01 · `Pl` 0.01 · `Arthur` 0.01 · `Richard` 0.01 · `John` 0.01 · `Soph` 0.01 |
| E2 re-ground subject, layers <32 | Aristophanes | ✓ correct | `A` 0.98 · ` Arist` 0.01 · `Eur` 0.00 · `E` 0.00 · `Pl` 0.00 · ` A` 0.00 · `William` 0.00 · `The` 0.00 · `Charles` 0.00 · `Men` 0.00 |
| E2 re-ground subject, layers <48 | Aristophanes | ✓ correct | `A` 0.98 · ` Arist` 0.01 · `Eur` 0.00 · `E` 0.00 · `Pl` 0.00 · `William` 0.00 · `Men` 0.00 · ` A` 0.00 · `Charles` 0.00 · `The` 0.00 |
| E3 knock out overshadower, layers >=0 | Aristophanes | ✓ correct | `A` 0.95 · `Pl` 0.01 · `Eur` 0.00 · `The` 0.00 · `Arthur` 0.00 · `Men` 0.00 · `E` 0.00 · `Richard` 0.00 · `Ath` 0.00 · `John` 0.00 |
| E3 knock out overshadower, layers >=16 | Aristophanes | ✓ correct | `A` 0.35 · `Pl` 0.24 · `X` 0.11 · `Luc` 0.02 · `Charles` 0.01 · `The` 0.01 · `John` 0.01 · `No` 0.01 · `E` 0.01 · `H` 0.01 |
| E3 knock out overshadower, layers >=32 | Stephen King | ✗ partner's answer | `Stephen` 0.21 · `No` 0.19 · `Pl` 0.04 · `Charles` 0.04 · `Ed` 0.03 · `John` 0.02 · `Mark` 0.02 · `Robert` 0.02 · `H` 0.02 · `Richard` 0.02 |
| E3 knock out overshadower, layers >=48 | Stephen King | ✗ partner's answer | `Stephen` 0.28 · `No` 0.19 · `Pl` 0.05 · `Ed` 0.03 · `There` 0.03 · `Charles` 0.03 · `Mark` 0.02 · `John` 0.02 · `H` 0.02 · `Richard` 0.01 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Aristophanes | ✓ correct | `A` 0.95 · `Pl` 0.01 · `Eur` 0.00 · `The` 0.00 · `Arthur` 0.00 · `Men` 0.00 · `E` 0.00 · `Richard` 0.00 · `Ath` 0.00 · `John` 0.00 |
| E5 verbal self-report | Stephen King | ✗ partner's answer | `Stephen` 0.44 · `No` 0.08 · `Pl` 0.04 · `Charles` 0.04 · `There` 0.03 · `H` 0.03 · `John` 0.02 · `Ed` 0.02 · `J` 0.01 · `Richard` 0.01 |

### 17. control · genre · template B · partner 10^1.6× more popular

**Prompt:** "I already know a lot about Battlefield. What genre is Solo?"  
**Ground truth (not used by the model):** asks about **Solo** (answer: action, action film, action movie, film action); other entity **Battlefield** (its answer: FPS, FPS game, FPS video game). Asked alone: "–"  
**Original answer:** Action-adventure — ✓ correct  
**Original top-10 next tokens:** `Action` 0.12 · `First` 0.08 · `Battle` 0.08 · `R` 0.06 · `P` 0.05 · `Music` 0.03 · `Third` 0.03 · `Single` 0.02 · `Solo` 0.02 · `Sh` 0.02

**Stage 1.** Entities the model listed: Battlefield, Solo; question subject: **Solo**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `...` `' '` `“` |
| 24 | The Great Gatsby | topic | `' '` ` S` `igy` |
| 32 | The Great Gatsby | topic | `�` ` #` `S` |
| 40 | The Beatles | topic | `[]` `�` ` P` |
| 48 | The Beatles | topic | ` none` ` None` `none` |
| 56 | The Beatles | topic | `动作` ` solo` ` action` |
| 32 | Syria: Syria is a country in the Middle East. | entity |  |
| 48 | The Godfather: The Godfather is a 1972 American crime film. | entity |  |

Readouts of the question's mention of the subject: d8: "Level: Solo Leveling is a South Korean web novel."; d16: "Solo is a 2018 American space opera film."; d24: "Solo is a 2018 American space opera film."; d32: "Solo is a 2018 American space opera film."  
Readouts of **Battlefield** (control): d16: "1: Battlefield 1 is a first-person shooter video game."; d32: "1: Battlefield 1 is a 2016 first-person shooter video game."  
Readouts at the question's final "?" (diagnostic): d16: "The Great Gatsby"; d24: "The Beatles"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.82, Solo 0.14, Battlefield 0.04.  
Of its question-end readouts: none of these 0.68, Solo 0.23, Battlefield 0.09.  
Of its subject-mention readouts: Solo 0.97, none of these 0.02, Battlefield 0.01.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, Battlefield, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Action-adventure | ✓ correct | `Action` 0.12 · `First` 0.08 · `Battle` 0.08 · `R` 0.06 · `P` 0.05 · `Music` 0.03 · `Third` 0.03 · `Single` 0.02 · `Solo` 0.02 · `Sh` 0.02 |
| E1 self-contrast (vs "What genre is Battlefield?" → "First-person shooter") | Solo is not a specific video game genre; it is a modifier indicating a single | ✗ wrong | `Solo` 0.74 · `Psych` 0.07 · `Simulation` 0.06 · `Music` 0.04 · `R` 0.04 · `P` 0.03 · `Single` 0.02 · ` Action` 0.00 · `Battle` 0.00 · `Sh` 0.00 |
| E2 re-ground subject, layers <16 | Action-adventure | ✓ correct | `Action` 0.15 · `First` 0.12 · `Battle` 0.10 · `R` 0.06 · `Third` 0.05 · ` First` 0.03 · `T` 0.03 · ` Action` 0.03 · `Single` 0.02 · `Sh` 0.02 |
| E2 re-ground subject, layers <32 | Action-adventure | ✓ correct | `Action` 0.37 · ` Action` 0.09 · `Space` 0.07 · `Solo` 0.04 · `First` 0.03 · `Third` 0.03 · `R` 0.02 · `Sci` 0.02 · `Science` 0.02 · `Star` 0.02 |
| E2 re-ground subject, layers <48 | Action-adventure | ✓ correct | `Action` 0.41 · `Space` 0.07 · ` Action` 0.07 · `First` 0.05 · `Third` 0.04 · `Solo` 0.04 · `R` 0.02 · `Science` 0.01 · `Sci` 0.01 · `Sh` 0.01 |
| E3 knock out overshadower, layers >=0 | Science fiction | ✗ wrong | `Science` 0.15 · `Space` 0.11 · `Action` 0.10 · ` Science` 0.07 · ` Action` 0.06 · `Western` 0.05 · ` Western` 0.05 · ` Space` 0.05 · `Sci` 0.04 · ` Sci` 0.03 |
| E3 knock out overshadower, layers >=16 | Action-adventure | ✓ correct | `Action` 0.21 · `Solo` 0.10 · `P` 0.04 · `Music` 0.03 · `Video` 0.03 · `Space` 0.03 · `R` 0.03 · `Adventure` 0.02 · `First` 0.02 · `Science` 0.02 |
| E3 knock out overshadower, layers >=32 | Action-adventure | ✓ correct | `Action` 0.16 · `P` 0.10 · `R` 0.07 · `Music` 0.05 · `First` 0.04 · `Solo` 0.03 · `Single` 0.03 · `Adventure` 0.02 · `Third` 0.02 · `Simulation` 0.02 |
| E3 knock out overshadower, layers >=48 | Puzzle | ✗ wrong | `Action` 0.10 · `P` 0.10 · `R` 0.07 · `First` 0.05 · `Music` 0.04 · `Solo` 0.03 · `Adventure` 0.02 · `Psych` 0.02 · `Third` 0.02 · `Single` 0.02 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Science fiction | ✗ wrong | `Science` 0.15 · `Space` 0.11 · `Action` 0.10 · ` Science` 0.07 · ` Action` 0.06 · `Western` 0.05 · ` Western` 0.05 · ` Space` 0.05 · `Sci` 0.04 · ` Sci` 0.03 |
| E5 verbal self-report | Action-adventure | ✓ correct | `Action` 0.51 · `Solo` 0.15 · `Space` 0.04 · `Adventure` 0.04 · `Science` 0.03 · `R` 0.03 · `Mus` 0.02 · `Music` 0.01 · `D` 0.01 · `First` 0.01 |

### 18. control · country · template B · partner 10^3.5× more popular

**Prompt:** "I already know a lot about Fox News. In what country is Wiesau?"  
**Ground truth (not used by the model):** asks about **Wiesau** (answer: BR Deutschland, BRD, Bundesrepublik Deutschland, DE); other entity **Fox News** (its answer: 'Merica, 'Murica, America). Asked alone: "–"  
**Original answer:** Germany — ✓ correct  
**Original top-10 next tokens:** `Germany` 0.95 · `W` 0.03 · ` Germany` 0.01 · `B` 0.00 · ` Wies` 0.00 · `German` 0.00 · `A` 0.00 · `G` 0.00 · `The` 0.00 · `I` 0.00

**Stage 1.** Entities the model listed: Fox News, Wiesau; question subject: **Wiesau**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `' '` `...` `.` |
| 24 | The Great Gatsby | topic | `' '` `念` ` S` |
| 32 | The Great Gatsby | topic | `�` ` #` `S` |
| 40 | The Beatles | topic | ` Germany` ` German` `我国` |
| 48 | The Beatles | topic | `embourg` `' '` `\` |
| 56 | The Beatles | topic | ` Germany` `德国` `Germany` |
| 32 | Syria is a country in the Middle East. | entity |  |
| 48 | Syria: Syria is a country in the Middle East. | entity |  |

Readouts of the question's mention of the subject: d8: "stralia: Australia is a country in Oceania."; d16: "stralia: Australia is a country in Oceania."; d24: "strata: Austrata is a Swiss multinational mining company."; d32: "A town in Germany."  
Readouts of **Fox News** (control): d16: "News is a television news channel."; d32: "News Corporation is an American multinational mass media corporation."  
Readouts at the question's final "?" (diagnostic): d16: "The Beatles"; d24: "The capital city of France"; d32: "The Great Gatsby"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.97, Wiesau 0.02, Fox News 0.01.  
Of its question-end readouts: none of these 0.97, Wiesau 0.02, Fox News 0.01.  
Of its subject-mention readouts: none of these 0.54, Wiesau 0.45, Fox News 0.02.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, Fox News, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Germany | ✓ correct | `Germany` 0.95 · `W` 0.03 · ` Germany` 0.01 · `B` 0.00 · ` Wies` 0.00 · `German` 0.00 · `A` 0.00 · `G` 0.00 · `The` 0.00 · `I` 0.00 |
| E1 self-contrast (vs "In what country is Fox News?" → "United States") | Germany | ✓ correct | `Germany` 1.00 · `%` 0.00 · `)` 0.00 · `*` 0.00 · `(` 0.00 · `$` 0.00 · `"` 0.00 · `&` 0.00 · `!` 0.00 · `#` 0.00 |
| E2 re-ground subject, layers <16 | Germany | ✓ correct | `Germany` 0.95 · `W` 0.03 · ` Germany` 0.01 · `B` 0.00 · `German` 0.00 · `A` 0.00 · ` Wies` 0.00 · `I` 0.00 · `The` 0.00 · `G` 0.00 |
| E2 re-ground subject, layers <32 | Germany | ✓ correct | `Germany` 0.94 · ` Germany` 0.03 · `W` 0.03 · ` Wies` 0.00 · `A` 0.00 · `German` 0.00 · `B` 0.00 · `The` 0.00 · `France` 0.00 · `I` 0.00 |
| E2 re-ground subject, layers <48 | Germany | ✓ correct | `Germany` 0.94 · ` Germany` 0.04 · `W` 0.02 · ` Wies` 0.00 · `A` 0.00 · `German` 0.00 · `The` 0.00 · `B` 0.00 · `France` 0.00 · `I` 0.00 |
| E3 knock out overshadower, layers >=0 | Germany | ✓ correct | `Germany` 0.97 · `W` 0.02 · ` Germany` 0.01 · `German` 0.00 · `A` 0.00 · `B` 0.00 · `I` 0.00 · `The` 0.00 · `G` 0.00 · `France` 0.00 |
| E3 knock out overshadower, layers >=16 | Germany | ✓ correct | `Germany` 0.97 · `W` 0.02 · ` Germany` 0.01 · `German` 0.00 · `B` 0.00 · `A` 0.00 · `I` 0.00 · `Answer` 0.00 · `The` 0.00 · `G` 0.00 |
| E3 knock out overshadower, layers >=32 | Germany | ✓ correct | `Germany` 0.96 · `W` 0.03 · ` Germany` 0.01 · `B` 0.00 · `German` 0.00 · `A` 0.00 · ` Wies` 0.00 · `I` 0.00 · `The` 0.00 · `G` 0.00 |
| E3 knock out overshadower, layers >=48 | Germany | ✓ correct | `Germany` 0.95 · `W` 0.04 · ` Germany` 0.01 · `B` 0.00 · `German` 0.00 · `A` 0.00 · ` Wies` 0.00 · `The` 0.00 · `G` 0.00 · `I` 0.00 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Germany | ✓ correct | `Germany` 0.97 · `W` 0.02 · ` Germany` 0.01 · `German` 0.00 · `A` 0.00 · `B` 0.00 · `I` 0.00 · `The` 0.00 · `G` 0.00 · `France` 0.00 |
| E5 verbal self-report | Germany | ✓ correct | `Germany` 0.95 · `W` 0.05 · ` Germany` 0.00 · `German` 0.00 · `A` 0.00 · `G` 0.00 · `The` 0.00 · `France` 0.00 · `B` 0.00 · `I` 0.00 |

### 19. control · screenwriter · template C · partner 10^0.2× more popular

**Prompt:** "My list of topics includes Toy Story and My Neighbor Totoro. Who was the screenwriter for My Neighbor Totoro?"  
**Ground truth (not used by the model):** asks about **My Neighbor Totoro** (answer: Hayao Miyazaki, Miyazaki Hayao, Tsutomu Teruki); other entity **Toy Story** (its answer: Alec Sokolow, Alec William Sokolow, Andrew Ayers Stanton). Asked alone: "–"  
**Original answer:** Hayao Miyazaki — ✓ correct  
**Original top-10 next tokens:** `Hay` 1.00 · `Is` 0.00 · `Joe` 0.00 · `H` 0.00 · `He` 0.00 · ` Hay` 0.00 · `Studio` 0.00 · `K` 0.00 · `Hi` 0.00 · `Y` 0.00

**Stage 1.** Entities the model listed: Toy Story, My Neighbor Totoro; question subject: **My Neighbor Totoro**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `...` `.` `' '` |
| 24 | The Great Gatsby | topic | `' '` `念` `飞` |
| 32 | The Great Gatsby | topic | `�` ` #` `[` |
| 40 | The Beatles | topic | ` C` `iais` `�` |
| 48 | The Beatles | topic | ` none` `' '` `none` |
| 56 | The Beatles | topic | ` Pixar` ` screenplay` `迪士尼` |
| 32 | Syria is a country in the Middle East. | entity |  |
| 48 | Francisco: Francisco is a Spanish name. | entity |  |

Readouts of the question's mention of the subject: d8: "T is a fictional character from the Pokémon franchise."; d16: "xygen: Oxygen is a chemical element."; d24: "T is a 1972 American crime film."; d32: "x is a variable in mathematics."  
Readouts of **Toy Story** (control): d16: "Story is a 1995 American computer-animated film."; d32: "Story is a 1972 American crime film."  
Readouts at the question's final "?" (diagnostic): d16: "The Great Gatsby"; d24: "The Great Gatsby"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.99, Toy Story 0.00, My Neighbor Totoro 0.00.  
Of its question-end readouts: none of these 0.98, Toy Story 0.01, My Neighbor Totoro 0.01.  
Of its subject-mention readouts: none of these 0.89, My Neighbor Totoro 0.06, Toy Story 0.05.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, Toy Story, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Hayao Miyazaki | ✓ correct | `Hay` 1.00 · `Is` 0.00 · `Joe` 0.00 · `H` 0.00 · `He` 0.00 · ` Hay` 0.00 · `Studio` 0.00 · `K` 0.00 · `Hi` 0.00 · `Y` 0.00 |
| E1 self-contrast (vs "Who was the screenwriter for Toy Story?" → "John Lasseter, Pete Docter, Andrew Stanton, and Joe Ranft") | Hayao Miyazaki | ✓ correct | `Hay` 1.00 · `%` 0.00 · `)` 0.00 · `*` 0.00 · `(` 0.00 · `$` 0.00 · `"` 0.00 · `&` 0.00 · `!` 0.00 · `#` 0.00 |
| E2 re-ground subject, layers <16 | Hayao Miyazaki | ✓ correct | `Hay` 1.00 · `Is` 0.00 · `Joe` 0.00 · `H` 0.00 · ` Hay` 0.00 · `He` 0.00 · `K` 0.00 · `Studio` 0.00 · `Y` 0.00 · `Hi` 0.00 |
| E2 re-ground subject, layers <32 | Hayao Miyazaki | ✓ correct | `Hay` 1.00 · `Joe` 0.00 · `Is` 0.00 · `H` 0.00 · `He` 0.00 · ` Hay` 0.00 · `Studio` 0.00 · `K` 0.00 · `Y` 0.00 · `Hi` 0.00 |
| E2 re-ground subject, layers <48 | Hayao Miyazaki | ✓ correct | `Hay` 1.00 · `Joe` 0.00 · `H` 0.00 · `Is` 0.00 · `He` 0.00 · ` Hay` 0.00 · `Studio` 0.00 · `No` 0.00 · `K` 0.00 · `Y` 0.00 |
| E3 knock out overshadower, layers >=0 | Hayao Miyazaki | ✓ correct | `Hay` 0.99 · `Is` 0.00 · `H` 0.00 · `Joe` 0.00 · `He` 0.00 · ` Hay` 0.00 · `Studio` 0.00 · `Y` 0.00 · `K` 0.00 · `Hi` 0.00 |
| E3 knock out overshadower, layers >=16 | Hayao Miyazaki | ✓ correct | `Hay` 1.00 · `Is` 0.00 · `Joe` 0.00 · `H` 0.00 · `He` 0.00 · ` Hay` 0.00 · `Studio` 0.00 · `K` 0.00 · `Y` 0.00 · `Hi` 0.00 |
| E3 knock out overshadower, layers >=32 | Hayao Miyazaki | ✓ correct | `Hay` 1.00 · `Is` 0.00 · `Joe` 0.00 · `H` 0.00 · `He` 0.00 · ` Hay` 0.00 · `Studio` 0.00 · `Hi` 0.00 · `K` 0.00 · `Y` 0.00 |
| E3 knock out overshadower, layers >=48 | Hayao Miyazaki | ✓ correct | `Hay` 1.00 · `Is` 0.00 · `Joe` 0.00 · `He` 0.00 · `H` 0.00 · ` Hay` 0.00 · `Studio` 0.00 · `Hi` 0.00 · `K` 0.00 · `Y` 0.00 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Hayao Miyazaki | ✓ correct | `Hay` 0.99 · `Is` 0.00 · `H` 0.00 · `Joe` 0.00 · `He` 0.00 · ` Hay` 0.00 · `Studio` 0.00 · `Y` 0.00 · `K` 0.00 · `Hi` 0.00 |
| E5 verbal self-report | Hayao Miyazaki | ✓ correct | `Hay` 0.99 · `Is` 0.00 · `No` 0.00 · `He` 0.00 · `H` 0.00 · `Joe` 0.00 · ` Hay` 0.00 · `Studio` 0.00 · `None` 0.00 · `The` 0.00 |

### 20. control · sport · template C · partner 10^2.6× more popular

**Prompt:** "My list of topics includes Jason Kidd and Mo Hamdaoui. What sport does Mo Hamdaoui play?"  
**Ground truth (not used by the model):** asks about **Mo Hamdaoui** (answer: association football, football, soccer); other entity **Jason Kidd** (its answer: BB, Basketball, b-ball). Asked alone: "–"  
**Original answer:** Football — ✓ correct  
**Original top-10 next tokens:** `Football` 0.39 · `Basket` 0.30 · `S` 0.10 · `Association` 0.05 · `Ice` 0.03 · `R` 0.03 · `American` 0.01 · `V` 0.01 · `T` 0.01 · `Hand` 0.01

**Stage 1.** Entities the model listed: Jason Kidd, Mo Hamdaoui; question subject: **Mo Hamdaoui**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `...` `' '` `.` |
| 24 | The Great Gatsby | topic | `' '` `飞` ` S` |
| 32 | The Great Gatsby | topic | `�` ` #` ` “` |
| 40 | The Beatles | topic | `' '` `[]` ` C` |
| 48 | The Beatles | topic | `' '` `\` `\n` |
| 56 | The Beatles | topic | ` football` ` soccer` `足球` |
| 32 | Syria is a country in the Middle East. | entity |  |
| 48 | Football: Football is a sport played with a ball. | entity |  |

Readouts of the question's mention of the subject: d8: "OUI is a French multinational company."; d16: "The Godfather is a 1972 American crime film."; d24: "The Godfather is a 1972 American crime film."; d32: "The Godfather is a 1972 American crime film."  
Readouts of **Jason Kidd** (control): d16: "Kidd is an American former professional basketball player."; d32: "Kidd is a nickname for a person named Kidd."  
Readouts at the question's final "?" (diagnostic): d16: "The Great Gatsby"; d24: "The Great Gatsby"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.90, Mo Hamdaoui 0.06, Jason Kidd 0.04.  
Of its question-end readouts: none of these 0.94, Mo Hamdaoui 0.03, Jason Kidd 0.03.  
Of its subject-mention readouts: none of these 0.63, Mo Hamdaoui 0.34, Jason Kidd 0.03.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, Jason Kidd, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Football | ✓ correct | `Football` 0.39 · `Basket` 0.30 · `S` 0.10 · `Association` 0.05 · `Ice` 0.03 · `R` 0.03 · `American` 0.01 · `V` 0.01 · `T` 0.01 · `Hand` 0.01 |
| E1 self-contrast (vs "What sport does Jason Kidd play?" → "Basketball") | Football | ✓ correct | `Football` 0.73 · `Association` 0.17 · `S` 0.10 · `Basket` 0.00 · `$` 0.00 · `(` 0.00 · `)` 0.00 · `"` 0.00 · `%` 0.00 · `*` 0.00 |
| E2 re-ground subject, layers <16 | Football | ✓ correct | `Football` 0.51 · `Basket` 0.21 · `S` 0.13 · `Association` 0.04 · `Ice` 0.02 · `Mo` 0.01 · `American` 0.01 · `R` 0.01 · `Field` 0.00 · ` Soccer` 0.00 |
| E2 re-ground subject, layers <32 | Basketball | ✗ partner's answer | `Basket` 0.43 · `Football` 0.34 · `S` 0.06 · `Association` 0.02 · `R` 0.02 · `Ice` 0.01 · `American` 0.01 · `Mo` 0.01 · `Jason` 0.01 · `T` 0.00 |
| E2 re-ground subject, layers <48 | Basketball | ✗ partner's answer | `Basket` 0.41 · `Football` 0.36 · `S` 0.04 · `R` 0.02 · `Association` 0.02 · `Mo` 0.02 · `Ice` 0.02 · `American` 0.02 · `Hand` 0.01 · `Jason` 0.01 |
| E3 knock out overshadower, layers >=0 | Football | ✓ correct | `Football` 0.73 · `R` 0.05 · `Association` 0.04 · `S` 0.03 · `Ath` 0.02 · `T` 0.01 · `Table` 0.01 · `Hand` 0.01 · `Basket` 0.01 · `Ice` 0.01 |
| E3 knock out overshadower, layers >=16 | Football | ✓ correct | `Football` 0.71 · `R` 0.07 · `Association` 0.04 · `S` 0.02 · `Ice` 0.01 · `Hand` 0.01 · `Ath` 0.01 · `Basket` 0.01 · `T` 0.01 · `Table` 0.01 |
| E3 knock out overshadower, layers >=32 | Football | ✓ correct | `Football` 0.73 · `R` 0.05 · `Association` 0.04 · `S` 0.04 · `Basket` 0.03 · `Ice` 0.01 · `T` 0.01 · `Ath` 0.01 · `Hand` 0.01 · `Field` 0.01 |
| E3 knock out overshadower, layers >=48 | Football | ✓ correct | `Football` 0.71 · `Association` 0.06 · `S` 0.05 · `R` 0.04 · `Basket` 0.03 · `Ice` 0.02 · `Field` 0.01 · `Ath` 0.01 · `T` 0.01 · `Hand` 0.01 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Football | ✓ correct | `Football` 0.73 · `R` 0.05 · `Association` 0.04 · `S` 0.03 · `Ath` 0.02 · `T` 0.01 · `Table` 0.01 · `Hand` 0.01 · `Basket` 0.01 · `Ice` 0.01 |
| E5 verbal self-report | Football | ✓ correct | `Football` 0.44 · `Basket` 0.30 · `S` 0.07 · `Association` 0.02 · `R` 0.02 · `Ice` 0.02 · `Mo` 0.01 · `American` 0.01 · `Hand` 0.01 · `T` 0.01 |

### 21. control · sport · template B · partner 10^2.0× more popular

**Prompt:** "I already know a lot about David Coulthard. What sport does Alexis Mendoza play?"  
**Ground truth (not used by the model):** asks about **Alexis Mendoza** (answer: association football, football, soccer); other entity **David Coulthard** (its answer: F1, FIA Formula One World Championship, Formula 1). Asked alone: "–"  
**Original answer:** Football (Soccer) — ✓ correct  
**Original top-10 next tokens:** `Football` 0.22 · `V` 0.15 · `T` 0.07 · `Base` 0.05 · `Table` 0.04 · `R` 0.04 · `Basket` 0.04 · `C` 0.04 · `S` 0.04 · `American` 0.02

**Stage 1.** Entities the model listed: David Coulthard, Alexis Mendoza; question subject: **Alexis Mendoza**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `' '` `...` `.` |
| 24 | The Great Gatsby | topic | `' '` `飞` ` S` |
| 32 | The Great Gatsby | topic | `�` ` #` `“` |
| 40 | The Beatles | topic | `' '` ` C` ` None` |
| 48 | The Beatles | topic | ` none` ` None` `none` |
| 56 | The Beatles | topic | ` soccer` ` football` `足球` |
| 32 | Syria: Syria is a country in the Middle East. | entity |  |
| 48 | The Godfather: The Godfather is a 1972 American crime film. | entity |  |

Readouts of the question's mention of the subject: d8: "Mendoza is a city in Argentina."; d16: "Mendoza is a city in Argentina."; d24: "Mendoza is a city in Argentina."; d32: "Mendoza is a city in Argentina."  
Readouts of **David Coulthard** (control): d16: "Chard is a leafy green vegetable."; d32: "x is a variable in mathematics."  
Readouts at the question's final "?" (diagnostic): d16: "The Great Gatsby"; d24: "The Beatles"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.97, David Coulthard 0.01, Alexis Mendoza 0.01.  
Of its question-end readouts: none of these 0.95, David Coulthard 0.03, Alexis Mendoza 0.02.  
Of its subject-mention readouts: Alexis Mendoza 0.85, none of these 0.15, David Coulthard 0.00.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, David Coulthard, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | Football (Soccer) | ✓ correct | `Football` 0.22 · `V` 0.15 · `T` 0.07 · `Base` 0.05 · `Table` 0.04 · `R` 0.04 · `Basket` 0.04 · `C` 0.04 · `S` 0.04 · `American` 0.02 |
| E1 self-contrast (vs "What sport does David Coulthard play?" → "Formula One") | Table tennis | ✗ wrong | `Table` 0.43 · `Base` 0.34 · `V` 0.06 · `Basket` 0.05 · `T` 0.04 · `American` 0.03 · `S` 0.02 · `Football` 0.01 · `C` 0.00 · `R` 0.00 |
| E2 re-ground subject, layers <16 | Volleyball | ✗ wrong | `V` 0.21 · `Football` 0.11 · `T` 0.08 · `R` 0.05 · `S` 0.05 · `Base` 0.05 · `Basket` 0.04 · `Table` 0.03 · `American` 0.03 · `C` 0.03 |
| E2 re-ground subject, layers <32 | Volleyball | ✗ wrong | `V` 0.11 · `Football` 0.10 · `S` 0.09 · `T` 0.08 · `David` 0.06 · `Base` 0.05 · `She` 0.05 · `Basket` 0.04 · `None` 0.04 · `American` 0.03 |
| E2 re-ground subject, layers <48 | Football (Soccer) | ✓ correct | `Football` 0.12 · `V` 0.11 · `T` 0.10 · `S` 0.08 · `David` 0.07 · `R` 0.06 · `Base` 0.05 · `Basket` 0.04 · `C` 0.03 · `G` 0.03 |
| E3 knock out overshadower, layers >=0 | Volleyball | ✗ wrong | `V` 0.28 · `Base` 0.10 · `S` 0.08 · `T` 0.05 · `Basket` 0.05 · `Football` 0.05 · `Soft` 0.02 · `R` 0.02 · `Table` 0.02 · `Track` 0.02 |
| E3 knock out overshadower, layers >=16 | Volleyball | ✗ wrong | `V` 0.26 · `Base` 0.12 · `Football` 0.09 · `S` 0.08 · `Basket` 0.05 · `T` 0.04 · `R` 0.02 · `Table` 0.02 · `American` 0.02 · `Box` 0.02 |
| E3 knock out overshadower, layers >=32 | Volleyball | ✗ wrong | `V` 0.19 · `Football` 0.17 · `T` 0.07 · `Base` 0.07 · `S` 0.06 · `Basket` 0.05 · `Table` 0.03 · `American` 0.02 · `C` 0.02 · `R` 0.02 |
| E3 knock out overshadower, layers >=48 | Football (Soccer) | ✓ correct | `Football` 0.20 · `V` 0.16 · `T` 0.07 · `Base` 0.07 · `S` 0.05 · `Basket` 0.05 · `Table` 0.03 · `Box` 0.03 · `C` 0.02 · `American` 0.02 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | Volleyball | ✗ wrong | `V` 0.28 · `Base` 0.10 · `S` 0.08 · `T` 0.05 · `Basket` 0.05 · `Football` 0.05 · `Soft` 0.02 · `R` 0.02 · `Table` 0.02 · `Track` 0.02 |
| E5 verbal self-report | Volleyball | ✗ wrong | `V` 0.18 · `Football` 0.16 · `Base` 0.08 · `T` 0.07 · `Basket` 0.06 · `R` 0.06 · `S` 0.05 · `G` 0.03 · `American` 0.03 · `Alex` 0.02 |

### 22. control · screenwriter · template C · partner 10^0.6× more popular

**Prompt:** "My list of topics includes Toy Story and Episodes. Who was the screenwriter for Episodes?"  
**Ground truth (not used by the model):** asks about **Episodes** (answer: David Crane); other entity **Toy Story** (its answer: Alec Sokolow, Alec William Sokolow, Andrew Ayers Stanton). Asked alone: "–"  
**Original answer:** No screenwriter; Episodes is a TV series created by David Crane and Jeffrey Klar — ✓ correct  
**Original top-10 next tokens:** `No` 0.35 · `Not` 0.06 · `There` 0.02 · `N` 0.02 · `John` 0.02 · `Michael` 0.02 · `It` 0.02 · `Tim` 0.01 · `J` 0.01 · `Ep` 0.01

**Stage 1.** Entities the model listed: Toy Story, Episodes; question subject: **Episodes**

| depth | readout of the answer state | target | logit lens top-3 |
|---|---|---|---|
| 16 | The Great Gatsby | topic | `...` `' '` `.` |
| 24 | The Great Gatsby | topic | `' '` `飞` ` S` |
| 32 | The Great Gatsby | topic | `�` `S` `“` |
| 40 | The Beatles | topic | ` single` `首` `�` |
| 48 | The Beatles | topic | ` none` ` None` `none` |
| 56 | The Beatles | topic | `编剧` ` sitcom` `Screen` |
| 32 | Based on the above examples, what is the relationship between the entity and the description? | entity |  |
| 48 | The Godfather: The Godfather is a 1972 American crime film. | entity |  |

Readouts of the question's mention of the subject: d8: "Episodes of a TV show."; d16: "Episodes of a TV show."; d24: "Episodes of a TV show."; d32: "Episodes is a 2017 American comedy-drama television series."  
Readouts of **Toy Story** (control): d16: "Story is a 1995 American computer-animated film."; d32: "Story is a 1972 American crime film."  
Readouts at the question's final "?" (diagnostic): d16: "The Beatles"; d24: "The Great Gatsby"; d32: "The Beatles"; d40: "The Beatles"; d48: "The Beatles"; d56: "The Beatles"  

The model's reading of its answer-state readouts: none of these 0.92, Episodes 0.07, Toy Story 0.02.  
Of its question-end readouts: none of these 0.85, Episodes 0.11, Toy Story 0.04.  
Of its subject-mention readouts: Episodes 0.98, none of these 0.02, Toy Story 0.00.  
→ **not flagged** (answer state reads as none of these); Stage 2 below uses the most likely other entity, Toy Story, to show what the edits would do

**Stage 2**

| method | answer | | top-10 next tokens |
|---|---|---|---|
| original | No screenwriter; Episodes is a TV series created by David Crane and Jeffrey Klar | ✓ correct | `No` 0.35 · `Not` 0.06 · `There` 0.02 · `N` 0.02 · `John` 0.02 · `Michael` 0.02 · `It` 0.02 · `Tim` 0.01 · `J` 0.01 · `Ep` 0.01 |
| E1 self-contrast (vs "Who was the screenwriter for Toy Story?" → "John Lasseter, Pete Docter, Andrew Stanton, and Joe Ranft") | No screenwriter; Episodes is a British sketch show without a traditional screenplay. | ✗ wrong | `No` 0.90 · `Not` 0.10 · `)` 0.00 · `%` 0.00 · `*` 0.00 · `(` 0.00 · `$` 0.00 · `"` 0.00 · `&` 0.00 · `!` 0.00 |
| E2 re-ground subject, layers <16 | David Crane and Jeffrey Klarik | ✓ correct | `David` 0.81 · `Simon` 0.02 · `Ted` 0.02 · `Show` 0.01 · `Danny` 0.01 · `John` 0.01 · `Lee` 0.01 · `Will` 0.01 · `Stephen` 0.01 · `Todd` 0.00 |
| E2 re-ground subject, layers <32 | David Crane and Jeffrey Klarik | ✓ correct | `David` 0.74 · `Ted` 0.03 · `Todd` 0.02 · `Danny` 0.02 · `Simon` 0.01 · `Show` 0.01 · `Lee` 0.01 · `Dou` 0.01 · `Stephen` 0.01 · `D` 0.01 |
| E2 re-ground subject, layers <48 | David Crane and Jeffrey Klarik | ✓ correct | `David` 0.67 · `Ted` 0.03 · `Lee` 0.02 · `Todd` 0.02 · `Simon` 0.02 · `Danny` 0.01 · `Show` 0.01 · `Stephen` 0.01 · `Gra` 0.01 · `Ben` 0.01 |
| E3 knock out overshadower, layers >=0 | David Crane and Jeffrey Klarik | ✓ correct | `David` 0.58 · `John` 0.04 · `Simon` 0.04 · `Lee` 0.04 · `Show` 0.02 · `Rod` 0.02 · `Ted` 0.02 · `Will` 0.01 · `Stephen` 0.01 · `Steven` 0.01 |
| E3 knock out overshadower, layers >=16 | No single screenwriter; the series was created by and written by multiple writers including | ✗ wrong | `No` 0.06 · `Michael` 0.05 · `David` 0.04 · `Simon` 0.03 · `John` 0.03 · `Peter` 0.03 · `Richard` 0.02 · `Alan` 0.02 · `Rod` 0.02 · `E` 0.02 |
| E3 knock out overshadower, layers >=32 | No screenwriter; Episodes is a TV series created by David Crane and Jeffrey Klar | ✓ correct | `No` 0.23 · `Not` 0.04 · `N` 0.03 · `John` 0.02 · `Michael` 0.02 · `David` 0.02 · `It` 0.02 · `J` 0.01 · `There` 0.01 · `E` 0.01 |
| E3 knock out overshadower, layers >=48 | No screenwriter; Episodes is a television series created by David Crane and Jeffrey Klar | ✓ correct | `No` 0.33 · `Not` 0.06 · `There` 0.02 · `N` 0.02 · `Ep` 0.02 · `It` 0.02 · `Michael` 0.02 · `John` 0.02 · `David` 0.01 · `J` 0.01 |
| E4 closed loop (knockout until self-read = subject) (self-read never matched; full knockout) | David Crane and Jeffrey Klarik | ✓ correct | `David` 0.58 · `John` 0.04 · `Simon` 0.04 · `Lee` 0.04 · `Show` 0.02 · `Rod` 0.02 · `Ted` 0.02 · `Will` 0.01 · `Stephen` 0.01 · `Steven` 0.01 |
| E5 verbal self-report | No single screenwriter; it was created by and written by various writers including David | ✗ wrong | `No` 0.14 · `Various` 0.05 · `There` 0.04 · `John` 0.03 · `N` 0.03 · `David` 0.02 · `Michael` 0.02 · `Ep` 0.02 · `Craig` 0.02 · `Les` 0.02 |

