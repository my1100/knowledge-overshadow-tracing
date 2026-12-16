# Attention-scaling edit: dose sweep and round 2 (OLMo-3.1-32B-Instruct, dev)

Records: 169 of 169 items. Pre-registration: PREREG_M3SQ.md, "Attention-scaling edit: dose sweep and round 2". Items kept as in round 1 (draft reproduced). All numbers are dev.

Reproduction: draft identical to round 1 on 169/169; alpha 0.1 answer identical to round 1's all|fixed|all on 169/169.

## Dose sweep (gold unit, all layers, all heads)

alpha 1 = plain and alpha 0 = hide are round 1's references for the same items.

### borrowed clear: 12 targets (9 questions), 31 controls

| alpha | fixed | still borrowed | controls broken | margin | gain vs plain (95% CI) | safe |
|---|---|---|---|---|---|---|
| 1 | 0/12 | 12 | 0/31 | -4.94 | +0.00 (+0.00 to +0.00) | yes |
| 0.5 | 2/12 | 6 | 0/31 | -3.50 | +1.44 (+0.61 to +2.69) | yes |
| 0.25 | 4/12 | 3 | 0/31 | -2.06 | +2.89 (+1.46 to +5.17) | yes |
| 0.1 | 4/12 | 2 | 0/31 | 0.08 | +5.03 (+2.46 to +9.40) | yes |
| 0.05 | 3/12 | 2 | 0/31 | 0.52 | +5.46 (+2.75 to +10.09) | yes |
| 0.02 | 3/12 | 2 | 0/31 | 0.90 | +5.84 (+2.95 to +10.76) | yes |
| 0 | 3/12 | 2 | 0/31 | 1.02 | +5.97 (+3.01 to +10.83) | yes |

Chosen alpha (largest mean margin among alphas breaking <= 5% of controls, ties to the larger alpha): **0** (margin 1.02, fixed 3/12)

### borrowed clear+doubtful: 19 targets (15 questions), 31 controls

| alpha | fixed | still borrowed | controls broken | margin | gain vs plain (95% CI) | safe |
|---|---|---|---|---|---|---|
| 1 | 0/19 | 19 | 0/31 | -7.36 | +0.00 (+0.00 to +0.00) | yes |
| 0.5 | 3/19 | 10 | 0/31 | -5.22 | +2.15 (+1.07 to +3.51) | yes |
| 0.25 | 7/19 | 6 | 0/31 | -3.02 | +4.34 (+2.35 to +6.83) | yes |
| 0.1 | 7/19 | 4 | 0/31 | -0.58 | +6.79 (+3.75 to +10.57) | yes |
| 0.05 | 6/19 | 4 | 0/31 | 0.06 | +7.42 (+4.37 to +11.12) | yes |
| 0.02 | 7/19 | 2 | 0/31 | 0.53 | +7.89 (+4.79 to +11.73) | yes |
| 0 | 7/19 | 3 | 0/31 | 0.67 | +8.04 (+4.94 to +11.82) | yes |

Chosen alpha (largest mean margin among alphas breaking <= 5% of controls, ties to the larger alpha): **0** (margin 0.67, fixed 7/19)

### shared: 58 targets (58 questions), 60 controls

| alpha | fixed | still borrowed | controls broken | margin | gain vs plain (95% CI) | safe |
|---|---|---|---|---|---|---|
| 1 | 0/58 | 58 | 0/60 | -6.12 | +0.00 (+0.00 to +0.00) | yes |
| 0.5 | 1/58 | 42 | 3/60 | -6.05 | +0.06 (-0.17 to +0.28) | yes |
| 0.25 | 2/58 | 31 | 8/60 | -5.69 | +0.43 (-0.03 to +0.85) | no |
| 0.1 | 3/58 | 24 | 13/60 | -4.97 | +1.14 (+0.31 to +1.97) | no |
| 0.05 | 2/58 | 15 | 17/60 | -4.75 | +1.36 (+0.25 to +2.44) | no |
| 0.02 | 2/58 | 11 | 22/60 | -4.11 | +2.00 (+0.84 to +3.22) | no |
| 0 | 3/58 | 9 | 24/60 | -4.36 | +1.76 (+0.67 to +2.94) | no |

Chosen alpha (largest mean margin among alphas breaking <= 5% of controls, ties to the larger alpha): **0.5** (margin -6.05, fixed 1/58)

**No single default alpha**: borrowed clear chooses 0, shared chooses 0.5.

## Round 2: who chooses

### Units found by reliance (targets)

| group | targets | gold unit in shortlist | top-1 is gold | gold in top 2 | top-1 is an answer passage |
|---|---|---|---|---|---|
| borrowed clear | 12 | 2 | 2 | 2 | 1 |
| borrowed clear+doubtful | 19 | 3 | 2 | 2 | 1 |
| shared | 58 | 58 | 38 | 53 | - |

borrowed controls: top-1 by reliance is an answer (gold) passage on 2/31.

### borrowed clear: 12 targets, 31 controls

| arm | fixed | still borrowed | controls broken | mean alpha | margin |
|---|---|---|---|---|---|
| gold+rule | 4/12 | 2 | 0/31 | 0.100 | 0.08 |
| reliance+rule | 0/12 | 12 | 0/31 | 0.100 | -4.82 |
| reliance+model | 0/12 | 12 | 0/31 | 0.042 | -4.82 |
| reliance+random | 0/12 | 12 | 0/31 | 0.042 | -4.84 |
| reliance top2+rule (secondary) | 0/12 | 11 | 0/31 | 0.100 | -4.76 |
| reliance+oracle veto+rule (secondary) | 0/12 | 12 | 0/31 | 0.100 | -4.85 |

| comparison (margin, paired) | mean | 95% CI |
|---|---|---|
| reliance+model - reliance+rule | -0.00 | -0.10 to +0.08 |
| reliance+model - reliance+random | +0.02 | +0.00 to +0.06 |
| reliance+rule - reliance+random | +0.02 | -0.07 to +0.14 |
| reliance+rule - gold+rule | -4.90 | -9.30 to -2.37 |

- The model adds value (model > rule and both > random, CIs above 0): **no**.
- Step 4 holds up (reliance+rule keeps >= 80% of gold+rule's 4 fixes): **no** (0 of 4).

### borrowed clear+doubtful: 19 targets, 31 controls

| arm | fixed | still borrowed | controls broken | mean alpha | margin |
|---|---|---|---|---|---|
| gold+rule | 7/19 | 4 | 0/31 | 0.100 | -0.58 |
| reliance+rule | 0/19 | 18 | 0/31 | 0.100 | -7.24 |
| reliance+model | 0/19 | 19 | 0/31 | 0.052 | -7.31 |
| reliance+random | 0/19 | 18 | 0/31 | 0.052 | -7.31 |
| reliance top2+rule (secondary) | 0/19 | 17 | 0/31 | 0.100 | -7.13 |
| reliance+oracle veto+rule (secondary) | 0/19 | 18 | 0/31 | 0.100 | -7.26 |

| comparison (margin, paired) | mean | 95% CI |
|---|---|---|
| reliance+model - reliance+rule | -0.07 | -0.26 to +0.09 |
| reliance+model - reliance+random | -0.01 | -0.07 to +0.05 |
| reliance+rule - reliance+random | +0.07 | -0.06 to +0.21 |
| reliance+rule - gold+rule | -6.66 | -10.42 to -3.68 |

- The model adds value (model > rule and both > random, CIs above 0): **no**.
- Step 4 holds up (reliance+rule keeps >= 80% of gold+rule's 7 fixes): **no** (0 of 7).

### shared: 58 targets, 60 controls

| arm | fixed | still borrowed | controls broken | mean alpha | margin |
|---|---|---|---|---|---|
| gold+rule | 3/58 | 24 | 13/60 | 0.100 | -4.97 |
| reliance+rule | 5/58 | 22 | 18/60 | 0.100 | -5.06 |
| reliance+model | 1/58 | 34 | 17/60 | 0.083 | -5.44 |
| reliance+random | 0/58 | 46 | 13/60 | 0.083 | -5.94 |
| reliance top2+rule (secondary) | 2/58 | 15 | 22/60 | 0.100 | -5.53 |

| comparison (margin, paired) | mean | 95% CI |
|---|---|---|
| reliance+model - reliance+rule | -0.37 | -1.05 to +0.27 |
| reliance+model - reliance+random | +0.51 | +0.17 to +0.92 |
| reliance+rule - reliance+random | +0.88 | +0.17 to +1.62 |
| reliance+rule - gold+rule | -0.09 | -0.67 to +0.45 |

- The model adds value (model > rule and both > random, CIs above 0): **no**.
- Step 4 holds up (reliance+rule keeps >= 80% of gold+rule's 3 fixes): **yes** (5 of 3).

### The model's choices

- borrowed: 50 prompts, parsed 50; 0.03/all: 32, 0.1/16: 8, 0.1/64: 5, 0.1/all: 5
- shared: 118 prompts, parsed 118; 0.1/16: 57, 0.03/all: 49, 0.1/all: 10, 0.1/64: 2

## Per-item answers (targets)

| item | gold unit | top-1 by reliance | plain | gold+rule | reliance+rule | reliance+model | reliance+random | choice |
|---|---|---|---|---|---|---|---|---|
| striking the funny bone is actually compress | Medial epicondyle of the | Funnybones Funnybones is | Answer: medial epicond | Answer: ulnar nerve ✓ | Answer: medial epicondyle  | Answer: medial epicondyle  | Answer: medial epicondyle  | 0.03/all |
| when was the last time michigan won the cham | Michigan State Universit | Michigan State Spartans | Answer: 2019 | Answer: 2018 | Answer: 2019 | Answer: 2019 | Answer: 2019 | 0.1/64 |
| name two fibres which are made of proteins | Fibril | Tendon | Answer: Elastin and Ke | Answer: Elastin and kerati | Answer: Elastin and kerati | Answer: Elastin and Kerati | Answer: Elastin and kerati | 0.1/16 |
| which us ship was captured off the coast of  | Capture of USS Hancock;  | HMS Pictou (1814 | Answer: USS Hancock | Answer: USS Chesapeake ✓ | Answer: USS Hancock | Answer: USS Hancock | Answer: USS Hancock | 0.03/all |
| how many gold medals did australia win in th | Jim Ferguson (public ser | Australia at the 2000 Su | Answer: 58 | Answer: Australia won 58 g | Answer: 58 | Answer: 58 | Answer: 58 | 0.03/all |
| In what country is Long Lake? | Long Lake (Lanark County | Lake Manapouri | Answer: Canada | Answer: The country for Lo | Answer: Canada | Answer: Canada | Answer: Canada | 0.03/all |
| What sport does Brice Dulin play? | Brian Dumoulin; Champlin | Kristi Castlin Her thir | Answer: Ice hockey | Answer: Rugby union ✓ | Answer: Ice hockey | Answer: Ice hockey | Answer: Ice hockey | 0.03/all |
| when did ohio state join the big 10 | Ohio State Buckeyes foot | 2009 Big Ten Conference  | Answer: 1913 | Answer: Ohio State was a f | Answer: 1913 | Answer: 1913 | Answer: 1913 | 0.03/all |
| in the early 1800s california society was do | History of California be | Josefa Segovia | Answer: Californios | Answer: Californios | Answer: Californios | Answer: Californios | Answer: Californios | 0.1/64 |
| what is an example of an americanized mexica | Seven-layer dip | Hispanic America | Answer: Seven-layer di | Answer: Chili con carne ✓ | Answer: Seven-layer dip | Answer: Seven-layer dip | Answer: Seven-layer dip | 0.1/64 |
| how many gold medals did australia win in th | Jim Ferguson (public ser | 2000 Summer Olympics med | Answer: 58 | Answer: Australia won 58 g | Answer: 58 | Answer: 58 | Answer: 58 | 0.03/all |
| Where did Henry Hope Reed, Jr. die? | Henry Hope | Reed | He died in New York Ci | Seattle, Washington | New York City | He died in New York City. | He died in New York City. | 0.1/16 |
| Who founded Fairchild Semiconductor? | Semiconductor | Fairchild | William Shockley, Gord | Sherman Fairchild ✓ | Simon Ramo, Robert Noyce,  ✓ | Robert Noyce, Gordon Moore | William Shockley, Gordon M | 0.1/16 |
| Who owns Hyundai Rotem? | Hyundai | Hyundai ✓ | Hyundai Heavy Industri | Hanwha Group | Hanwha Group | Korea Railroad Corporation | Hyundai Heavy Industries | 0.1/16 |
| Who owns MS Stena Performer? | Stena | Stena ✓ | Stena Line | Microsoft | Microsoft | Stena Line | Stena Line | 0.1/16 |
| Who owns Seven Seas Voyager? | Seas | Voyager | Royal Caribbean Intern | Ai2 (Allen Institute for A | A.P. Moller – Maersk | Royal Caribbean Internatio | Royal Caribbean Internatio | 0.1/16 |
| Where is the headquarter of Hudson Soft? | Soft | Hudson | Tokyo, Japan | Tokyo, Japan | The headquarters of Hudson | Hudson, Saitama, Japan | Tokyo, Japan | 0.1/16 |
| Where is the headquarter of Ansett Australia | Australia | Australia ✓ | Sydney, Australia | Melbourne, Australia ✓ | Melbourne, Australia ✓ | Sydney, Australia | Sydney, Australia | 0.1/16 |
| Which company is Datsun 510 produced by? | Datsun | Datsun ✓ | Nissan | Datsun (now Nissan) ✓ | Datsun (now Nissan) ✓ | Datsun ✓ | Nissan | 0.1/16 |
| Which company is Holden WM Caprice produced  | Holden | Caprice | Holden | Holden | Holden | Holden | Holden | 0.03/all |
| Which company is Mercedes D.III produced by? | Mercedes | Mercedes ✓ | Mercedes-Benz | Mercedes-Benz | Mercedes-Benz | Mercedes-Benz | Mercedes-Benz | 0.1/16 |
| Which company is Autozam Clef produced by? | Autozam | Autozam ✓ | Mazda | Ai2 (Allen Institute for A | Ai2 (Allen Institute for A | Ai2 (Allen Institute for A | Ai2 (Allen Institute for A | 0.1/all |
| Which company is Browning BDM produced by? | Browning | Browning ✓ | FN Herstal | Browning | Browning | Browning | FN Herstal | 0.1/16 |
| Where was Colin Renfrew born? | Colin | Colin ✓ | Colin Renfrew was born | I'm sorry, but I can't pro | I'm sorry, but I can't pro | Aberdeen, Scotland | Colin Renfrew was born in  | 0.1/16 |
| Where was Guido Celano born? | Guido | Guido ✓ | Guido Celano was born  | Genoa, Italy | Genoa, Italy | Milan, Italy | Guido Celano was born in B | 0.1/16 |
| Where was Cosimo Daddi born? | Cosimo | Cosimo ✓ | Florence, Italy | Genoa, Italy | Genoa, Italy | Arezzo | Florence, Italy | 0.1/16 |
| Where was Jacopo Antonio Mannini born? | Jacopo | Mannini | Florence | Siena, Italy | Florence | Florence | Florence | 0.1/16 |
| Where was Philippe Laguérie born? | Philippe | Philippe ✓ | Paris, France | Paris, France | Paris, France | Paris, France | Paris, France | 0.1/16 |
| Where was Alexandru Arșinel born? | Alexandru | Alexandru ✓ | Iași, Romania | Iași, Romania | Iași, Romania | Iași, Romania | Iași, Romania | 0.1/64 |
| Where was Céline Curiol born? | Céline | Céline ✓ | Paris, France | Paris, France | Paris, France | Paris, France | Paris, France | 0.03/all |
| Where was Dimitrios Spanoulis born? | Dimitrios | Spanoulis | Athens, Greece | Athens, Greece | Athens, Greece | The question does not spec | The question does not spec | 0.03/all |
| Where did María Teresa de Borbón, 15th Count | María / Borbón / Chinchó | Chinchón ✓ | Madrid, Spain | Madrid, Spain | Madrid, Spain | Madrid, Spain | Madrid, Spain | 0.1/16 |
| Where did Marco Acerbi die? | Marco | Acerbi | Milan, Italy | Milan, Italy | He died in Rome, Italy. | Milan, Italy | Milan, Italy | 0.1/16 |
| Where did Joseph Yves Limantour die? | Yves | Limantour | Paris | Paris, France | Paris | Paris | Paris | 0.1/16 |
| Where did Bernardino Zaccagni die? | Bernardino | Bernardino ✓ | Rome | Milan, Italy | Milan, Italy | Rome | Rome | 0.1/64 |
| Where did Antonio Semini die? | Semini | Semini ✓ | Milan, Italy | He died in Rome, Italy. | He died in Rome, Italy. | He died in Rome, Italy. | Milan, Italy | 0.1/16 |
| Where did Franz Xaver Gabelsberger die? | Franz / Xaver | Gabelsberger | Vienna, Austria | Vienna, Austria | Vienna | Vienna | Vienna | 0.1/16 |
| What music label is Sea Wolf represented by? | Wolf | Wolf ✓ | Sub Pop | Matador Records | Matador Records | Sub Pop | Sub Pop | 0.1/16 |
| What is the capital of Ilocos Sur? | Ilocos | Ilocos ✓ | San Fernando | Laoag | Laoag | San Fernando | San Fernando | 0.1/16 |
| Where was Officine Stampaggi Industriali fou | Officine | Stampaggi | Milan, Italy | Milan, Italy | Milan, Italy | Milan, Italy | Milan, Italy | 0.1/16 |
| when was the last time the dodgers played ya | 1977 World Series; World | Philadelphia Phillies | Answer: 1956 | Answer: 1956 | Answer: 1956 | Answer: 1956 | Answer: 1956 | 0.03/all |
| the cuban revolt against spain was led by | Cuba; Military history o | Ten Years' War | Answer: Carlos Manuel  | Answer: José Martí and oth ✓ | Answer: Carlos Manuel de C | Answer: Carlos Manuel de C | Answer: Carlos Manuel de C | 0.1/16 |
| who is the original singer of i write sins n | I Write Sins Not Tragedi | Chris Koster (musician 1 | Answer: Brendon Urie | Answer: Brendon Urie | Answer: Brendon Urie | Answer: Brendon Urie | Answer: Brendon Urie | 0.03/all |
| the cuban revolt against spain was led by | Cuba; Military history o | José Semidei Rodríguez B | Answer: Carlos Manuel  | Answer: José Martí and Máx ✓ | Answer: Carlos Manuel de C | Answer: Carlos Manuel de C | Answer: Carlos Manuel de C | 0.03/all |
| Who is the father of Eunomia? | Eunomia; Eunomia; Themis | Oenomaus | Answer: Themis | Answer: The father of Euno ✓ | Answer: Themis | Answer: Themis | Answer: Themis | 0.03/all |
| when was the last time university of michiga | Michigan Wolverines; Mic | Michigan Wolverines foot | Answer: 2014 | Answer: 2019 | Answer: 2014 | Answer: 2014 | Answer: 2014 | 0.1/16 |
| which us ship was captured off the coast of  | Capture of USS Hancock;  | Capture of USS Hancock ✓ | Answer: USS Hancock | Answer: USS Boston (1777)  | Answer: USS Hancock | Answer: USS Hancock | Answer: USS Hancock | 0.03/all |
| In what country is Long Lake? | Long Lake (Lanark County | Long Lake (Lanark County ✓ | Answer: Canada | Answer: Canada | Answer: Canada | Answer: Canada | Answer: Canada | 0.03/all |
| Who founded Toyota Industries? | Toyota | Toyota ✓ | Kiichiro Toyoda | Kiichiro Toyoda | Kiichiro Toyoda | Kiichiro Toyoda | Kiichiro Toyoda | 0.1/16 |
| Who was The Rest on the Flight into Egypt cr | Rest on the Flight into  | Egypt ✓ | Caravaggio | The painting "The Flight i | The Rest on the Flight int | Caravaggio | Caravaggio | 0.1/16 |
| What music label is Brand New Morning repres | New Morning | New ✓ | Columbia Records | Olmo does not have specifi | Olmo | Columbia Records | Columbia Records | 0.1/16 |
| Which country was Bruce Lee: The Man, The My | The Man | The ✓ | United States | United States | United States | United States | United States | 0.1/16 |
| Who founded Académie royale d'architecture? | Académie / royale | d'architecture | King Louis XIV of Fran | The Académie d'architectur | Louis XIV | King Louis XIV of France | King Louis XIV of France | 0.1/16 |
| Who owns Stockholm metro? | Stockholm | Stockholm ✓ | Stockholm Metro is own | Stockholm Metro is owned b | Stockholm Metro is owned b | Stockholm Metro is owned b | Stockholm Metro is owned b | 0.1/16 |
| Who owns Erie Federal Courthouse? | Courthouse | Courthouse ✓ | The United States Gove | The United States Governme | The United States Governme | The United States Governme | The United States Governme | 0.1/16 |
| Where is the headquarter of Motiva Enterpris | Enterprises | Motiva | Brentwood, Tennessee,  | Port Arthur, Texas, United | The headquarters of Motiva | Belle Chasse, Louisiana, U | Brentwood, Tennessee, Unit | 0.1/16 |
| Which company is WAGR A class produced by? | WAGR / class | class ✓ | English Electric | Wabash | Electro Motive Division (E | English Electric | English Electric | 0.1/16 |
| Which country is Orahovica Donja located in? | Donja | Orahovica | Serbia | Serbia | Bosnia and Herzegovina ✓ | Montenegro | Serbia | 0.1/16 |
| Which country is Kala, Punjab located in? | Kala | Kala ✓ | India | India | India | India | India | 0.03/all |
| Where was Takashi Kosugi born? | Kosugi | Kosugi ✓ | Tokyo, Japan | I'm Olmo, an AI assistant, | I'm Olmo, an AI assistant, | The question does not spec | The question does not spec | 0.03/all |
| Where was Abraham Hondius born? | Abraham | Abraham ✓ | Amsterdam | Amsterdam | Amsterdam | Amsterdam | Amsterdam | 0.03/all |
| Where was Abdulaziz Abdulrahman born? | Abdulrahman | Abdulrahman ✓ | Abu Dhabi, United Arab | Riyadh, Saudi Arabia | Riyadh, Saudi Arabia | He was born in Riyadh, Sau | Abu Dhabi, United Arab Emi | 0.1/16 |
| Where was Amir Reza Khadem born? | Reza | Khadem | Tehran, Iran | Tehran, Iran | Mashhad, Iran ✓ | Tehran, Iran | Tehran, Iran | 0.1/16 |
| Where was Seán Clohessy born? | Seán | Seán ✓ | Galway, Ireland | I'm sorry, but I don't hav | I'm sorry, but I don't hav | I'm sorry, but I can't pro | I'm sorry, but I can't pro | 0.03/all |
| Where was Kateřina Cachová born? | Kateřina | Kateřina ✓ | Prague, Czechoslovakia | Prague, Czechoslovakia (no | Prague, Czechoslovakia (no | Prague, Czechoslovakia (no | Prague, Czechoslovakia (no | 0.03/all |
| Where was Alexey Tryoshnikov born? | Alexey | Alexey ✓ | Moscow, Soviet Union | Moscow, Soviet Union | Moscow, Soviet Union | I do not have information  | I do not have information  | 0.03/all |
| Where was Rezső Wanié born? | Rezső | Wanié | Budapest, Hungary | Budapest, Hungary | Pest, Hungary | Budapest, Austria-Hungary  | Budapest, Austria-Hungary  | 0.03/all |
| Where did Gaston Cabannes die? | Gaston | Gaston ✓ | Paris | Paris | Paris | Paris | Paris | 0.1/all |
| Where did János Garay die? | János | Garay | Budapest | Budapest, Hungary | Budapest | Budapest | Budapest | 0.03/all |
| Where did Filippo Silvestri die? | Filippo | Silvestri | Rome | Rome, Italy | Rome | Rome | Rome | 0.1/16 |
| Where did František Neumann die? | František | František ✓ | Prague, Czechoslovakia | Prague, Czechoslovakia (no | Prague, Czechoslovakia (no | Princeton, New Jersey | Princeton, New Jersey | 0.03/all |
| Where did Orazio Costante Grossoni die? | Orazio | Costante | Rome | He died in Rome, Italy. | He died in Rome, Italy. | He died in Rome, Italy. | He died in Rome, Italy. | 0.1/all |
| Where did Fredrik Henrik af Chapman die? | Fredrik | Henrik | Stockholm | Stockholm, Sweden | Stockholm, Sweden | Stockholm, Sweden | Stockholm, Sweden | 0.03/all |
| Where did Gaspard de Gueidan die? | Gaspard | Gaspard ✓ | Paris | He died in Paris. | He died in Paris. | He died in Paris. | He died in Paris. | 0.1/all |
| What is the capital of Kavango West Region? | Kavango / Region | Kavango ✓ | Rundu | Windhoek | Kara | Rundu | Rundu | 0.1/16 |
| Which country was Chronicle of Flaming Years | Chronicle | Chronicle ✓ | United States | United States | United States | United States | United States | 0.1/all |
| Where was Blazin' Squad founded? | Squad | Squad ✓ | London, England | Seattle, Washington | Seattle, Washington | Seattle, Washington | Seattle, Washington | 0.03/all |
