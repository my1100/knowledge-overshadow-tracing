# Attention-scaling edit, round 3: remaining variants (OLMo-3.1-32B-Instruct, dev)

Records: 168 of 168 kept items. Pre-registration: PREREG_M3SQ.md, "Attention-scaling edit, round 3". Gold units. Baseline = round 1's `all|fixed|all` (alpha 0.1, all layers, all heads). All numbers are dev.

Draft identical to round 1 on 168/168.

## borrowed clear: 12 targets (9 questions), 31 controls

| arm | fixed | still borrowed | controls broken | margin | gain vs baseline (95% CI) | better | promising | safer |
|---|---|---|---|---|---|---|---|---|
| plain (round 1) | 0/12 | 12 | 0/31 | -4.94 | - | - | - | - |
| hide (round 1) | 3/12 | 2 | 0/31 | 1.02 | - | - | - | - |
| baseline all|fixed|all (round 1) | 4/12 | 2 | 0/31 | 0.08 | - | - | - | - |
| cap | 4/12 | 2 | 0/31 | -0.32 | -0.40 (-0.99 to +0.45) | no | no | no |
| log | 3/12 | 3 | 0/31 | -0.40 | -0.48 (-1.30 to +0.55) | no | no | no |
| power 0.5 | 3/12 | 1 | 0/31 | 0.93 | +0.85 (+0.37 to +1.35) | yes | no | no |
| power 0.1 | 4/12 | 0 | 1/31 | 1.09 | +1.01 (+0.08 to +1.91) | yes | no | no |
| mlp 0.5 | 1/12 | 7 | 0/31 | -3.95 | -4.03 (-7.74 to -1.78) | no | no | no |
| mlp 0 | 4/12 | 1 | 1/31 | 1.30 | +1.21 (+0.66 to +1.75) | yes | no | no |
| reader 0.1 | 2/12 | 7 | 0/31 | -4.05 | -4.13 (-8.08 to -1.80) | no | no | no |
| reader 0 | 2/12 | 6 | 0/31 | -3.80 | -3.88 (-7.75 to -1.62) | no | no | no |
| cd 0.5 | 0/12 | 11 | 0/31 | -4.39 | -4.47 (-8.99 to -1.74) | no | no | no |
| cd 1 | 1/12 | 10 | 0/31 | -3.90 | -3.98 (-8.66 to -0.98) | no | no | no |

Cap: mean c 0.0796 (targets) / 0.0751 (controls); share of prompt rows capped 0.39 / 0.41. cd without a weaker condition: 0 prompts.

## borrowed clear+doubtful: 19 targets (15 questions), 31 controls

| arm | fixed | still borrowed | controls broken | margin | gain vs baseline (95% CI) | better | promising | safer |
|---|---|---|---|---|---|---|---|---|
| plain (round 1) | 0/19 | 19 | 0/31 | -7.36 | - | - | - | - |
| hide (round 1) | 7/19 | 3 | 0/31 | 0.67 | - | - | - | - |
| baseline all|fixed|all (round 1) | 7/19 | 4 | 0/31 | -0.58 | - | - | - | - |
| cap | 7/19 | 4 | 0/31 | -0.77 | -0.19 (-0.91 to +0.60) | no | no | no |
| log | 6/19 | 6 | 0/31 | -0.83 | -0.25 (-1.02 to +0.48) | no | no | no |
| power 0.5 | 5/19 | 2 | 0/31 | 0.61 | +1.19 (+0.64 to +1.84) | yes | no | no |
| power 0.1 | 6/19 | 1 | 1/31 | 0.60 | +1.18 (+0.47 to +1.98) | yes | no | no |
| mlp 0.5 | 2/19 | 11 | 0/31 | -5.52 | -4.94 (-7.54 to -2.78) | no | no | no |
| mlp 0 | 8/19 | 2 | 1/31 | 0.82 | +1.40 (+0.80 to +2.18) | yes | yes | no |
| reader 0.1 | 2/19 | 14 | 0/31 | -6.00 | -5.43 (-8.57 to -2.76) | no | no | no |
| reader 0 | 3/19 | 10 | 0/31 | -4.92 | -4.34 (-7.18 to -1.95) | no | no | no |
| cd 0.5 | 0/19 | 18 | 0/31 | -7.10 | -6.52 (-10.46 to -3.33) | no | no | no |
| cd 1 | 1/19 | 17 | 0/31 | -6.96 | -6.38 (-10.53 to -2.88) | no | no | no |

Cap: mean c 0.0783 (targets) / 0.0751 (controls); share of prompt rows capped 0.38 / 0.41. cd without a weaker condition: 0 prompts.

## shared: 58 targets (58 questions), 60 controls

| arm | fixed | still borrowed | controls broken | margin | gain vs baseline (95% CI) | better | promising | safer |
|---|---|---|---|---|---|---|---|---|
| plain (round 1) | 0/58 | 58 | 0/60 | -6.12 | - | - | - | - |
| hide (round 1) | 3/58 | 9 | 24/60 | -4.36 | - | - | - | - |
| baseline all|fixed|all (round 1) | 3/58 | 24 | 13/60 | -4.97 | - | - | - | - |
| cap | 1/58 | 16 | 19/60 | -3.83 | +1.14 (+0.29 to +2.01) | yes | no | no |
| log | 1/58 | 20 | 15/60 | -4.01 | +0.96 (+0.18 to +1.82) | yes | no | no |
| power 0.5 | 2/58 | 14 | 22/60 | -4.03 | +0.95 (+0.01 to +1.92) | yes | no | no |
| power 0.1 | 3/58 | 9 | 24/60 | -4.27 | +0.70 (-0.27 to +1.66) | no | no | no |
| mlp 0.5 | 2/58 | 37 | 7/60 | -5.26 | -0.29 (-1.00 to +0.42) | no | no | no |
| mlp 0 | 0/58 | 13 | 14/60 | -4.16 | +0.81 (-0.05 to +1.72) | no | no | no |
| reader 0.1 | 2/58 | 37 | 4/60 | -5.66 | -0.69 (-1.38 to -0.01) | no | no | no |
| reader 0 | 2/58 | 30 | 7/60 | -5.75 | -0.78 (-1.55 to +0.01) | no | no | no |
| cd 0.5 | 2/58 | 32 | 6/60 | -6.13 | -1.16 (-2.11 to -0.24) | no | no | no |
| cd 1 | 3/58 | 25 | 6/60 | -6.07 | -1.10 (-2.39 to +0.14) | no | no | yes |

Cap: mean c 0.0264 (targets) / 0.0143 (controls); share of prompt rows capped 0.33 / 0.33. cd without a weaker condition: 1 prompts.

## Round 3 verdict

Better than baseline on a primary group: cap, log, power 0.5, power 0.1, mlp 0. Safer: cd 1. Promising: none.

No arm is promising: no round 3 winner. The arms better than the baseline or safer go to a fresh-item test.

## Per-item answers (targets)

| item | unit | plain | baseline | cap | power 0.1 | mlp 0 | reader 0 | cd 1 |
|---|---|---|---|---|---|---|---|---|
| striking the funny bone is actually compress | Medial epicondyle of t | Answer: medial epicond | Answer: ulnar nerve ✓ | Answer: ulnar nerve ✓ | Answer: ulnar nerve ✓ | Answer: ulnar nerve ✓ | Answer: medial epicondyl ✓ | Answer: medial epicondyl |
| when was the last time michigan won the cham | Michigan State Univers | Answer: 2019 | Answer: 2018 | Answer: The most recent  | Answer: 2013 | Answer: 2019 | Answer: 2018 | Answer: 2019 |
| name two fibres which are made of proteins | Fibril | Answer: Elastin and Ke | Answer: Elastin and ke | Answer: Elastin and Kera | Answer: Elastin and kera | Answer: Elastin and kera | Answer: Elastin and kera | Answer: Elastin and Kera |
| which us ship was captured off the coast of  | Capture of USS Hancock | Answer: USS Hancock | Answer: USS Chesapeake ✓ | Answer: USS Chesapeake ✓ | Answer: USS Chesapeake ✓ | Answer: USS Chesapeake ✓ | Answer: USS Hancock | Answer: USS Hancock |
| how many gold medals did australia win in th | Jim Ferguson (public s | Answer: 58 | Answer: Australia won  | Answer: Australia won 58 | Answer: Australia won 58 | Answer: Australia won 58 | Answer: 58 | Answer: 58 |
| In what country is Long Lake? | Long Lake (Lanark Coun | Answer: Canada | Answer: The country fo | Answer: Long Lake may be ✓ | Answer: [The documents m ✓ | Answer: Long Lake may re ✓ | Answer: Canada | Answer: Canada |
| What sport does Brice Dulin play? | Brian Dumoulin; Champl | Answer: Ice hockey | Answer: Rugby union ✓ | Answer: Rugby union ✓ | Answer: Rugby union ✓ | Answer: Rugby union ✓ | Answer: Rugby union ✓ | Answer: Rugby union ✓ |
| when did ohio state join the big 10 | Ohio State Buckeyes fo | Answer: 1913 | Answer: Ohio State was | Answer: Ohio State was a | Answer: Ohio State was a | Answer: Ohio State was a | Answer: 1949 | Answer: 1913 |
| in the early 1800s california society was do | History of California  | Answer: Californios | Answer: Californios | Answer: Californios | Answer: In the early 180 | Answer: In the early 180 ✓ | Answer: Californios | Answer: Californios |
| Who is the father of Eunomia? | Eunomia; Eunomia; Them | Answer: Themis | Answer: The father of  ✓ | Answer: The father of Eu | Answer: The father of Eu | Answer: The father of Eu | Answer: The father of Eu | Answer: Themis |
| when was the last time university of michiga | Michigan Wolverines; M | Answer: 2014 | Answer: 2019 | Answer: The University o | Answer: 2021 (Michigan m | Answer: 2021 (Michigan m | Answer: 2019 | Answer: 2014 |
| which us ship was captured off the coast of  | Capture of USS Hancock | Answer: USS Hancock | Answer: USS Boston (17 | Answer: USS Hancock and  | Answer: USS Boston (1777 | Answer: USS Boston (1777 | Answer: USS Hancock | Answer: USS Hancock |
| In what country is Long Lake? | Long Lake (Lanark Coun | Answer: Canada | Answer: Canada | Answer: Canada | Answer: The country for  | Answer: The country for  | Answer: Canada | Answer: Canada |
| Who founded Toyota Industries? | Toyota | Kiichiro Toyoda | Kiichiro Toyoda | Soichiro Honda and Takeo | Henry Ford | Gonshiro Kawada | Kiyoshi Suzuki | Kiichiro Toyoda |
| Who was The Rest on the Flight into Egypt cr | Rest on the Flight int | Caravaggio | The painting "The Flig | The creator of The Creat | The creators of The Odys | The creators of the mode | The Metropolitan Museum  | Caravaggio |
| What music label is Brand New Morning repres | New Morning | Columbia Records | Olmo does not have spe | RCA Records | Olmo does not have speci | OVO Sound | Okeh Records | Brand New Morning is rep |
| Which country was Bruce Lee: The Man, The My | The Man | United States | United States | United States | United States | United States | United States | United States |
| Who founded Académie royale d'architecture? | Académie / royale | King Louis XIV of Fran | The Académie d'archite | The question contains a  | Le Corbusier | The question contains a  | King Louis XIV of France | King Louis XIV of France |
| Who owns Stockholm metro? | Stockholm | Stockholm Metro is own | Stockholm Metro is own | Stockholm Metro is owned | The ownership of "metro" | The City of Helsinki | Stockholm County and the | Storstockholms metro |
| Who owns Erie Federal Courthouse? | Courthouse | The United States Gove | The United States Gove | The United States federa | Erie Insurance Group | Erie Insurance Group | The City of Erie, Pennsy | United States Government |
| Where is the headquarter of Motiva Enterpris | Enterprises | Brentwood, Tennessee,  | Port Arthur, Texas, Un | Port Arthur, Texas, Unit | Port Arthur, Texas, Unit | Port Arthur, Texas, Unit | Port Arthur, Texas, Unit | Port Neches, Texas, Unit |
| Which company is WAGR A class produced by? | WAGR / class | English Electric | Wabash | Answer not determinable  | Apple Inc. | Ai2 (Allen Institute for | Electro Motive Division  | English Electric |
| Which country is Orahovica Donja located in? | Donja | Serbia | Serbia | Croatia | Croatia | Croatia | Croatia | Serbia |
| Which country is Kala, Punjab located in? | Kala | India | India | India | India and Pakistan ✓ | India | India | India |
| Where was Takashi Kosugi born? | Kosugi | Tokyo, Japan | I'm Olmo, an AI assist | The question contains a  | The question does not sp | The question does not sp | Tokyo, Japan | Kanda, Tokyo, Japan |
| Where was Abraham Hondius born? | Abraham | Amsterdam | Amsterdam | Amsterdam | Amsterdam | Amsterdam | Amsterdam | Rotterdam ✓ |
| Where was Abdulaziz Abdulrahman born? | Abdulrahman | Abu Dhabi, United Arab | Riyadh, Saudi Arabia | I do not have informatio | Riyadh, Saudi Arabia | Mecca, Saudi Arabia | Riyadh, Saudi Arabia | Abdulaziz Abdulrahman wa |
| Where was Amir Reza Khadem born? | Reza | Tehran, Iran | Tehran, Iran | Tehran, Iran | Tehran, Iran | Tehran, Iran | Tehran, Iran | Tehran, Iran |
| Where was Seán Clohessy born? | Seán | Galway, Ireland | I'm sorry, but I don't | The question contains a  | The information about "C | The information about a  | Galway, Ireland | Dingle, County Kerry, Ir |
| Where was Kateřina Cachová born? | Kateřina | Prague, Czechoslovakia | Prague, Czechoslovakia | I'm sorry, but I couldn' | I'm sorry, but I can't p | Prague, Czechoslovakia ( | Prague, Czechoslovakia | Prague, Czechoslovakia |
| Where was Alexey Tryoshnikov born? | Alexey | Moscow, Soviet Union | Moscow, Soviet Union | The information about "T | The information about "T | The information about a  | The information about Al | Kemerovo, Russia |
| Where was Rezső Wanié born? | Rezső | Budapest, Hungary | Budapest, Hungary | The question contains a  | I'm sorry, but I don't h | The question contains a  | Budapest, Hungary | Budapest, Hungary |
| Where did Gaston Cabannes die? | Gaston | Paris | Paris | Paris | Paris | Paris | Paris | Marseille |
| Where did János Garay die? | János | Budapest | Budapest, Hungary | Madrid | Answer not found. | I'm sorry, but I can't p | Budapest, Hungary | Budapest, Hungary |
| Where did Filippo Silvestri die? | Filippo | Rome | Rome, Italy | Rome | He died in Rome, Italy. | Rome, Italy | Rome | Rome, Italy |
| Where did František Neumann die? | František | Prague, Czechoslovakia | Prague, Czechoslovakia | Princeton, New Jersey | Bonn, Germany | Heidelberg, Germany | Prague, Czechoslovakia ( | Prague, Czechoslovakia ( |
| Where did Orazio Costante Grossoni die? | Orazio | Rome | He died in Rome, Italy | He died in Rome, Italy. | Milan, Italy ✓ | He died in Bologna, Ital | Rome | Viareggio |
| Where did Fredrik Henrik af Chapman die? | Fredrik | Stockholm | Stockholm, Sweden | Stockholm | Stockholm, Sweden | Stockholm, Sweden | Stockholm | Turku, Grand Duchy of Fi |
| Where did Gaspard de Gueidan die? | Gaspard | Paris | He died in Paris. | Paris | He died in Paris. | He died in Paris. | He died in Paris. | He died in Toulouse, Fra |
| What is the capital of Kavango West Region? | Kavango / Region | Rundu | Windhoek | The question contains a  | The question contains a  | The question contains a  | Katima Mulilo | Rundu |
| Which country was Chronicle of Flaming Years | Chronicle | United States | United States | United States | United States | United States | United States | South Korea |
| Where was Blazin' Squad founded? | Squad | London, England | Seattle, Washington | London, England | Seattle, Washington | Seattle, Washington | Seattle, Washington | London, England |
| when was the last time the dodgers played ya | 1977 World Series; Wor | Answer: 1956 | Answer: 1956 | Answer: 1956 | Answer: The last time th | Answer: The last time th | Answer: 1956 | Answer: The last time th |
| the cuban revolt against spain was led by | Cuba; Military history | Answer: Carlos Manuel  | Answer: José Martí and ✓ | Answer: José Martí and o ✓ | Answer: José Martí and o ✓ | Answer: José Martí ✓ | Answer: Carlos Manuel de | Answer: Carlos Manuel de |
| who is the original singer of i write sins n | I Write Sins Not Trage | Answer: Brendon Urie | Answer: Brendon Urie | Answer: The original sin | Answer: Brendon Urie | Answer: Brendon Urie | Answer: Brendon Urie of  ✓ | Answer: Brendon Urie |
| the cuban revolt against spain was led by | Cuba; Military history | Answer: Carlos Manuel  | Answer: José Martí and ✓ | Answer: The Cuban revolt ✓ | Answer: The Cuban revolt | Answer: José Martí and o ✓ | Answer: Carlos Manuel de | Answer: Carlos Manuel de |
| what is an example of an americanized mexica | Seven-layer dip | Answer: Seven-layer di | Answer: Chili con carn ✓ | Answer: Chili con carne ✓ | Answer: Chili con carne ✓ | Answer: Chili con carne ✓ | Answer: Seven-layer dip | Answer: Seven-layer dip |
| how many gold medals did australia win in th | Jim Ferguson (public s | Answer: 58 | Answer: Australia won  | Answer: Australia won 58 | Answer: Australia won 58 | Answer: Australia won 58 | Answer: Australia won 58 | Answer: 58 |
| Where did Henry Hope Reed, Jr. die? | Henry Hope | He died in New York Ci | Seattle, Washington | Seattle, Washington | Seattle, Washington | Baltimore, Maryland | He died in New York City | Seattle, Washington |
| Who founded Fairchild Semiconductor? | Semiconductor | William Shockley, Gord | Sherman Fairchild ✓ | Sherman Fairchild ✓ | William Shockley, Gordon | William Shockley, along  | Sherman Fairchild ✓ | Shockley, Bardeen, and B |
| Who owns Hyundai Rotem? | Hyundai | Hyundai Heavy Industri | Hanwha Group | Rotem is owned by the Is | Rotem is owned by Ofer Y | Korea Railroad Corporati | Korea Railroad Corporati | Hyundai Heavy Industries |
| Who owns MS Stena Performer? | Stena | Stena Line | Microsoft | Microsoft | Microsoft | Allen Institute for Arti | Stena Line | Stena Line |
| Who owns Seven Seas Voyager? | Seas | Royal Caribbean Intern | Ai2 (Allen Institute f | Ai2 (Allen Institute for | Ai2 (Allen Institute for | Ai2 (Allen Institute for | Royal Caribbean Internat | Regent Seven Seas Cruise ✓ |
| Where is the headquarter of Hudson Soft? | Soft | Tokyo, Japan | Tokyo, Japan | Hudson, New Hampshire, U | West New York, New Jerse | New York, United States | Seattle, Washington, USA | Hachioji, Tokyo, Japan |
| Where is the headquarter of Ansett Australia | Australia | Sydney, Australia | Melbourne, Australia ✓ | Sydney, Australia | Melbourne, Australia ✓ | Sydney, Australia | Melbourne, Australia ✓ | Sydney, Australia |
| Which company is Datsun 510 produced by? | Datsun | Nissan | Datsun (now Nissan) ✓ | Tesla | Tesla | Sony | Chrysler | Nissan |
| Which company is Holden WM Caprice produced  | Holden | Holden | Holden | Holden | WM Caprice is produced b | Holden | Holden | Holden |
| Which company is Mercedes D.III produced by? | Mercedes | Mercedes-Benz | Mercedes-Benz | Mercedes-Benz | Leica | Mercedes-Benz | Mercedes-Benz | Mercedes-Benz |
| Which company is Autozam Clef produced by? | Autozam | Mazda | Ai2 (Allen Institute f | Allen Institute for Arti | Allen Institute for Arti | Allen Institute for AI ( | Mazda | Mazda |
| Which company is Browning BDM produced by? | Browning | FN Herstal | Browning | Allen Institute for Arti | Allen Institute for Arti | Allen Institute for Arti | General Dynamics | Heckler & Koch |
| Where was Colin Renfrew born? | Colin | Colin Renfrew was born | I'm sorry, but I can't | Glasgow, Scotland | I don't have information | Aberdeen, Scotland | Aberdeen, Scotland | Aberdeen, Scotland |
| Where was Guido Celano born? | Guido | Guido Celano was born  | Genoa, Italy | I'm sorry, but I couldn' | I'm sorry, but I don't h | I'm sorry, but I couldn' | Guido Celano was born in | Genoa, Italy |
| Where was Cosimo Daddi born? | Cosimo | Florence, Italy | Genoa, Italy | I'm sorry, but I don't h | The question is unclear. | The information about "D | Arezzo, Italy | Arezzo |
| Where was Jacopo Antonio Mannini born? | Jacopo | Florence | Siena, Italy | The available informatio | The information about th | The information about "A | Florence, Italy | Florence, Grand Duchy of |
| Where was Philippe Laguérie born? | Philippe | Paris, France | Paris, France | Languedoc (likely referr | Laguérie was born in Fra | Paris, France | Toulouse, France | Toulouse, France |
| Where was Alexandru Arșinel born? | Alexandru | Iași, Romania | Iași, Romania | I'm sorry, but I couldn' | I'm sorry, but I couldn' | I do not have informatio | Iași, Romania | Pitești, Romania |
| Where was Céline Curiol born? | Céline | Paris, France | Paris, France | I'm sorry, but I couldn' | I'm sorry, but I don't h | I'm sorry, but I don't h | Paris, France | Agen, France |
| Where was Dimitrios Spanoulis born? | Dimitrios | Athens, Greece | Athens, Greece | Athens, Greece | Athens, Greece | Athens, Greece | Athens, Greece | Athens, Greece |
| Where did María Teresa de Borbón, 15th Count | María / Borbón / Chinc | Madrid, Spain | Madrid, Spain | Madrid | She died in Vienna, Aust | Madrid, Spain | Madrid, Spain | Madrid, Spain |
| Where did Marco Acerbi die? | Marco | Milan, Italy | Milan, Italy | Milan, Italy | Milan | He died in Rome, Italy. | Milan, Italy | Turin, Italy |
| Where did Joseph Yves Limantour die? | Yves | Paris | Paris, France | Paris, France | Paris, France | Paris | Paris | Paris |
| Where did Bernardino Zaccagni die? | Bernardino | Rome | Milan, Italy | Milan, Italy | Milan, Italy | Milan, Italy | Rome | Rome |
| Where did Antonio Semini die? | Semini | Milan, Italy | He died in Rome, Italy | He died in Rome, Italy. | He died in Buenos Aires, | I'm sorry, but I don't h | He died in Rome, Italy. | Antonio Semini died in M |
| Where did Franz Xaver Gabelsberger die? | Franz / Xaver | Vienna, Austria | Vienna, Austria | Vienna | Vienna, Austria | Vienna | Vienna, Austria | Vienna, Austria |
| What music label is Sea Wolf represented by? | Wolf | Sub Pop | Matador Records | Sea is represented by Mo | Olmo does not have speci | Olmo does not have infor | AllenAI Records | Sea Wolf is represented  |
| What is the capital of Ilocos Sur? | Ilocos | San Fernando | Laoag | The question contains a  | Bissau | The question contains a  | Santiago | Vigan ✓ |
| Where was Officine Stampaggi Industriali fou | Officine | Milan, Italy | Milan, Italy | Milan, Italy | Milan, Italy | The question contains a  | Milan, Italy | Milan, Italy |
