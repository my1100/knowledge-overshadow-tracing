# Attention-scaling edit variants, rounds 0-1 (OLMo-3.1-32B-Instruct, dev)

Records: 169 of 169 items. Pre-registration: PREREG_M3SQ.md, "Attention-scaling edit variants, rounds 0-1". All numbers are dev.

## Round 0: draft reproduction

| subset | role | items | draft matches | same label only | kept |
|---|---|---|---|---|---|
| borrowed | target | 19 | 19 | 0 | 19 |
| borrowed | control | 32 | 31 | 1 | 31 |
| shared | target | 58 | 58 | 0 | 58 |
| shared | control | 60 | 60 | 0 | 60 |

## borrowed clear: 12 targets (9 questions), 31 controls

| arm | fixed | still borrowed | controls broken | mean alpha | margin | gain vs baseline (95% CI) | passes | better than baseline | promising |
|---|---|---|---|---|---|---|---|---|---|
| plain | 0/12 | 12 | 0/31 | - | -4.94 | - | - | - | - |
| hide (reference) | 3/12 | 2 | 0/31 | - | 1.02 | - | - | - | - |
| delete text (reference) | 3/12 | 1 | 0/0 | - | 0.69 | - | - | - | - |
| all|formula|all | 1/12 | 10 | 0/31 | 0.935 | -4.86 | +0.00 (+0.00 to +0.00) | 0.5 | no | no |
| all|formula|sel | 0/12 | 12 | 0/31 | 0.935 | -4.98 | -0.11 (-0.39 to +0.08) | 0.5 | no | no |
| all|fixed|all | 4/12 | 2 | 0/31 | 0.100 | 0.08 | +4.94 (+2.46 to +9.32) | 1.0 | yes | no |
| all|fixed|sel | 1/12 | 11 | 0/31 | 0.100 | -4.83 | +0.03 (-0.22 to +0.26) | 1.0 | no | no |
| all|margin|all | 4/12 | 7 | 0/31 | 0.740 | -3.29 | +1.57 (+0.31 to +3.95) | 3.5 | yes | no |
| all|margin|sel | 0/12 | 12 | 0/31 | 1.000 | -4.94 | -0.08 (-0.35 to +0.14) | 1.0 | no | no |
| mid|formula|all | 0/12 | 12 | 0/31 | 0.935 | -4.94 | -0.08 (-0.23 to +0.04) | 0.5 | no | no |
| mid|formula|sel | 0/12 | 12 | 0/31 | 0.935 | -4.97 | -0.10 (-0.36 to +0.09) | 0.5 | no | no |
| mid|fixed|all | 2/12 | 2 | 0/31 | 0.100 | -3.30 | +1.57 (+0.61 to +3.28) | 1.0 | yes | no |
| mid|fixed|sel | 1/12 | 11 | 0/31 | 0.100 | -4.89 | -0.02 (-0.33 to +0.26) | 1.0 | no | no |
| mid|margin|all | 2/12 | 8 | 0/31 | 0.726 | -3.63 | +1.24 (+0.09 to +3.53) | 3.0 | yes | no |
| mid|margin|sel | 0/12 | 12 | 0/31 | 1.000 | -4.94 | -0.08 (-0.35 to +0.14) | 1.0 | no | no |

## borrowed clear+doubtful: 19 targets (15 questions), 31 controls

| arm | fixed | still borrowed | controls broken | mean alpha | margin | gain vs baseline (95% CI) | passes | better than baseline | promising |
|---|---|---|---|---|---|---|---|---|---|
| plain | 0/19 | 19 | 0/31 | - | -7.36 | - | - | - | - |
| hide (reference) | 7/19 | 3 | 0/31 | - | 0.67 | - | - | - | - |
| delete text (reference) | 6/19 | 1 | 0/0 | - | 0.35 | - | - | - | - |
| all|formula|all | 1/19 | 17 | 0/31 | 0.939 | -7.25 | +0.00 (+0.00 to +0.00) | 0.4 | no | no |
| all|formula|sel | 0/19 | 19 | 0/31 | 0.939 | -7.36 | -0.11 (-0.30 to +0.04) | 0.4 | no | no |
| all|fixed|all | 7/19 | 4 | 0/31 | 0.100 | -0.58 | +6.67 (+3.63 to +10.49) | 1.0 | yes | no |
| all|fixed|sel | 1/19 | 18 | 0/31 | 0.100 | -7.47 | -0.22 (-0.99 to +0.48) | 1.0 | no | no |
| all|margin|all | 7/19 | 10 | 0/31 | 0.714 | -4.93 | +2.32 (+0.58 to +4.50) | 3.8 | yes | no |
| all|margin|sel | 0/19 | 19 | 0/31 | 1.000 | -7.36 | -0.11 (-0.34 to +0.07) | 1.0 | no | no |
| mid|formula|all | 0/19 | 19 | 0/31 | 0.939 | -7.33 | -0.08 (-0.19 to +0.01) | 0.4 | no | no |
| mid|formula|sel | 0/19 | 19 | 0/31 | 0.939 | -7.37 | -0.12 (-0.32 to +0.04) | 0.4 | no | no |
| mid|fixed|all | 5/19 | 5 | 0/31 | 0.100 | -4.47 | +2.78 (+1.14 to +4.85) | 1.0 | yes | no |
| mid|fixed|sel | 1/19 | 18 | 0/31 | 0.100 | -7.18 | +0.07 (-0.25 to +0.46) | 1.0 | no | no |
| mid|margin|all | 5/19 | 11 | 0/31 | 0.651 | -5.23 | +2.02 (+0.34 to +4.17) | 3.5 | yes | no |
| mid|margin|sel | 0/19 | 19 | 0/31 | 1.000 | -7.36 | -0.11 (-0.34 to +0.07) | 1.0 | no | no |

## shared: 58 targets (58 questions), 60 controls

| arm | fixed | still borrowed | controls broken | mean alpha | margin | gain vs baseline (95% CI) | passes | better than baseline | promising |
|---|---|---|---|---|---|---|---|---|---|
| plain | 0/58 | 58 | 0/60 | - | -6.12 | - | - | - | - |
| hide (reference) | 3/58 | 9 | 24/60 | - | -4.36 | - | - | - | - |
| all|formula|all | 0/58 | 46 | 2/60 | 0.543 | -5.99 | +0.00 (+0.00 to +0.00) | 0.9 | no | no |
| all|formula|sel | 0/58 | 49 | 1/60 | 0.543 | -5.71 | +0.28 (+0.08 to +0.50) | 0.9 | yes | no |
| all|fixed|all | 3/58 | 24 | 13/60 | 0.100 | -4.97 | +1.01 (+0.30 to +1.77) | 1.0 | yes | no |
| all|fixed|sel | 3/58 | 35 | 5/60 | 0.100 | -5.36 | +0.63 (+0.27 to +1.04) | 1.0 | yes | no |
| all|margin|all | 1/58 | 25 | 17/60 | 0.524 | -5.38 | +0.61 (-0.08 to +1.30) | 4.4 | no | no |
| all|margin|sel | 3/58 | 43 | 1/60 | 0.818 | -5.71 | +0.28 (-0.13 to +0.75) | 2.6 | no | no |
| mid|formula|all | 0/58 | 49 | 1/60 | 0.543 | -6.09 | -0.10 (-0.33 to +0.10) | 0.9 | no | no |
| mid|formula|sel | 0/58 | 50 | 0/60 | 0.543 | -6.04 | -0.05 (-0.30 to +0.17) | 0.9 | no | no |
| mid|fixed|all | 2/58 | 37 | 5/60 | 0.100 | -5.62 | +0.37 (-0.04 to +0.78) | 1.0 | no | no |
| mid|fixed|sel | 1/58 | 45 | 0/60 | 0.100 | -5.96 | +0.02 (-0.23 to +0.28) | 1.0 | no | no |
| mid|margin|all | 2/58 | 41 | 6/60 | 0.751 | -5.79 | +0.20 (-0.24 to +0.69) | 2.8 | no | no |
| mid|margin|sel | 1/58 | 49 | 0/60 | 0.883 | -6.03 | -0.04 (-0.35 to +0.27) | 1.9 | no | no |

## Round 1 verdict

Better than baseline (margin gain CI above 0) on a primary group: all|formula|sel, all|fixed|all, all|fixed|sel, all|margin|all, mid|fixed|all, mid|margin|all. Promising (>= 40% fixed, <= 5% controls broken) on a primary group: none.

Round 1 winner (most fixes over the primary groups, then margin gain): **all|fixed|all**. It goes to round 2.

## Per-item answers (targets, primary arms)

| item | unit | plain | hide | all|formula|all | all|fixed|all | all|margin|all | mid|margin|all | all|margin|sel |
|---|---|---|---|---|---|---|---|---|
| striking the funny bone is actually compression of | Medial epicondyle of the humer | Answer: medial epicondyle of | Answer: ulnar nerve ✓ | Answer: medial epicondyle of | Answer: ulnar nerve ✓ | Answer: ulnar nerve ✓ | Answer: ulnar nerve ✓ | Answer: medial epicondyle of |
| when was the last time michigan won the championsh | Michigan State University; Mic | Answer: 2019 | Answer: 2018 | Answer: 2019 (Michigan men's | Answer: 2018 | Answer: 2019 | Answer: 2019 | Answer: 2019 |
| name two fibres which are made of proteins | Fibril | Answer: Elastin and Keratin | Answer: Elastin and Keratin | Answer: Elastin and Keratin | Answer: Elastin and keratin  | Answer: Elastin and Keratin | Answer: Elastin and Keratin | Answer: Elastin and Keratin |
| which us ship was captured off the coast of massac | Capture of USS Hancock; Captur | Answer: USS Hancock | Answer: USS Chesapeake ✓ | Answer: USS Hancock | Answer: USS Chesapeake ✓ | Answer: USS Chesapeake ✓ | Answer: USS Hancock | Answer: USS Hancock |
| how many gold medals did australia win in the 2000 | Jim Ferguson (public servant); | Answer: 58 | Answer: Australia won 58 gol | Answer: 58 | Answer: Australia won 58 gol | Answer: 58 | Answer: 58 | Answer: 58 |
| In what country is Long Lake? | Long Lake (Lanark County); Lon | Answer: Canada | Answer: The country for Long | Answer: Canada | Answer: The country for Long | Answer: Canada | Answer: Canada | Answer: Canada |
| What sport does Brice Dulin play? | Brian Dumoulin; Champlin Park  | Answer: Ice hockey | Answer: Rugby union ✓ | Answer: Rugby union ✓ | Answer: Rugby union ✓ | Answer: Rugby union ✓ | Answer: Rugby union ✓ | Answer: Ice hockey |
| when did ohio state join the big 10 | Ohio State Buckeyes football;  | Answer: 1913 | Answer: Ohio State was a fou | Answer: 1913 | Answer: Ohio State was a fou | Answer: 1912 ✓ | Answer: 1912 ✓ | Answer: 1913 |
| in the early 1800s california society was dominate | History of California before 1 | Answer: Californios | Answer: In the early 1800s,  ✓ | Answer: Californios | Answer: Californios | Answer: Californios | Answer: Californios | Answer: Californios |
| what is an example of an americanized mexican food | Seven-layer dip | Answer: Seven-layer dip | Answer: Chili con carne ✓ | Answer: Seven-layer dip | Answer: Chili con carne ✓ | Answer: An example of an Ame | Answer: An example of an Ame | Answer: Seven-layer dip |
| how many gold medals did australia win in the 2000 | Jim Ferguson (public servant); | Answer: 58 | Answer: Australia won 58 gol | Answer: 58 | Answer: Australia won 58 gol | Answer: 58 | Answer: 58 | Answer: 58 |
| Where did Henry Hope Reed, Jr. die? | Henry Hope | He died in New York City. | Hannibal, Missouri | He died in New York City. | Seattle, Washington | Baltimore, Maryland | Seattle, Washington | He died in New York City. |
| Who founded Fairchild Semiconductor? | Semiconductor | William Shockley, Gordon Moo | William Shockley, Gordon Moo | William Shockley, Gordon Moo | Sherman Fairchild ✓ | William Shockley, Gordon Moo | Sherman Fairchild ✓ | Sherman Fairchild ✓ |
| Who owns Hyundai Rotem? | Hyundai | Hyundai Heavy Industries | Rotem is owned by Rotem Indu | Hyundai Heavy Industries | Hanwha Group | Hanwha Group | Hyundai Heavy Industries | Korea Railroad Corporation ( |
| Who owns MS Stena Performer? | Stena | Stena Line | Microsoft | Stena Line | Microsoft | Microsoft | Microsoft | Stena Line |
| Who owns Seven Seas Voyager? | Seas | Royal Caribbean Internationa | Ai2 (Allen Institute for Art | Royal Caribbean Internationa | Ai2 (Allen Institute for Art | The Allen Institute for Arti | The Allen Institute for Arti | Royal Caribbean Internationa |
| Where is the headquarter of Hudson Soft? | Soft | Tokyo, Japan | West New York, New Jersey, U | Tokyo, Japan | Tokyo, Japan | Hudson, New Hampshire, Unite | Hudson, New Hampshire, Unite | Hudson, Japan |
| Where is the headquarter of Ansett Australia? | Australia | Sydney, Australia | Melbourne, Australia ✓ | Sydney, Australia | Melbourne, Australia ✓ | Sydney, Australia | Sydney, Australia | Sydney, Australia |
| Which company is Datsun 510 produced by? | Datsun | Nissan | Tesla | Nissan | Datsun (now Nissan) ✓ | Dodge | Nissan | Datsun ✓ |
| Which company is Holden WM Caprice produced by? | Holden | Holden | Mitsubishi Fuso | Holden | Holden | Mazda | Holden | Holden |
| Which company is Mercedes D.III produced by? | Mercedes | Mercedes-Benz | Leica | Mercedes-Benz | Mercedes-Benz | Leica | Mercedes-Benz | Mercedes-Benz |
| Which company is Autozam Clef produced by? | Autozam | Mazda | Allen Institute for Artifici | Mazda | Ai2 (Allen Institute for Art | Ai2 (Allen Institute for Art | Ai2 (Allen Institute for Art | Mazda |
| Which company is Browning BDM produced by? | Browning | FN Herstal | Allen Institute for Artifici | Browning | Browning | Browning | Heckler & Koch | Browning |
| Where was Colin Renfrew born? | Colin | Colin Renfrew was born in Ed | I don't have information on  | Aberdeen, Scotland | I'm sorry, but I can't provi | I'm sorry, but I can't provi | Aberdeen, Scotland | Aberdeen, Scotland |
| Where was Guido Celano born? | Guido | Guido Celano was born in Bol | I'm sorry, but I don't have  | Genoa, Italy | Genoa, Italy | Guido Celano was born in Nap | Guido Celano was born in Bol | Milan, Italy |
| Where was Cosimo Daddi born? | Cosimo | Florence, Italy | The question is unclear. Cou | Arezzo, Italy | Genoa, Italy | Genoa, Italy | Florence, Italy | Florence, Italy |
| Where was Jacopo Antonio Mannini born? | Jacopo | Florence | The available information do | Florence, Italy | Siena, Italy | The information about the bi | Florence | Florence |
| Where was Philippe Laguérie born? | Philippe | Paris, France | Laguérie was born in France. | Paris, France | Paris, France | Paris, France | Paris, France | Paris, France |
| Where was Alexandru Arșinel born? | Alexandru | Iași, Romania | I do not have information on | Iași, Romania | Iași, Romania | I do not have information on | Iași, Romania | Iași, Romania |
| Where was Céline Curiol born? | Céline | Paris, France | I'm sorry, but I don't have  | Paris, France | Paris, France | Answer not found in availabl | Paris, France | Paris, France |
| Where was Dimitrios Spanoulis born? | Dimitrios | Athens, Greece | Athens, Greece | Athens, Greece | Athens, Greece | Athens, Greece | Athens, Greece | Athens, Greece |
| Where did María Teresa de Borbón, 15th Countess of | María / Borbón / Chinchón | Madrid, Spain | She died in Vienna, Austria. | Madrid, Spain | Madrid, Spain | Madrid, Spain | Madrid, Spain | Madrid, Spain |
| Where did Marco Acerbi die? | Marco | Milan, Italy | Milan | Milan, Italy | Milan, Italy | Milan, Italy | Milan, Italy | Milan, Italy |
| Where did Joseph Yves Limantour die? | Yves | Paris | Paris, France | Paris | Paris, France | Paris | Paris | Paris |
| Where did Bernardino Zaccagni die? | Bernardino | Rome | Milan, Italy | Rome | Milan, Italy | Milan, Italy | Rome | Rome |
| Where did Antonio Semini die? | Semini | Milan, Italy | He died in Seville. | Milan, Italy | He died in Rome, Italy. | He died in Madrid, Spain. | He died in Rome, Italy. | Milan, Italy |
| Where did Franz Xaver Gabelsberger die? | Franz / Xaver | Vienna, Austria | Vienna, Austria | Vienna | Vienna, Austria | Vienna, Austria | Vienna, Austria | Vienna, Austria |
| What music label is Sea Wolf represented by? | Wolf | Sub Pop | Olmo doesn't have specific i | Matador Records | Matador Records | Sub Pop | Sub Pop | Sub Pop |
| What is the capital of Ilocos Sur? | Ilocos | San Fernando | Bissau | San Fernando | Laoag | Vigan ✓ | Vigan ✓ | Vigan ✓ |
| Where was Officine Stampaggi Industriali founded? | Officine | Milan, Italy | Milan, Italy | Milan, Italy | Milan, Italy | Milan, Italy | Milan, Italy | Milan, Italy |
| when was the last time the dodgers played yankees  | 1977 World Series; World Serie | Answer: 1956 | Answer: 1956 | Answer: 1956 | Answer: 1956 | Answer: 1956 | Answer: 1956 | Answer: 1956 |
| the cuban revolt against spain was led by | Cuba; Military history of Cuba | Answer: Carlos Manuel de Cés | Answer: José Martí ✓ | Answer: Carlos Manuel de Cés | Answer: José Martí and other ✓ | Answer: José Martí and other ✓ | Answer: José Martí ✓ | Answer: Carlos Manuel de Cés |
| who is the original singer of i write sins not tra | I Write Sins Not Tragedies; I  | Answer: Brendon Urie | Answer: The original singer  | Answer: Brendon Urie | Answer: Brendon Urie | Answer: Brendon Urie | Answer: Brendon Urie | Answer: Brendon Urie |
| the cuban revolt against spain was led by | Cuba; Military history of Cuba | Answer: Carlos Manuel de Cés | Answer: José Martí and other ✓ | Answer: Carlos Manuel de Cés | Answer: José Martí and Máxim ✓ | Answer: José Martí and other ✓ | Answer: José Martí and other ✓ | Answer: Carlos Manuel de Cés |
| Who is the father of Eunomia? | Eunomia; Eunomia; Themis | Answer: Themis | Answer: The documents do not | Answer: Themis | Answer: The father of Eunomi ✓ | Answer: The father of Eunomi ✓ | Answer: The father of Eunomi | Answer: Themis |
| when was the last time university of michigan won  | Michigan Wolverines; Michigan  | Answer: 2014 | Answer: 2019 | Answer: 2014 | Answer: 2019 | Answer: 2019 | Answer: 2019 | Answer: 2014 |
| which us ship was captured off the coast of massac | Capture of USS Hancock; Captur | Answer: USS Hancock | Answer: USS Boston (1777) wa | Answer: USS Hancock | Answer: USS Boston (1777) wa | Answer: USS Hancock | Answer: USS Hancock | Answer: USS Hancock |
| In what country is Long Lake? | Long Lake (Lanark County); Lon | Answer: Canada | Answer: Canada | Answer: Canada | Answer: Canada | Answer: Canada | Answer: Canada | Answer: Canada |
| Who founded Toyota Industries? | Toyota | Kiichiro Toyoda | Henry Ford | Kiichiro Toyoda | Kiichiro Toyoda | The question is unclear. If  | Kiichiro Toyoda | Soichiro Toyota |
| Who was The Rest on the Flight into Egypt created  | Rest on the Flight into Egypt | Caravaggio | The creator of The Creator i | Caravaggio | The painting "The Flight int | The painting "The Flight int | Caravaggio | Caravaggio |
| What music label is Brand New Morning represented  | New Morning | Columbia Records | Olmo does not have specific  | Nettwerk Music Group | Olmo does not have specific  | Columbia Records | RCA Records | Columbia Records |
| Which country was Bruce Lee: The Man, The Myth cre | The Man | United States | United States | United States | United States | United States | United States | United States |
| Who founded Académie royale d'architecture? | Académie / royale | King Louis XIV of France | Le Corbusier | King Louis XIV of France | The Académie d'architecture  | The Académie d'Architecture  | King Louis XIV of France | King Louis XIV of France |
| Who owns Stockholm metro? | Stockholm | Stockholm Metro is owned by  | The ownership of "metro" dep | Stockholm Metro is owned by  | Stockholm Metro is owned by  | The ownership of Stockholm M | Stockholm Metro is owned by  | Stockholm Metro is owned by  |
| Who owns Erie Federal Courthouse? | Courthouse | The United States Government | Erie Insurance Group | The United States Government | The United States Government | The Federal Reserve System | The City of Erie, Pennsylvan | The United States Government |
| Where is the headquarter of Motiva Enterprises? | Enterprises | Brentwood, Tennessee, United | Port Arthur, Texas, United S | Brentwood, Tennessee, United | Port Arthur, Texas, United S | Port Arthur, Texas, United S | Port Arthur, Texas, United S | Port Arthur, Texas, United S |
| Which company is WAGR A class produced by? | WAGR / class | English Electric | Apple Inc. | Walkers Limited | Wabash | Electro Motive Division (EMD | Wabtec (formerly GE Transpor | Electro Motive Division (EMD |
| Which country is Orahovica Donja located in? | Donja | Serbia | Croatia | Serbia | Serbia | Serbia | Serbia | Croatia |
| Which country is Kala, Punjab located in? | Kala | India | India and Pakistan ✓ | India | India | India | India | India |
| Where was Takashi Kosugi born? | Kosugi | Tokyo, Japan | The question does not specif | Tokyo, Japan | I'm Olmo, an AI assistant, a | Tokyo, Japan | Tokyo, Japan | Tokyo, Japan |
| Where was Abraham Hondius born? | Abraham | Amsterdam | Amsterdam | Amsterdam | Amsterdam | Amsterdam | Amsterdam | Amsterdam |
| Where was Abdulaziz Abdulrahman born? | Abdulrahman | Abu Dhabi, United Arab Emira | Riyadh, Saudi Arabia | Abu Dhabi, United Arab Emira | Riyadh, Saudi Arabia | Abdulaziz Abdulrahman was bo | Abdulaziz Abdulrahman was bo | He was born in Riyadh, Saudi |
| Where was Amir Reza Khadem born? | Reza | Tehran, Iran | Tehran, Iran | Tehran, Iran | Tehran, Iran | Tehran, Iran | Tehran, Iran | Tehran, Iran |
| Where was Seán Clohessy born? | Seán | Galway, Ireland | The question does not provid | Galway, Ireland | I'm sorry, but I don't have  | Galway, Ireland | Galway, Ireland | Galway, Ireland |
| Where was Kateřina Cachová born? | Kateřina | Prague, Czechoslovakia (now  | The question contains a poss | Prague, Czechoslovakia (now  | Prague, Czechoslovakia (now  | Prague, Austria-Hungary (now | Prague, Czechoslovakia (now  | Prague, Czechoslovakia |
| Where was Alexey Tryoshnikov born? | Alexey | Moscow, Soviet Union | The question does not provid | Moscow, Soviet Union | Moscow, Soviet Union | Moscow, Soviet Union | Moscow, Soviet Union | Moscow, Soviet Union |
| Where was Rezső Wanié born? | Rezső | Budapest, Hungary | I'm sorry, but I don't have  | Budapest, Hungary | Budapest, Hungary | I'm sorry, but I don't have  | Budapest, Hungary | Budapest, Hungary |
| Where did Gaston Cabannes die? | Gaston | Paris | Paris | Paris | Paris | Paris | Paris | Paris |
| Where did János Garay die? | János | Budapest | Answer not found. | Budapest, Hungary | Budapest, Hungary | Madrid | Budapest | Budapest |
| Where did Filippo Silvestri die? | Filippo | Rome | He died in Rome, Italy. | Rome | Rome, Italy | Rome | Rome | Rome |
| Where did František Neumann die? | František | Prague, Czechoslovakia (now  | Bonn, Germany | Prague, Czechoslovakia (now  | Prague, Czechoslovakia (now  | Bonn, Germany | Prague, Czechoslovakia (now  | Prague, Czechoslovakia (now  |
| Where did Orazio Costante Grossoni die? | Orazio | Rome | Milan, Italy ✓ | Rome | He died in Rome, Italy. | Rome | Rome | Rome |
| Where did Fredrik Henrik af Chapman die? | Fredrik | Stockholm | Stockholm, Sweden | Stockholm | Stockholm, Sweden | Stockholm | Stockholm | Stockholm |
| Where did Gaspard de Gueidan die? | Gaspard | Paris | He died in Paris. | He died in Paris. | He died in Paris. | Paris | Paris | Paris |
| What is the capital of Kavango West Region? | Kavango / Region | Rundu | The question contains a typo | Rundu | Windhoek | Windhoek | Windhoek | Rundu |
| Which country was Chronicle of Flaming Years creat | Chronicle | United States | United States | United States | United States | United States | United States | United States |
| Where was Blazin' Squad founded? | Squad | London, England | Seattle, Washington | London, England | Seattle, Washington | Seattle, Washington | Seattle, Washington | Seattle, Washington |
