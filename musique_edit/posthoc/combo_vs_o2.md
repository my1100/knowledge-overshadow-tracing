fixed: o2 28, outlier 23, both 10, only o2 18, only outlier 13, union 41
union of all 25 combo arms 41; o2 fixes outside it 16; o2 + all combo 57

by cause (n / o2 fixed / outlier fixed / outlier edits prompt):
  other: 44 / 9 / 8 / 36
  cannot use the evidence: 38 / 4 / 4 / 30
  stopped short: 34 / 7 / 7 / 19
  other overshadowing: 6 / 3 / 1 / 6
  confirmed: 5 / 5 / 3 / 5
  perturbation: 1 / 0 / 0 / 0

by hops (n / o2 / outlier):
  2hop: 70 / 13 / 15
  3hop: 40 / 9 / 5
  4hop: 18 / 6 / 3

option 2 lambda 1, mean alpha per paragraph: other 0.959 (n 2121); sup 0.889 (n 332); wrong 0.809 (n 106)
  wrong-answer paragraph has the lowest mean alpha of 20: 25 of 56
  a supporting paragraph has the lowest: 52 of 128
  mean alpha over region tokens (median over prompts): 0.95

outlier rule: prompts edited 96; with any suppressed clause 72; with any amplified 85; amplify only 24; suppress only 11
  prompts with a wrong-answer paragraph 56; outlier suppresses a clause in one 24; suppresses a clause in a supporting paragraph 42 prompts; amplifies in a supporting paragraph 60 prompts; amplifies in the wrong-answer paragraph 19
  clause counts: {('down', 'sup'): 58, ('up', 'sup'): 98, ('down', 'other'): 43, ('down', 'wrong'): 34, ('up', 'wrong'): 29, ('up', 'other'): 108}

o2-only fixes: what the outlier arm did
- 2hop__20256_74481 [stopped short] gold 'Vito Corleone' base 'Robert De Niro' | outlier: changed, wrong, sel {('down', 'sup'): 1} -> 'Al Pacino' | o2 min para alpha 0.75, wrong-para alpha 0.75 | fixed by any combo arm False
- 2hop__20536_96912 [other overshadowing] gold 'University of Cambridge' base 'The London Mathematical S' | outlier: changed, wrong, sel {('up', 'other'): 9, ('up', 'wrong'): 1, ('down', 'wrong'): 1, ('down', 'other'): 3, ('up', 'sup'): 1} -> 'The Royal Swedish Academy of S' | o2 min para alpha 0.80, wrong-para alpha 0.80 | fixed by any combo arm False
- 2hop__414193_176917 [other] gold 'Dougray Scott' base 'Oliver Hudson' | outlier: no edit, sel {} -> 'Oliver Hudson' | o2 min para alpha 0.80, wrong-para alpha nan | fixed by any combo arm False
- 2hop__53147_7298 [stopped short] gold 'Michael Bublé' base 'Josh Groban' | outlier: no edit, sel {} -> 'Josh Groban' | o2 min para alpha 0.47, wrong-para alpha nan | fixed by any combo arm True
- 2hop__560534_91104 [other] gold 'ATS - 6 (Applications Tec' base 'FedSat' | outlier: no edit, sel {} -> 'FedSat' | o2 min para alpha 0.69, wrong-para alpha 0.91 | fixed by any combo arm False
- 2hop__754682_730690 [other overshadowing] gold 'Second Sophistic' base 'Bhoodan Movement' | outlier: unchanged, sel {('up', 'wrong'): 1, ('down', 'wrong'): 1, ('up', 'sup'): 1} -> 'Bhoodan movement' | o2 min para alpha 0.60, wrong-para alpha 0.60 | fixed by any combo arm True
- 2hop__80546_75184 [cannot use the evidence] gold 'Claudia Wells' base 'Elisabeth Shue' | outlier: changed, wrong, sel {('up', 'sup'): 1} -> 'Cathy Cavadini' | o2 min para alpha 0.79, wrong-para alpha 0.91 | fixed by any combo arm False
- 2hop__827995_159109 [stopped short] gold 'central Atlantic Ocean' base 'Sal Island, Cabo Verde' | outlier: no edit, sel {} -> 'Sal Island, Cabo Verde' | o2 min para alpha 0.77, wrong-para alpha nan | fixed by any combo arm False
- 3hop1__131783_131926_87157 [other] gold 'rises in northern Minneso' base 'North' | outlier: changed, wrong, sel {('down', 'wrong'): 2, ('up', 'other'): 1, ('up', 'sup'): 1} -> 'South' | o2 min para alpha 0.84, wrong-para alpha 0.84 | fixed by any combo arm False
- 3hop1__222497_309482_27537 [other] gold 'for the conclave in Rome' base 'Pope Pius XI died, requir' | outlier: changed, wrong, sel {('up', 'other'): 4, ('down', 'other'): 3, ('up', 'sup'): 1} -> 'His mother was dying.' | o2 min para alpha 0.44, wrong-para alpha nan | fixed by any combo arm False
- 3hop1__401538_132457_47686 [confirmed] gold 'Toronto Coach Terminal' base 'Philadelphia Greyhound Te' | outlier: changed, wrong, sel {('down', 'wrong'): 1, ('up', 'wrong'): 1} -> '1001 Filbert Street' | o2 min para alpha 0.03, wrong-para alpha 0.60 | fixed by any combo arm False
- 3hop1__823336_228453_86925 [confirmed] gold 'fleur - de-lis' base 'Trapper' | outlier: unchanged, sel {('up', 'wrong'): 1, ('up', 'sup'): 1} -> 'The Trapper' | o2 min para alpha 0.34, wrong-para alpha 0.34 | fixed by any combo arm False
- 3hop2__855821_467331_162182 [other] gold 'South Central Coast' base 'Central Highlands' | outlier: changed, wrong, sel {('up', 'sup'): 1} -> 'Southeast' | o2 min para alpha 0.77, wrong-para alpha nan | fixed by any combo arm False
- 3hop2__89854_36497_76291 [cannot use the evidence] gold 'January 2015' base '2010' | outlier: changed, wrong, sel {('down', 'other'): 1, ('up', 'sup'): 1, ('up', 'other'): 4} -> 'November 2016' | o2 min para alpha 0.82, wrong-para alpha nan | fixed by any combo arm False
- 4hop1__105688_17130_70784_79935 [stopped short] gold '1930' base 'The region that lies to t' | outlier: changed, wrong, sel {('down', 'other'): 2, ('up', 'other'): 1} -> 'The question asks for the crea' | o2 min para alpha 0.61, wrong-para alpha nan | fixed by any combo arm False
- 4hop1__31050_725495_49925_349426 [stopped short] gold 'Katharina von Bora' base 'Martin Luther' | outlier: no edit, sel {} -> 'Martin Luther' | o2 min para alpha 0.63, wrong-para alpha nan | fixed by any combo arm False
- 4hop1__567737_141375_458768_33632 [other] gold 'May 4' base 'October 7' | outlier: changed, wrong, sel {('up', 'other'): 2, ('down', 'other'): 2} -> 'July 15' | o2 min para alpha 0.45, wrong-para alpha nan | fixed by any combo arm False
- 4hop3__771862_466199_695123_72134 [other] gold '1839' base '1819' | outlier: no edit, sel {} -> '1819' | o2 min para alpha 0.73, wrong-para alpha nan | fixed by any combo arm False
Counter({'changed, wrong': 10, 'no edit': 6, 'unchanged': 2})

outlier-only fixes: o2's answer
- 2hop__10122_18974 [cannot use the evidence] gold 'Chen Zheng' | o2 changed '王潮 (Wang Shenzhi) and 王審知 (Wang Shenzhi)' | outlier sel {('down', 'sup'): 1}
- 2hop__135652_669373 [stopped short] gold 'Charles University' | o2 changed 'Ernst Mach was a physicist, but the docu' | outlier sel {('down', 'sup'): 1, ('up', 'sup'): 2, ('down', 'other'): 1}
- 2hop__147260_623159 [other] gold 'Yaroslavl Oblast' | o2 changed 'The text does not specify the location o' | outlier sel {('up', 'other'): 2, ('up', 'sup'): 3}
- 2hop__37656_36240 [stopped short] gold 'Genesis 3:15' | o2 changed 'The document that most directly addresse' | outlier sel {('down', 'other'): 6, ('up', 'other'): 2, ('up', 'sup'): 5, ('down', 'sup'): 5}
- 2hop__507722_124896 [stopped short] gold 'Nicholas Bacon' | o2 unchanged 'Francis Bacon' | outlier sel {('down', 'sup'): 2, ('up', 'sup'): 3}
- 2hop__607517_161450 [stopped short] gold 'in the north-east of the ' | o2 changed 'Golestan Province, Iran' | outlier sel {('down', 'wrong'): 1, ('up', 'sup'): 1, ('down', 'sup'): 1}
- 2hop__632870_22402 [other] gold 'nearly 25,000' | o2 changed 'Unclear / Not specified' | outlier sel {('up', 'sup'): 1}
- 2hop__754826_7292 [stopped short] gold 'George Benson' | o2 changed 'Arturo Tappin' | outlier sel {('up', 'sup'): 1, ('down', 'sup'): 1, ('up', 'other'): 1}
- 2hop__8347_8311 [cannot use the evidence] gold '1216' | o2 changed '1066' | outlier sel {('up', 'sup'): 1, ('down', 'sup'): 1}
- 2hop__96410_159054 [other] gold 'the novel of the same nam' | o2 unchanged 'The Bourne Legacy' | outlier sel {('down', 'sup'): 3, ('up', 'sup'): 2}
- 3hop1__248929_160713_77246 [other] gold 'the country of India' | o2 changed 'Islam' | outlier sel {('up', 'other'): 2, ('up', 'sup'): 2}
- 3hop1__749581_443779_52195 [other] gold 'Francisco Guterres' | o2 unchanged 'Xanana Gusmão' | outlier sel {('down', 'wrong'): 1, ('up', 'sup'): 1}
- 4hop2__5206_39078_8987_8974 [other] gold "Alfredo Stroessner's Para" | o2 changed 'Albany, New York (The embassy of the onl' | outlier sel {('up', 'sup'): 1, ('up', 'other'): 2, ('down', 'wrong'): 3, ('down', 'other'): 1}

answers changed of 128 wrong: o2 107, outlier 87
right items (o2 only): broken 82 of 126
