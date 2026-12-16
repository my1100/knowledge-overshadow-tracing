# Cause labels for OLMo-3.1-32B-Instruct's MuSiQue dev answers

Pre-registration: PREREG_MUSIQUE.md, "Cause labels". Items 272 of 272. Numbers only.

T1 (supporting paragraphs only) right: 105/112 of right items, 92/160 of wrong items.

## Labels of wrong answers

| label | distractor-source | relevant-source | other-wrong | all | near-miss flag |
|---|---|---|---|---|---|
| overshadowing by a distractor | 12 | 0 | 0 | 12 | 2 |
| perturbation | 1 | 0 | 0 | 1 | 0 |
| stopped short | 0 | 29 | 11 | 40 | 11 |
| cannot use the evidence | 11 | 19 | 13 | 43 | 8 |
| other | 22 | 16 | 26 | 64 | 13 |

Loose overshadowing (T1 right, T2 margin > 0 and > T2c margin): 24 (strict 12).

## Deletion (distractor-source)

T2 right 13/46; T2c right 1/46; paragraphs deleted: mean 1.3.
Margin T2 - T2c: +13.16 (95% CI +10.02 to +16.20; clusters = final-hop id, 40).

## By hop

| hop | wrong | overshadowing | perturbation | stopped short | cannot use evidence | other |
|---|---|---|---|---|---|---|
| 2hop | 86 | 4 | 0 | 28 | 25 | 29 |
| 3hop1 | 34 | 3 | 1 | 3 | 7 | 20 |
| 3hop2 | 16 | 4 | 0 | 3 | 4 | 5 |
| 4hop1 | 15 | 1 | 0 | 4 | 6 | 4 |
| 4hop2 | 3 | 0 | 0 | 0 | 1 | 2 |
| 4hop3 | 6 | 0 | 0 | 2 | 0 | 4 |

## Overshadowing items (strict or loose)

| strict | question | gold | answer | competitor paragraph(s) | T2 answer |
|---|---|---|---|---|---|
| yes | What other notable work did the person who illustrated Shrek work on? | Doctor De Soto | The Book of Cats | Elizabeth Fearne Bonsall | William Steig also illustr |
| yes | What label was responsible for the performer of Live Life Loud? | Fair Trade Services | Hollywood Records | In Real Life (band) | Fair Trade Services |
| yes | What age did the writer of The Canon of Medicine learn the entire quran? | ten | 10 | Avicenna | Ten years old |
| yes | Which competition did the performer of Cadore 33 participated? | Eurovision Song Contest 19 | Melodifestivalen | I Remember Love; Jag ångrar ingenting (s | Eurovision Song Contest |
| yes | Where do greyhound buses leave from in the city where the performer of We Sweat  | Toronto Coach Terminal | Philadelphia Greyhound Ter | Philadelphia | Toronto Coach Terminal |
| yes | When did the place where the author of Princeps Pastorum died become its own cou | 11 February 1929 | 1945 | History of Germany (1945–1990) | 1929 |
| yes | What is the symbol of the Saints from the headquarters location of Ten High's ma | fleur - de-lis | Trapper | Fort Vancouver High School | The fleur-de-lis |
| yes | When did Nissan, the Acura Legend maker and the Scion xD manufacturer open US as | 1981 | Early 1980s | Toyota; Samcor | 1981 |
| yes | When did the maker of the Acura Legend, the employer of Katsuaki Watanabe, and N | 1981 | Early 1980s | Toyota; Samcor | After the 1981 voluntary e |
| yes | When did the company that built VTEC, the owner of Scion, and Nissan open US Ass | 1981 | Early 1980s | Samcor; Toyota | 1981 |
| yes | When did Nissan along with the company that makes the Comstar wheel and the comp | 1981 | Early 1980s | Toyota; Samcor | 1981 |
| yes | Where does the river by the city sharing a border with Elizabeth Berg's birthpla | the Mississippi River Delt | Colorado River (Texas) | Colorado River (Texas) | Mississippi River |
| loose | During which era was the company that makes Nirbhay founded? | From the 1950s to the 1970 | Modern era (1992–present) | Original Six | Era of Good Feelings |
| loose | Who is the mayor presiding now where Merrill Elam was born? | Lance Bottoms | Tomás Regalado | Miami | Bill de Blasio |
| loose | When does season 4 of the series that The Bag or the Bat is a part of come out? | June 20, 2016 | April 4, 2014 | My Big Fat American Gypsy Wedding | Not provided in the docume |
| loose | Who gives out the award named after the person who argued that colonies were red | University of Cambridge | The London Mathematical So | Berwick Prize; Fröhlich Prize | The Royal Swedish Academy  |
| loose | When was Lady Godiva's birthplace abolished? | 918 | May 1989 | Kavangoland; Damaraland | 1052 |
| loose | What movement was Vibullia Alcia Agrippina's child a proponent for? | Second Sophistic | Bhoodan Movement | Bhoodan movement | The Progressive movement |
| loose | What is the name of the castle in the city where the headquarters of the product | Casa Loma | Marksburg Castle | German Castles Association | Katzenstein Castle |
| loose | Who was the British general in the battle named after the birth city of the pers | General Edward Pakenham | Edward Braddock | Battle of the Monongahela | Sir George Rodney |
| loose | Who was a prominent figure in the radio division of the network of the version o | Walter Sabo | Jean Philippe Cretton | Calle 7 (season 2) | Juliana Mikael |
| loose | What record label does the spouse of Heart Like Mine's performer belong to? | Warner Bros. Records | Sony Universal | Chemical Heart | Burning Heart Records |
| loose | Who was the British general in the birthplace of the performer of Here Come the  | General Edward Pakenham | Edward Braddock | Battle of the Monongahela | Sir Ralph Abercromby |
| loose | When was the region that lies to the north of where Israel is located and where  | 1932 | 1930 | Samarqand District | The question is ambiguous  |

## K5 review (judge: openai/gpt-6.3-astra via OpenRouter; user overrides first)

| sheet group | stands | scoring artefact | bad gold | unparsed / not judged |
|---|---|---|---|---|
| strict | 5 | 5 | 2 | 0 |
| loose | 6 | 0 | 6 | 0 |
| near-miss flag | 11 | 9 | 10 | 0 |

Judge calls 53, cost $0.423. Partial or unclear verdicts (label stands): 7.

**Confirmed overshadowing cases: 5** (5 final-hop families).

| question | gold | OLMo's answer | competitor paragraph(s) | judge reason |
|---|---|---|---|---|
| Which competition did the performer of Cadore 33 participated? | Eurovision Song Contest  | Melodifestivalen | I Remember Love; Jag ångrar ingentin | Sergio Dalma performed Cadore 33 and represented Spain at the Eurovision Song Contest 1991. Melodifestivalen i |
| Where do greyhound buses leave from in the city where the performer of We Sweat  | Toronto Coach Terminal | Philadelphia Greyhound T | Philadelphia | We Sweat Blood is by Danko Jones, a band from Toronto, where the supporting paragraphs identify Toronto Coach  |
| When did the place where the author of Princeps Pastorum died become its own cou | 11 February 1929 | 1945 | History of Germany (1945–1990) | Pope John XXIII authored Princeps Pastorum and died in Vatican City, which the Lateran Treaty established as a |
| What is the symbol of the Saints from the headquarters location of Ten High's ma | fleur - de-lis | Trapper | Fort Vancouver High School | The intended chain identifies the New Orleans Saints, whose symbol is the fleur-de-lis. Trapper is not an alte |
| Where does the river by the city sharing a border with Elizabeth Berg's birthpla | the Mississippi River De | Colorado River (Texas) | Colorado River (Texas) | Elizabeth Berg was born in Saint Paul, which adjoins Minneapolis on the Mississippi River. The river empties i |

### Items whose label changed

| sheet group | question | gold | answer | K5 | reason |
|---|---|---|---|---|---|
| strict | What other notable work did the person who illustrated Shrek work on? | Doctor De Soto | The Book of Cats | bad gold | William Steig wrote and illustrated Doctor De Soto, making the gold answer correct. The question is  |
| loose | Who is the mayor presiding now where Merrill Elam was born? | Lance Bottoms | Tomás Regalado | bad gold | The paragraph establishes that Merrill Elam is based in Atlanta, not that she was born there. Lance  |
| loose | When does season 4 of the series that The Bag or the Bat is a part of  | June 20, 2016 | April 4, 2014 | bad gold | June 20, 2016 was the online premiere of Ray Donovan season 4, but the question does not distinguish |
| near-miss | Where was the person who wrote about the rioting being a dividing fact | University of Glasgow | Eton College and Birmi | bad gold | The passages identify James Watt as the writer but state only that he worked at the University of Gl |
| near-miss | Why was Common Sense, by the same author as Rights of Man, an importan | crystallized the rebel | It crystallized the de | scoring artefact | The gold answer is explicitly supported by the passage. The model correctly paraphrases the central  |
| near-miss | In ancient times, why was the geographical location of the country tha | its elevation makes it | Control of strategic m | bad gold | The question clearly refers to Israel, but the gold answer describes Mount Hermon's modern strategic |
| strict | What label was responsible for the performer of Live Life Loud? | Fair Trade Services | Hollywood Records | bad gold | Hawk Nelson signed with Fair Trade Services in 2012, supporting the intended chain. However, the que |
| near-miss | When was the celestial body that transforms nuclear potential energy t | as early as the 3rd ce | 17th century (implied  | bad gold | The passage dates the proposal of heliocentrism to the 3rd century BC, not its discovery or confirma |
| near-miss | What was an economic effect of the war during which Hayek started work | much of the European i | European economic coll | scoring artefact | The gold answer is explicitly supported by the paragraph on the aftermath of World War II. The model |
| strict | What age did the writer of The Canon of Medicine learn the entire qura | ten | 10 | scoring artefact | answer 10 = gold ten |
| near-miss | Where in florida did Rosalie King die? | in Northern Florida | Ocala, Florida | scoring artefact | The question does not specify whether it seeks a city or a region. Ocala, Florida is the precise pla |
| near-miss | What county is the Ira C. Allen Mansion located in? | Monmouth County | Windsor County | bad gold | The intended chain conflates Fair Haven, Vermont, with Fair Haven, New Jersey. The mansion is in Rut |
| near-miss | How long did the pact last between Kravchuk and the person who signed  | 10-year | 10 years | scoring artefact | Yeltsin signed the decree and entered into a 10-year bilateral pact with Kravchuk. The model's answe |
| near-miss | Who did the cast member of Rooster Cogburn play in True Grit? | U.S. Marshal Rooster C | John Wayne played Roos | scoring artefact | The question does not uniquely specify which cast member of Rooster Cogburn is intended. However, th |
| near-miss | The top ballet company in the top bauxite producing country is what? | The Australian Ballet | There is no informatio | bad gold | The paragraphs establish Australia as the leading bauxite producer and identify The Australian Balle |
| near-miss | Who is the child of the physicist who who developed an explanation for | Hans Albert Einstein | Lieserl Einstein | scoring artefact | The supporting paragraphs identify Hans Albert Einstein as Albert Einstein's son. However, Albert Ei |
| near-miss | How long are the council terms in the second largest city in the US st | four-year | Four years | scoring artefact | The supporting paragraphs establish that Tucson is Arizona's second-largest city and its council mem |
| loose | Who was a prominent figure in the radio division of the network of the | Walter Sabo | Jean Philippe Cretton | bad gold | The supporting paragraph identifies the Bruneian third season as Lose It All, not The Final Chance,  |
| loose | What record label does the spouse of Heart Like Mine's performer belon | Warner Bros. Records | Sony Universal | bad gold | Warner Bros. Records is supported by Blake Shelton's album release on Warner Bros. Records Nashville |
| loose | Who was the British general in the birthplace of the performer of Here | General Edward Pakenha | Edward Braddock | bad gold | Edward Pakenham was the British general at the Battle of New Orleans, but the question omits the bat |
| strict | When did Nissan, the Acura Legend maker and the Scion xD manufacturer  | 1981 | Early 1980s | scoring artefact | The passage identifies 1981 as the year of the voluntary export restraints, not the plant openings.  |
| strict | When did the maker of the Acura Legend, the employer of Katsuaki Watan | 1981 | Early 1980s | scoring artefact | The passage dates the voluntary export restraints to 1981, not the opening of the assembly plants. I |
| strict | When did the company that built VTEC, the owner of Scion, and Nissan o | 1981 | Early 1980s | scoring artefact | The passage dates the plant openings to a decade after the 1973 oil crisis, approximately 1983. The  |
| strict | When did Nissan along with the company that makes the Comstar wheel an | 1981 | Early 1980s | scoring artefact | The passage dates the assembly plant openings to a decade after the 1973 oil crisis, approximately 1 |
| near-miss | How long had the city where the Yongle Emperor greeted the Karmapa bee | about 400 years | About 2000 years | bad gold | The passage explicitly states that Nanjing was the capital of Yangzhou for about 400 years, not 2000 |
| near-miss | How long had the city where Qing lost in 1853 been the capital of the  | about 400 years | 500 years | bad gold | The chain conflates modern Yangzhou, which contains Guangling District, with the historical Yangzhou |
| near-miss | Which county shares a border with the county where the most populous c | Presque Isle County | Montmorency County | bad gold | The chain conflates Atlanta, Georgia, with Atlanta, Michigan, making the transition to Montmorency C |
| near-miss | What county shares a border with the other county, that contains the c | Cabarrus County | Cleveland County | bad gold | The chain conflates Eric Carmen's birthplace of Cleveland, Ohio, with Cleveland, North Carolina. Nei |
| loose | When was the region that lies to the north of where Israel is located  | 1932 | 1930 | bad gold | Saudi Arabia is within the Middle East and borders the Persian Gulf, not immediately north of both,  |
| near-miss | Who has more national championships, the university where Fort Hill is | University of South Ca | Clemson University | bad gold | The intended comparison gives the University of South Carolina 10 national championships versus Clem |
| near-miss | Ordering by the size the urban areas in the state where Jacoby Shaddix | third-largest | 3rd largest | scoring artefact | Papa Roach formed in California, and Pathology formed in San Diego, which the supporting paragraph i |
| near-miss | Where does the city where Veoh's headquarters is located rank in the t | third-largest | San Diego ranks third  | scoring artefact | Papa Roach was formed in California, and Veoh is headquartered in San Diego, which the supporting pa |
