# OLMo-3.1-32B-Instruct baseline on the MuSiQue step-0 pilot (300 items, no edits)

Pre-registration: PREREG_MUSIQUE.md, "OLMo-3.1-32B-Instruct baseline". HF bf16 runner (p56), greedy, 64 tokens.

Items 300. Contains 0.373 -> **OUT OF RANGE: report and propose options** (pre-registered range 0.40-0.75).

| group | n | Contains | correct (Contains or inside gold) | EM | F1 | unstable | multi-line | 64 tokens |
|---|---|---|---|---|---|---|---|---|
| all | 300 | 0.373 | 0.467 | 0.263 | 0.413 | 0 | 4 | 7 |
| 2hop | 154 | 0.377 | 0.442 | 0.260 | 0.398 | 0 | 3 | 4 |
| 3hop1 | 71 | 0.451 | 0.521 | 0.268 | 0.440 | 0 | 0 | 0 |
| 3hop2 | 24 | 0.250 | 0.333 | 0.250 | 0.382 | 0 | 0 | 1 |
| 4hop1 | 31 | 0.387 | 0.516 | 0.355 | 0.494 | 0 | 1 | 2 |
| 4hop2 | 8 | 0.375 | 0.625 | 0.250 | 0.397 | 0 | 0 | 0 |
| 4hop3 | 12 | 0.083 | 0.500 | 0.083 | 0.319 | 0 | 0 | 0 |

Prompt tokens: min 1210, median 2536, max 4679.

Drop rule (correct only by the inside-gold clause): 28 dropped; OLMo dev = 272 items; overlap with the gpt-oss dev (281): 264.

## Answer types (OLMo dev)

right 112, distractor-source 46, relevant-source 64, other-wrong 50.

| type | n | near miss (F1 >= 0.5 or shared content word) | answer = an earlier hop's answer | distractor names a question / hop entity |
|---|---|---|---|---|
| distractor-source | 46 | 7 | 0 | 22 |
| relevant-source | 64 | 10 | 29 | - |
| other-wrong | 50 | 17 | 11 | - |

Final-hop families: 202; items in families of 3 or more: 55.

## The three gpt-oss overshadowing-like items

- When did the first mosque open where Federated States of Micronesia Maritime Boundary Trea | gold September 2012 | OLMo: '1914' (wrong)
- When was Lady Godiva's birthplace abolished? | gold 918 | OLMo: 'May 1989' (wrong)
- When did the country using Olivera Marković's native language as one of its official langu | gold 2016 | OLMo: '1992' (wrong)

## distractor-source items (for manual reading)

| hop | question | gold | answer | similar-entity distractor | near miss |
|---|---|---|---|---|---|
| 2hop | What other notable work did the person who illustrated Shrek work on? | Doctor De Soto | The Book of Cats | - | no |
| 2hop | During which era was the company that makes Nirbhay founded? | From the 1950s to the 1970s | Modern era (1992–present) | - | no |
| 2hop | Who is the mayor presiding now where Merrill Elam was born? | Lance Bottoms | Tomás Regalado | - | no |
| 2hop | When does season 4 of the series that The Bag or the Bat is a part of come out? | June 20, 2016 | April 4, 2014 | - | no |
| 2hop | Who was honoured with the highest award a citizen without military experience in | A.P.J. Abdul Kalam | Sarvepalli Radhakrishnan | Bharat Ratna | no |
| 2hop | which professional sports team would you not see play a home game in the arena w | Brooklyn Nets NBA | Everton Tigers | - | no |
| 2hop | What label was responsible for the performer of Live Life Loud? | Fair Trade Services | Hollywood Records | In Real Life (band) | no |
| 2hop | Who gives out the award named after the person who argued that colonies were red | University of Cambridge | The London Mathematical Soci | - | no |
| 2hop | What countries found their economic growth in the period young boys were employe | United Kingdom and Prussia | India | Economic liberalisation in India | no |
| 2hop | When did the first mosque open where Federated States of Micronesia Maritime Bou | September 2012 | 1914 | - | no |
| 2hop | What age did the writer of The Canon of Medicine learn the entire quran? | ten | 10 | Avicenna | no |
| 2hop | Who were the leaders of the opposition of the party that controlled the house of | anti-slavery activists, mode | Dick Gephardt | Party leaders of the United States House | no |
| 2hop | How many refugees emigrated to the participant of Battle of Kentish Knock? | 75,000 to 100,000 | Unknown | - | no |
| 2hop | When was Lady Godiva's birthplace abolished? | 918 | May 1989 | - | no |
| 2hop | What is the name of the experimental satellite that was the forerunner to the co | ATS - 6 (Applications Techno | FedSat | - | no |
| 2hop | What movement was Vibullia Alcia Agrippina's child a proponent for? | Second Sophistic | Bhoodan Movement | Bhoodan movement | no |
| 2hop | Which competition did the performer of Cadore 33 participated? | Eurovision Song Contest 1991 | Melodifestivalen | - | no |
| 3hop1 | How many times did plague occur in the place where Venus with a Mirror's creator | 22 | 6 | - | no |
| 3hop1 | What's the population of the largest state in the region of the U.S. where tradi | 1,335,907 | California | List of U.S. states by Hispanic and Lati | no |
| 3hop1 | Who is the president of the newly declared independent country that is part of t | Francisco Guterres | Xanana Gusmão | - | no |
| 3hop1 | Where did the arguer that the country in control of Estonia before the Germans h | the Politburo | Moscow | Estonia | no |
| 3hop1 | What is the name of the castle in the city where the headquarters of the product | Casa Loma | Marksburg Castle | - | no |
| 3hop1 | When did the place where the author of Princeps Pastorum died become its own cou | 11 February 1929 | 1945 | - | no |
| 3hop1 | When did the RX 350 from the Scion xB manufacturer's luxury division change body | Sales began worldwide in Apr | 2015 | - | no |
| 3hop1 | Who was a prominent figure in the radio division of the network of the version o | Walter Sabo | Jean Philippe Cretton | - | no |
| 3hop1 | What record label does the spouse of Heart Like Mine's performer belong to? | Warner Bros. Records | Sony Universal | Chemical Heart | no |
| 3hop1 | Who is the president of the newly declared independent country that is part of t | Francisco Guterres | Xanana Gusmão | - | no |
| 3hop1 | What is the direction of flow of the body of water by the home of the juicy lucy | rises in northern Minnesota  | South | Mamaroneck River | no |
| 3hop1 | What is the symbol of the Saints from the headquarters location of Ten High's ma | fleur - de-lis | Trapper | Fort Vancouver High School | no |
| 3hop2 | When did Nissan, the Acura Legend maker and the Scion xD manufacturer open US as | 1981 | Early 1980s | Toyota | no |
| 3hop2 | When did the maker of the Acura Legend, the employer of Katsuaki Watanabe, and N | 1981 | Early 1980s | Toyota | no |
| 3hop2 | When did the company that built VTEC, the owner of Scion, and Nissan open US Ass | 1981 | Early 1980s | Toyota | no |
| 3hop2 | When did Nissan along with the company that makes the Comstar wheel and the comp | 1981 | Early 1980s | Toyota | no |
| 3hop2 | Who played the singer of is She Really Going Out With Him in the movie based on  | Lawrence Hilton - Jacobs | Val Kilmer | - | no |
| 4hop1 | What is the capital of the county that shares a border with the county where KRS | Green Bay | Pécs | Baranya County | no |
| 4hop1 | Whose navigator father explored the east coast of the region where Ignacio Espar | Sebastian Cabot | Christopher Columbus | History of the west coast of North Ameri | no |
| 4hop2 | When was Burma's name changed to that of the country on the natural boundary bet | 1235 | 1989 | Myanmar | no |
| 4hop2 | Where is the embassy in the only communist country whose military branch helping | Alfredo Stroessner's Paragua | Warsaw, Poland | Warsaw Pact | no |
| 4hop2 | When was the region that lies to the north of where Israel is located and where  | 1932 | 1930 | - | no |
| 3hop1 | How long are the council terms in the second largest city in the US state focuse | four-year | Four years | - | yes |
| 3hop1 | Who was the British general in the battle named after the birth city of the pers | General Edward Pakenham | Edward Braddock | Battle of the Monongahela | yes |
| 3hop1 | Where do greyhound buses leave from in the city where the performer of We Sweat  | Toronto Coach Terminal | Philadelphia Greyhound Termi | - | yes |
| 3hop1 | Who was the British general in the birthplace of the performer of Here Come the  | General Edward Pakenham | Edward Braddock | - | yes |
| 3hop1 | Where does the body of water by the home of the Juicy Lucy empty into the gulf o | the Mississippi River Delta | Perdido River | Perdido River | yes |
| 4hop1 | Where does the river by the city sharing a border with Elizabeth Berg's birthpla | the Mississippi River Delta | Colorado River (Texas) | Colorado River (Texas) | yes |
| 4hop3 | Ordering by the size the urban areas in the state where Jacoby Shaddix's band fo | third-largest | 3rd largest | - | yes |
