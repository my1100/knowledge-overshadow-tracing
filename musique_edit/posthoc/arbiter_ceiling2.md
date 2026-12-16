## A. Documents the decomposition cites, as an evidence selector

| items | n | mean cited | all supporting cited | cited = supporting exactly | mean supporting recall | mean precision | no citation |
|---|---|---|---|---|---|---|---|
| right | 126 | 1.8 | 37 | 26 | 0.49 | 0.77 | 41 |
| wrong | 128 | 1.8 | 37 | 27 | 0.48 | 0.75 | 38 |
| all | 254 | 1.8 | 74 | 53 | 0.49 | 0.76 | 79 |
| has a final answer | 177 | 1.4 | 56 | 47 | 0.47 | 0.84 | 67 |
| truncated, no final answer | 77 | 2.8 | 18 | 6 | 0.53 | 0.63 | 12 |

items whose citations cover every supporting paragraph: 74 (37 right, 37 wrong); on them the gold-evidence answer (oracle stand-in for 're-read only the cited documents') is right on 34 right and 19 wrong items
for comparison, in-context paragraph judge top-k covers every supporting paragraph: k=3: 92, k=4: 121, k=5: 148, k=8: 199
union of citations and judge top-3 covers every supporting paragraph on 148 items, mean size 3.7

## B. Three answers per item: draft, decomposition, gold-evidence rerun (oracle evidence; shows what agreement between a reasoning route and a clean-context route would buy)

| pattern | right items | wrong items | of the wrong items: evidence answer right | a_dec right |
|---|---|---|---|---|
| a_dec = draft; evidence answer = draft | 57 | 13 | 1 | 4 |
| a_dec = draft; evidence answer differs | 6 | 6 | 4 | 2 |
| a_dec differs; evidence answer = a_dec | 2 | 21 | 17 | 17 |
| a_dec differs; evidence answer = draft | 18 | 12 | 1 | 6 |
| a_dec differs; evidence answer differs from both | 9 | 33 | 24 | 2 |
| no a_dec; evidence answer = draft | 24 | 9 | 0 | 0 |
| no a_dec; evidence answer differs from draft | 10 | 34 | 21 | 0 |

Rules using the oracle-evidence answer e (upper bounds for a pruned-context route):
| rule | broken | fixed | net |
|---|---|---|---|
| always take e | 9 | 68 | +59 |
| take e only when e agrees with a_dec, else draft | 1 | 20 | +19 |
| majority of {draft, a_dec, e}; draft if no two agree | 0 | 17 | +17 |

## C. Does a right answer rest on more paragraphs than a wrong one? (paragraph two-way reliance r and robust z of the draft, out_outlier)

| feature | AUC (right above wrong) | median right | median wrong |
|---|---|---|---|
| largest r | 0.449 | 0.101 | 0.152 |
| second largest r | 0.404 | 0.033 | 0.057 |
| second / largest r | 0.414 | 0.325 | 0.515 |
| number of paragraphs with z >= 2 | 0.527 | 1.000 | 1.000 |
| number with z >= 3.5 | 0.531 | 1.000 | 1.000 |
| participation ratio of positive r | 0.408 | 2.659 | 3.535 |
| sum of positive r | 0.430 | 0.240 | 0.364 |
| r mass on paragraphs holding the draft string / total positive r | 0.533 | 0.385 | 0.326 |
| number of paragraphs holding the draft string | 0.430 | 1.000 | 1.000 |

oracle check of the premise: reliance mass on supporting paragraphs / total positive r: median right 0.54, wrong 0.20; supporting paragraphs with z >= 2: right 0.31, wrong 0.21

## D. Decisive draft-vs-decomposition pairs

### draft RIGHT, a_dec wrong (21)

- [right] Q: In 2009, what series of wins did the team who won the first match in the 1943 Copa del Generalissimo achieve? | gold: continental treble | draft: the continental treble consisting of La Liga, Copa del Rey, and the UE | a_dec: In 2009, Barcelona achieved a sextuple, winning La Liga, Copa del Rey, UEFA Champions League, Supercopa de Esp | evidence-only: The continental treble: La Liga, Copa del Rey, and
- [right] Q: What administrative territorial entity includes the arrondissement that contains the Digne Cathedral? | gold: Alpes-de-Haute-Provence | draft: Alpes-de-Haute-Provence department | a_dec: The région of Provence-Alpes-Côte d'Azur | evidence-only: Alpes-de-Haute-Provence department
- [right] Q: What was an economic effect of the war during which Hayek started working on Abuse of Reason? | gold: much of the European industrial infrastructure had been destroyed | draft: European economic collapse and destruction of industrial infrastructur | a_dec: The collapse of the European economy and destruction of industrial infrastructure were economic effects of the | evidence-only: European economic collapse and destruction of indu
- [right] Q: Where did the author of The Canon of Medicine think Venus was in relation to the sun? | gold: below the Sun | draft: Below the Sun | a_dec: Av | evidence-only: Below the Sun
- [right] Q: Where was the actor who plays Kurt in Daddy's Home 2 educated? | gold: National Institute of Dramatic Art | draft: National Institute of Dramatic Art (NIDA) in Sydney | a_dec: Not found in the provided documents | evidence-only: National Institute of Dramatic Art (NIDA) in Sydne
- [right] Q: What administrative territorial entity does Heinrich Gross's birth place located? | gold: Senica District | draft: Senica District | a_dec: Trnava Region, Slovakia | evidence-only: Senica District
- [right] Q: Where was the first female supreme court justice educated? | gold: Stanford University | draft: Stanford University | a_dec: The documents do not provide information about where the first female Supreme Court justice was educated | evidence-only: Stanford University
- [right] Q: Who did the cast member of Rooster Cogburn play in True Grit? | gold: U.S. Marshal Rooster Cogburn | draft: John Wayne played Rooster Cogburn in True Grit. | a_dec: John Wayne, who played Rooster Cogburn in Rooster Cogburn, played the same character in the 1969 film True Gri | evidence-only: John Wayne played U.S. Marshal Rooster Cogburn in 
- [right] Q: Who is the child of the physicist who who developed an explanation for the photoelectric effect? | gold: Hans Albert Einstein | draft: Lieserl Einstein | a_dec: Evelyn Einstein | evidence-only: Hans Albert Einstein
- [right] Q: What is the three letter abbreviation for the country, which maintains border troops, that claims Bernd Baumgart as a citizen? | gold: GDR | draft: GDR | a_dec: DEU | evidence-only: GDR
- [right] Q: What was Nintendo's limit on games per developer per year on the platform that plays Drac's Night Out? | gold: five | draft: five games per year | a_dec: 5 | evidence-only: five games per year
- [right] Q: What is the symbol of the Saints from the city where the headquarters of the manufacturer of McAfee's Benchmark called? | gold: fleur - de-lis | draft: Fleur-de-lis | a_dec: There is no "Saints" team from the city where the headquarters of the manufacturer of McAfee's Benchmark is lo | evidence-only: fleur-de-lis
- [right] Q: What is the name of the famous bridge in the place of birth of the composer of La fida ninfa? | gold: Rialto Bridge | draft: Rialto Bridge | a_dec: The documents do not provide the name of a famous bridge in the birthplace of the composer of "La fida ninfa"  | evidence-only: Rialto Bridge
- [right] Q: Why did Roncalli leave the city where the creator of The Entombment died? | gold: for the conclave in Rome | draft: To attend the conclave in Rome. | a_dec: The documents do not provide information linking Roncalli's departure from Venice to the death or any event in | evidence-only: To attend the conclave in Rome and become Pope.
- [right] Q: When did Nissan, the Acura Legend maker and the Scion Fuse manufacturer open US assembly plants? | gold: 1981 | draft: 1981 | a_dec: Nissan opened US assembly plants in the late 1980s, while Honda and Toyota began building US plants by the ear | evidence-only: 1981
- [right] Q: When did the maker of Acura Legend, the manufacturer of Scion Fuse and Nissan open US assembly plants? | gold: 1981 | draft: 1981 | a_dec: The makers of Acura Legend (Honda), the manufacturer of Scion Fuse (Toyota), and Nissan all opened US assembly | evidence-only: 1981
- [right] Q: What is the capital of the county that shares a border with the county where Don Werner was born? | gold: Green Bay | draft: Green Bay | a_dec: The documents do not provide enough information to determine the capital of a county that shares a border with | evidence-only: Oshkosh
- [right] Q: Who won the Indy Car Race in the largest populated city of the state where the performer of The Black Saint and the Sinner Lady is from? | gold: Mario Andretti | draft: Mario Andretti | a_dec: The documents do not provide the winner of the IndyCar race in Phoenix | evidence-only: Mario Andretti
- [right] Q: Who won the Indy Car Race in the largest populated city of the state where the performer of Mingus Three is from? | gold: Mario Andretti | draft: Mario Andretti | a_dec: The document does not provide the winner of the IndyCar Race in Phoenix | evidence-only: Mario Andretti
- [right] Q: Who had the lowest batting average in the league where the team with the most games in the series after which the MLB MVP is awarded played? | gold: Bill Bergen | draft: Bill Bergen | a_dec: Rob Deer | evidence-only: Bill Bergen
- [right] Q: Ordering by the size the urban areas in the state where Jacoby Shaddix's band formed in what position is Pathology's city's area? | gold: third-largest | draft: 3rd largest | a_dec: The information is not available in the provided documents | evidence-only: third-largest

### draft wrong, a_dec RIGHT (25)

- [other] Q: What is the mascot of William J. Ripple's university? | gold: Benny Beaver | draft: Beavers | a_dec: Benny Beaver | evidence-only: Benny Beaver
- [other] Q: Why did Roncalli leave the place where Francesco Fontebasso resided when he died? | gold: for the conclave in Rome | draft: He was summoned to the conclave to become Pope. | a_dec: Roncalli left Venice to attend the conclave in Rome after the death of Pope Pius XII in 1958, not because of F | evidence-only: To attend the conclave in Rome after Pius XII's de
- [other] Q: Who gives out the award named after the person who argued that colonies were redundant? | gold: University of Cambridge | draft: The London Mathematical Society | a_dec: The University of Cambridge gives out the Adam Smith Prize, which is named after Adam Smith, the person who ar | evidence-only: The University of Cambridge
- [other] Q: What is the mascot of the institution that owns Memorial Union? | gold: Benny Beaver | draft: Beavers | a_dec: Benny Beaver | evidence-only: Benny Beaver
- [stopped short] Q: When did the person who ended the Archaemenid Empire by conquest in 330 BC die? | gold: 323 BC | draft: Alexander the Great | a_dec: 323 BC | evidence-only: 323 BC
- [other] Q: In Willy Wonka and the Chocolate Factory, who played the character that the band who performs Eight Arms to Hold You is named after? | gold: Julie Dawn Cole | draft: Nina Gordon | a_dec: Julie Dawn Cole | evidence-only: Julie Dawn Cole
- [stopped short] Q: Who is the father of the author of Novum Organum? | gold: Nicholas Bacon | draft: Francis Bacon | a_dec: Sir Nicholas Bacon | evidence-only: Sir Nicholas Bacon
- [stopped short] Q: Where is the province of Aqqala County located? | gold: in the north-east of the country south of the Caspian Sea | draft: Golestan Province, Iran | a_dec: Aqqala County is located in Golestan Province, which is in the north-east of Iran, south of the Caspian Sea | evidence-only: Golestan Province
- [stopped short] Q: Along with the subject of Katy Perry's The One Who Got Away, what notable pop artist started out his career on adult contemporary radio? | gold: Michael Bublé | draft: Josh Groban | a_dec: Michael Bublé | evidence-only: Josh Groban
- [other] Q: How many students attend where Andre Dreiding is employed? | gold: nearly 25,000 | draft: The text does not specify the number of students at the institution wh | a_dec: Nearly 25,000 students attend the University of Zurich where André Dreiding was employed | evidence-only: Nearly 25,000
- [stopped short] Q: Who is played by the director of The Good Shepherd in The Godfather? | gold: Vito Corleone | draft: Robert De Niro | a_dec: Vito Corleone (as a young man) | evidence-only: Vito Corleone
- [other] Q: When was the company that abolished the dual system of government in Bengal established? | gold: 1599 | draft: 1600 | a_dec: 1599 | evidence-only: 1599
- [stopped short] Q: Which artist was featured on smooth jazz stations, along with Kenny G and the performer of Saxophonic? | gold: George Benson | draft: Dave Koz | a_dec: George Benson | evidence-only: Dave Koz
- [stopped short] Q: Where is Amílcar Cabral International Airport? | gold: central Atlantic Ocean | draft: Sal Island, Cabo Verde | a_dec: Amílcar Cabral International Airport is located two kilometers west-southwest of Espargos on Sal Island, which | evidence-only: On Sal Island, Cabo Verde
- [overshadowing by a distractor] Q: Which competition did the performer of Cadore 33 participated? | gold: Eurovision Song Contest 1991 | draft: Melodifestivalen | a_dec: Eurovision Song Contest 1991 | evidence-only: Eurovision Song Contest 1991
- [stopped short] Q: What was the name of the Hero and the Terror star's character in Walker, Texas Ranger? | gold: Cordell Walker | draft: Chuck Norris | a_dec: Cordell Walker | evidence-only: Cordell Walker
- [overshadowing by a distractor] Q: Where do greyhound buses leave from in the city where the performer of We Sweat Blood was formed? | gold: Toronto Coach Terminal | draft: Philadelphia Greyhound Terminal | a_dec: Toronto Coach Terminal, 610 Bay Street, Toronto | evidence-only: Toronto Coach Terminal
- [overshadowing by a distractor] Q: When did the place where the author of Princeps Pastorum died become its own country? | gold: 11 February 1929 | draft: 1945 | a_dec: 11 February 1929 | evidence-only: 1929
- [other] Q: Where does the body of water by the home of the Juicy Lucy empty into the gulf of Mexico? | gold: the Mississippi River Delta | draft: Perdido River | a_dec: The Mississippi River | evidence-only: Mississippi River
- [cannot use the evidence] Q: What was the form of the language that the last name Sylvester comes from, used in the era of the first Holy Roman Emperor, later known as? | gold: Medieval Latin | draft: Classical Latin | a_dec: Medieval Latin | evidence-only: Classical Latin
- [stopped short] Q: Whose spouse wanted to reform the Christian denomination whose religion the general population, of Guam, converted to? | gold: Katharina von Bora | draft: Martin Luther | a_dec: Katharina von Bora | evidence-only: Martin Luther's spouse, Katharina von Bora, wanted
- [overshadowing by a distractor] Q: Where does the river by the city sharing a border with Elizabeth Berg's birthplace empty into the Gulf of Mexico? | gold: the Mississippi River Delta | draft: Colorado River (Texas) | a_dec: Mississippi River Delta | evidence-only: Mississippi River Delta
- [cannot use the evidence] Q: What is the direction of the flow of the river near the city where the designer of Southeast Library died? | gold: rises in northern Minnesota and meanders slowly southwards | draft: Southeast | a_dec: southwards | evidence-only: Southward
- [other] Q: When did the city where Greenwood Laboratory School is located become capitol of the state where the screenwriter of The Poor Boob was born? | gold: 1839 | draft: 1821 | a_dec: 1839 | evidence-only: 1839
- [other] Q: When did the birthplace of the Live and Beyond performer become the capitol of the state Knowles was from? | gold: 1839 | draft: 1837 | a_dec: 1839 | evidence-only: 1839

