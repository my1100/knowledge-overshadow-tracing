# Step 0 baseline: gpt-oss-120b on MuSiQue dev pilot

Items 300. Contains 0.500 -> **IN RANGE: MuSiQue stays** (pre-registered range 0.40-0.75).

| group | n | Contains | EM | F1 | no final | median gen tokens |
|---|---|---|---|---|---|---|
| all | 300 | 0.500 | 0.400 | 0.543 | 0 | 80 |
| 2hop | 154 | 0.532 | 0.429 | 0.568 | 0 | 63 |
| 3hop1 | 71 | 0.577 | 0.408 | 0.560 | 0 | 85 |
| 3hop2 | 24 | 0.250 | 0.250 | 0.407 | 0 | 87 |
| 4hop1 | 31 | 0.548 | 0.516 | 0.639 | 0 | 122 |
| 4hop2 | 8 | 0.125 | 0.125 | 0.300 | 0 | 183 |
| 4hop3 | 12 | 0.250 | 0.167 | 0.307 | 0 | 102 |

Prompt tokens: min 1204, median 2504, max 4647.

Wrong by Contains but F1 >= 0.5 (possible scoring misses), first 15:

- Where in florida did Rosalie King die? | gold 'in Northern Florida' | pred 'Ocala, Florida'
- In which country is the province where Serbian and Croatian languages are both official? | gold 'SR Serbia' | pred 'Serbia'
- Adolf Overweg died in what geological area? | gold 'Chad Basin' | pred 'Lake\u202fChad'
- When was countrywide bought by the company that bought FleetBoston Financial? | gold 'July 1, 2008' | pred '2008'
- Who is the child of the male star of the 1921 film Money? | gold 'Anthony Ainley' | pred 'Richard Ainley'
- What county is the Ira C. Allen Mansion located in? | gold 'Monmouth County' | pred 'Rutland County.'
- When do hurricanes occur in the ocean that borders the state where Williamsburg, Main Street Station and another share a track? | gold 'usually in the summer or fall' | pred 'summer or fall'
- The Directory of Public Worship was approved by a parliament whose modern equivalent has been based where since 2004? | gold 'Scottish Parliament Building' | pred 'the Scottish Parliament in Holyrood, Edinburgh.'
- Where does the body of water by the city where Write This Down was formed empty into the Gulf of Mexico? | gold 'the Mississippi River Delta' | pred 'Mississippi River'
- What county shares a border with the other county, that contains the city, that is the birthplace of the performer of Never Gonna Fall in Love Again? | gold 'Cabarrus County' | pred 'Lake County'
- Who did the cast member of Rooster Cogburn play in True Grit? | gold 'U.S. Marshal Rooster Cogburn' | pred 'Rooster\u202fCogburn'
- Who is the spouse of the other president Jenkins Orphanage played for that wasn't Taft? | gold 'Edith Roosevelt' | pred 'Edith Kermit Carow Roosevelt'
- When was the celestial body that transforms nuclear potential energy to other forms of energy discovered to be the center of the solar system? | gold 'as early as the 3rd century BC' | pred '3rd\u202fcentury\u202fBC'
- A country's military branch, the equivalent of which in the US helped the Old West's local police, was unprepared for the invasion of the country that developed the ZH-29. The unprepared country was the only communist country to have an embassy where? | gold "Alfredo Stroessner's Paraguay" | pred 'Paraguay'
- Where is the embassy in the only communist country whose military branch helping the Old West's inadequate local police was unprepared for invasion of the country conquered by the Pact? | gold "Alfredo Stroessner's Paraguay" | pred 'Paraguay'
