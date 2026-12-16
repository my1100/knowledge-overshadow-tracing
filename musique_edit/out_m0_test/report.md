# Step 0 baseline: gpt-oss-120b on MuSiQue dev pilot

Items 1000. Contains 0.580 -> **descriptive (1000 items)** (pre-registered range 0.40-0.75).

| group | n | Contains | EM | F1 | no final | median gen tokens |
|---|---|---|---|---|---|---|
| all | 1000 | 0.580 | 0.483 | 0.627 | 1 | 76 |
| 2hop | 519 | 0.605 | 0.505 | 0.652 | 1 | 61 |
| 3hop1 | 235 | 0.621 | 0.468 | 0.640 | 0 | 85 |
| 3hop2 | 79 | 0.354 | 0.342 | 0.486 | 0 | 87 |
| 4hop1 | 102 | 0.667 | 0.598 | 0.695 | 0 | 96 |
| 4hop2 | 26 | 0.346 | 0.346 | 0.459 | 0 | 105 |
| 4hop3 | 39 | 0.385 | 0.359 | 0.434 | 0 | 117 |

Prompt tokens: min 1213, median 2477, max 4705.

Wrong by Contains but F1 >= 0.5 (possible scoring misses), first 15:

- What record label does the performer of Emotional Rain belong to? | gold 'Attic Records' | pred 'A&M Records'
- What is the record label for the band which performed Pythons? | gold 'Kanine Records' | pred 'Sire Records'
- Where is Chris Meffert's birth place in the state of Florida? | gold 'in Northern Florida' | pred 'Ocala, Florida'
- What record label did the performer of The Place and the Time belong to? | gold 'Columbia Records' | pred 'Sundazed Records'
- Where is Sean Hampton's birth place in the state of Florida? | gold 'in Northern Florida' | pred 'Ocala, Florida'
- What is the mouth of the river which serves as the mouth of the Bumping River? | gold 'Yakima River' | pred 'Naches River'
- In what region of Florida is WMOP located? | gold 'in Northern Florida' | pred 'North Florida.'
- In which county is the city to which KKVU is licensed to broadcast? | gold 'Berrien County' | pred 'Ravalli County.'
- What administrative territorial entity includes the place that KTRP is licensed to broadcast to? | gold 'Canyon County' | pred 'Idaho'
- Where does the body of water by the city home to the Juicy Lucy and the Ohio River meet? | gold 'at the city of Cairo, Illinois' | pred 'Cairo, Illinois.'
- Who is the owner of the record label that the performer of Days of Our Lives is on? | gold 'Warner Music Group' | pred 'Universal Music Group'
- Where does the river by the city where the Southeast Library designer died and the Ohio River meet? | gold 'at the city of Cairo, Illinois' | pred 'Cairo, Illinois.'
- When was the organization that manufactured BAe 146 abolished? | gold '30 November 1999' | pred '1999'
- How long are the city council terms in the city that is in the same county as Eric Marcus Municipal Airport? | gold 'four-year' | pred 'Four years'
- Who was the sibling of Nannina de' Medici? | gold "Giuliano de' Medici" | pred "Lorenzo de' Medici"
