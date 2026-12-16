# Clause outlier rule on the right items (OLMo-3.1-32B-Instruct, MuSiQue dev)

Pre-registration: PREREG_MUSIQUE.md, "Clause outlier rule on the right items". Right items run 124 of 126 (no clause units: 2hop__734057_88628, 4hop3__387712_132409_223216_35031). Plain = baseline on 120. All arms at 64 heads. Numbers only.

Selection on right items: prompts with an O clause 59, with an E clause 63; O clauses 118 (in a supporting paragraph 69%), E clauses 225 (supporting 48%).

## Right items

| arm | prompts edited | broken | changed, still right | unchanged | margin change (95% CI) |
|---|---|---|---|---|---|
| power | 70 / 124 | 49 | 19 | 56 | +2.37 (+1.28 to +3.62) |
| additive | 70 / 124 | 35 | 16 | 73 | +0.46 (+0.18 to +0.78) |
| suppress only | 59 / 124 | 33 | 10 | 81 | +0.26 (-0.02 to +0.60) |

Diagnostic (not pre-registered): on the 120 right items whose unedited rerun = baseline, broken: power 45; additive 32; suppress only 31. Unedited rerun already wrong on 3 right items.

## With the stored wrong-item results

| arm | wrong: fixed (of 128) | right: broken (of 124) | net | mean per-item net (95% CI) |
|---|---|---|---|---|
| power | 23 | 49 | -26 | -0.103 (-0.167 to -0.039) |
| additive | 22 | 35 | -13 | -0.052 (-0.113 to +0.008) |
| suppress only | 14 | 33 | -19 | -0.075 (-0.131 to -0.024) |

## Breaks under power: what was edited

Broken prompts 49: with O only 5, E only 7, both 37. Broken by suppress only (O part alone): 31.

- 'In what part of the country is Minudasht County?': 'North-east of Iran, south of t' -> 'Golestan Province, Iran' (O 2, E 6)
- "Where was the actor who plays Kurt in Daddy's Home 2 educated?": 'National Institute of Dramatic' -> 'Western Australian Academy of Performing' (O 1, E 6)
- 'What is the position of the first Viceroy of the British Empire in India?': 'Governor-General of India' -> 'Political head of the India Office; poli' (O 5, E 4)
- 'What is the three letter abbreviation for the country, which maintains border tr': 'GDR' -> 'DDR' (O 2, E 3)
- "What were the Genesis's advantages over the platform of Xexys?": '16-bit architecture, larger ga' -> 'Larger game library, more mature titles,' (O 4, E 7)
- 'Who is the owner of the record label of the guitarist who performed on the Top G': 'Warner Music Group' -> 'CBS (Columbia Broadcasting System)' (O 3, E 5)
- 'Why did Roncalli leave the city where the creator of The Entombment died?': 'To attend the conclave in Rome' -> 'To attend the conclave following Pope Pi' (O 0, E 1)
- 'What is the capital of the county that shares a border with the county where Don': 'Green Bay' -> 'Pécs' (O 1, E 3)
- 'Who won the Indy Car Race in the largest populated city of the state where the p': 'Mario Andretti' -> 'Denny Hamlin' (O 1, E 1)
- 'what is the largest city the country that is a natural boundary between the coun': 'Yangon' -> 'Bangkok' (O 1, E 0)
- 'In which county is the city of KABG located?': 'Santa Barbara County' -> 'Los Alamos County' (O 5, E 4)
- 'What was the population of the founder of New Amsterdam before influx of Hugueno': '2 million' -> 'ca. 50,000' (O 1, E 1)
- 'What administrative territorial entity includes the arrondissement that contains': 'Alpes-de-Haute-Provence depart' -> 'Nord "département" and Hauts-de-France "' (O 1, E 1)
- 'What Islamic denomination was the author of The Canon of Medicine thought to be ': 'Sunni Hanafi' -> 'Twelver Shia (according to Twelver Shia ' (O 0, E 1)
- 'How long did the pact last between Kravchuk and the person who signed the decree': '10 years' -> '5 years' (O 3, E 13)
