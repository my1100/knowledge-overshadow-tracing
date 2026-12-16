# Units for 5 items (spaCy 3.8.21, en_core_web_sm 3.8.0)

- Document units per item (titles excluded): min 158, median 199, max 244.
- Words per unit: median 8, p90 14, max 32; units over 20 words: 13 (1.3%).
- Question units per item: {3: 1, 4: 1, 6: 1, 7: 1, 9: 1}.

Examples:

- Q: In what era was | the company known | as the manufacturer | of Agni-V founded?
- Q: When did | the majority party | in the body | which approves members | of the American Cabinet gain control | of the House?
- Q: When did | the party holding | the majority | in the House of Representatives take control | of the determiner | of rules | of the House and Senate?
- Q: When did | the RX 350 | from the Scion xB manufacturer's luxury division change body style?
- Q: Where is | the embassy | in the only communist country | whose military branch helping | the Old West's inadequate local police was unprepared | for invasion | of the country | conquered by | the Pact?

First document of the first item:

- `D1.U0` Holsman Automobile Company
- `D1.U1` The Holsman Automobile Company was an early United States automobile manufacturer in Chicago, Illinois,
- `D1.U2` between 1901 and 1910.
- `D1.U3` Founded by Henry K. Holsman,
- `D1.U4` the company produced a high wheeler automobile.
