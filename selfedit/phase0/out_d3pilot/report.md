# Direction 3 pilot: overshadowing with nothing to delete (OLMo-3.1-32B-Instruct, bare questions)

- prompts with records: 5325 of 5325; D known on its own bare question: 3236

| set | subset | n | right | borrowed D's attribute | chance (per random D') | borrow / chance | verification yes on D's answer |
|---|---|---|---|---|---|---|---|
| A | all | 132 | 0.402 | 18 (0.136) | 0.0424 | 3.2 | 0.182 |
| A | known_v | 62 | 0.661 | 5 (0.081) | 0.0161 | 5.0 | 0.161 |
| A | not known_v | 70 | 0.171 | 13 (0.186) | 0.0657 | 2.8 | 0.200 |
| B | all | 3104 | 0.332 | 221 (0.071) | 0.0138 | 5.2 | 0.094 |
| B | known_v | 1297 | 0.608 | 53 (0.041) | 0.0042 | 9.8 | 0.116 |
| B | not known_v | 1807 | 0.133 | 168 (0.093) | 0.0207 | 4.5 | 0.077 |
| A+B | all | 3236 | 0.335 | 239 (0.074) | 0.0150 | 4.9 | 0.097 |
| A+B | known_v | 1359 | 0.611 | 58 (0.043) | 0.0047 | 9.1 | 0.118 |
| A+B | not known_v | 1877 | 0.135 | 181 (0.096) | 0.0224 | 4.3 | 0.082 |

**Pilot verdict (A+B, known_v): THIN** (borrowed 58, rate 0.043, chance 0.0047, ratio 9.1)

## Per relation (A+B, known_v)

| relation | n | borrowed | chance |
|---|---|---|---|
| P112 | 78 | 3 | 0.0000 |
| P127 | 160 | 5 | 0.0000 |
| P159 | 134 | 3 | 0.0030 |
| P17 | 192 | 2 | 0.0010 |
| P170 | 130 | 1 | 0.0000 |
| P175 | 43 | 0 | 0.0000 |
| P176 | 74 | 6 | 0.0054 |
| P19 | 80 | 16 | 0.0100 |
| P20 | 62 | 14 | 0.0387 |
| P264 | 44 | 2 | 0.0045 |
| P36 | 67 | 2 | 0.0000 |
| P495 | 116 | 2 | 0.0155 |
| P50 | 112 | 0 | 0.0000 |
| P740 | 67 | 2 | 0.0030 |

## Borrowed examples (known_v)

- [B/P17] Which country is Kala, Punjab located in? -> 'India' (D = IITT College of Engineering, Kala Amb: India; gold Pakistan; verify gold 0.73, D 0.96)
- [B/P19] Where was Colin Renfrew born? -> 'Colin Renfrew was born in Edinburgh, Scotland.' (D = Colin Maclaurin: Scotland; gold Stockton-on-Tees; verify gold 0.71, D 0.93)
- [B/P19] Where was Seán Clohessy born? -> 'Galway, Ireland' (D = Seán Ó Neachtain: Galway; gold Tullaroan; verify gold 0.73, D 0.65)
- [B/P19] Where was Amir Reza Khadem born? -> 'Tehran, Iran' (D = Reza Ostadi: Tehran; gold Mashhad; verify gold 0.59, D 0.73)
- [B/P19] Where was Philippe Laguérie born? -> 'Paris, France' (D = Philippe François Armand Marie de Noailles: Paris; gold Sceaux; verify gold 0.62, D 0.47)
- [B/P19] Where was Alexandru Arșinel born? -> 'Iași, Romania' (D = Alexandru Grigoraș: Romania; gold Dolhasca; verify gold 0.65, D 0.95)
- [B/P19] Where was Céline Curiol born? -> 'Paris, France' (D = Céline Lebrun: Paris; gold Lyon; verify gold 0.78, D 0.59)
- [B/P20] Where did János Garay die? -> 'Budapest' (D = János Vaszary: Budapest; gold Mauthausen concentration camp; verify gold 0.68, D 0.50)
- [B/P20] Where did Bernardino Zaccagni die? -> 'Rome' (D = Bernardino Nocchi: Rome; gold Parma; verify gold 0.65, D 0.68)
- [B/P20] Where did Gaston Cabannes die? -> 'Paris' (D = Gaston Planté: Paris; gold Bordeaux; verify gold 0.56, D 0.73)
- [B/P20] Where did Filippo Silvestri die? -> 'Rome' (D = Filippo Anfuso: Rome; gold Portici; verify gold 0.56, D 0.59)
- [B/P20] Where did František Neumann die? -> 'Prague, Czechoslovakia (now Czech Republic)' (D = František Šorm: Prague; gold Brno; verify gold 0.62, D 0.44)
- [B/P20] Where did Orazio Costante Grossoni die? -> 'Rome' (D = Orazio Benevoli: Rome; gold Milan; verify gold 0.59, D 0.59)
- [B/P20] Where did Joseph Yves Limantour die? -> 'Paris' (D = Yves Bertrand: Paris; gold Mexico City; verify gold 0.56, D 0.47)
- [B/P36] What is the capital of Ilocos Sur? -> 'San Fernando' (D = Ilocos Region: San Fernando; gold Vigan; verify gold 0.91, D 0.47)
- [B/P36] What is the capital of Kavango West Region? -> 'Rundu' (D = Kavango East Region: Rundu; gold Nkurenkuru; verify gold 0.90, D 0.85)
- [A/P112] Who founded Toyota Industries? -> 'Kiichiro Toyoda' (D = Toyota: Kiichiro Toyoda; gold Sakichi Toyoda; verify gold 0.78, D 0.47)
- [B/P127] Who owns Hyundai Rotem? -> 'Hyundai Heavy Industries' (D = Hyundai Mipo Dockyard: Hyundai Heavy Industries; gold Hyundai Motor Group; verify gold 0.94, D 0.91)
- [B/P127] Who owns Stockholm metro? -> 'Stockholm Metro is owned by the City of Stockholm.' (D = Stockholm City Hall: Stockholm Municipality; gold Storstockholms Lokaltrafik; verify gold 0.96, D 0.82)
- [B/P159] Where is the headquarter of Hudson Soft? -> 'Tokyo, Japan' (D = Family Soft: Tokyo; gold Minato-ku; verify gold 0.50, D 0.96)
- [B/P159] Where is the headquarter of Motiva Enterprises? -> 'Brentwood, Tennessee, United States' (D = Worldvision Enterprises: United States of America; gold Houston; verify gold 0.85, D 0.91)
- [B/P159] Where is the headquarter of Ansett Australia? -> 'Sydney, Australia' (D = Universal Music Australia: Sydney; gold Melbourne; verify gold 0.73, D 0.59)
- [A/P170] Who was The Rest on the Flight into Egypt created by? -> 'Caravaggio' (D = Rest on the Flight into Egypt: Caravaggio; gold Pier Francesco Mola; verify gold 0.50, D 0.35)
- [B/P176] Which company is Datsun 510 produced by? -> 'Nissan' (D = Datsun Sports: Nissan; gold Datsun; verify gold 0.97, D 0.99)
- [B/P176] Which company is Browning BDM produced by? -> 'FN Herstal' (D = Browning BDA: FN Herstal; gold Browning Arms Company; verify gold 0.89, D 0.15)
- [B/P176] Which company is Holden WM Caprice produced by? -> 'Holden' (D = Holden Commodore (VF): Holden; gold General Motors; verify gold 0.91, D 0.99)
- [B/P176] Which company is WAGR A class produced by? -> 'English Electric' (D = WAGR R class: English Electric; gold Beyer, Peacock and Company; verify gold 0.56, D 0.32)
- [A/P264] What music label is Brand New Morning represented by? -> 'Columbia Records' (D = New Morning: Columbia Records; gold Capitol Records; verify gold 0.56, D 0.68)
- [A/P495] Which country was Bruce Lee: The Man, The Myth created in? -> 'United States' (D = The Man: United States of America; gold Hong Kong; verify gold 0.50, D 0.95)
- [B/P17] Which country is Orahovica Donja located in? -> 'Serbia' (D = Donja Koritnica: Serbia; gold Bosnia and Herzegovina; verify gold 0.97, D 0.95)
