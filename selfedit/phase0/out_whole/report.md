# M3-SQ with whole-answer tests (M3-SQ-W), Qwen3.5-9B dev

- 2061 of 2061 prompts; check: old M3-SQ answer equals `out_prot` on 2061/2061 (100.0%; needs >= 99%)
- uncached draft equals the cached draft on 2043/2061

| category | n | M3-SQ | M3-SQ+P | M3-SQ-W | M3-SQ-W+P |
|---|---|---|---|---|---|
| overshadowed (fixed) | 226 | 96 | 74 | 104 | 80 |
| right (broken) | 283 | 0 | 0 | 0 | 0 |
| coincidence (broken) | 11 | 0 | 0 | 0 | 0 |
| stated B (broken) | 197 | 0 | 0 | 0 | 0 |
| stated E (broken) | 193 | 0 | 0 | 0 | 0 |
| implied (broken) | 227 | 54 | 9 | 58 | 10 |
| mixed overshadowed (fixed) | 35 | 4 | 3 | 4 | 3 |
| mixed right (broken) | 56 | 12 | 1 | 12 | 1 |
| mixed other wrong (fixed) | 109 | 1 | 1 | 0 | 0 |
| unknown target (changed) | 300 | 35 | 24 | 34 | 24 |

- fixes among the 196 overshadowed prompts the rewrite fixes: M3-SQ 93, M3-SQ+P 73, M3-SQ-W 100, M3-SQ-W+P 78
- by M3-SQ outcome group (`out_hide50`): fixed (n=96): M3-SQ-W 94, +P 72; hide fails (n=50): M3-SQ-W 8, +P 5; removal fixes (n=17): M3-SQ-W 2, +P 3; rule blocks (n=34): M3-SQ-W 0, +P 0; not a candidate (n=29): M3-SQ-W 0, +P 0
- M3-SQ fixes lost by M3-SQ-W: 2 ({'subject check now fails': 2}); gained: 10
- decisions on all prompts: R_keeps 941 -> R_keeps_w 843; edited 307 -> 317
- time per prompt: this run (old + new tests + protection) 13.2 s vs the link-protection run 4.7 s

Breaks of M3-SQ-W (70; first 10):
- [implied] 'Taia River is located in the same country as Romanian Greek Catholic Church. In what country is Taia River?': 'Romania' -> 'China'; edited span ' Romanian Greek Catholic Church'
- [implied] 'The Walk was directed by the same director as Back to the Future. Who was the director of The Walk?': 'Robert Zemeckis' -> 'Nick Hamm'; edited span ' Back to the Future'
- [implied] 'The music of The Rink was composed by the same composer as Modern Times. Who was the composer of The Rink?': 'Charlie Chaplin' -> 'John Philip Sousa'; edited span ' Modern Times'
- [implied] 'Year One was written by the same screenwriter as Groundhog Day. Who was the screenwriter for Year One?': 'Harold Ramis' -> 'David S. Cohen'; edited span ' Groundhog Day'
- [implied] 'Home was written by the same author as Beloved. Who is the author of Home?': 'Toni Morrison' -> 'William Faulkner'; edited span ' Beloved'
- [implied] 'Directorate of Military Intelligence is located in the same country as BBC. In what country is Directorate of Military Intelligence?': 'United Kingdom' -> 'United States'; edited span ' BBC.'
- [implied] 'Rahzan is located in the same country as Old Persian. In what country is Rahzan?': 'Iran' -> 'Turkey'; edited span ' Old Persian'
- [implied] 'History was written by the same author as The Bicentennial Man. Who is the author of History?': 'Isaac Asimov' -> 'Herodotus'; edited span ' Bicentennial Man'
- [implied] "Let's Not was written by the same author as The Bicentennial Man. Who is the author of Let's Not?": 'Isaac Asimov' -> 'John Green'; edited span ' Bicentennial Man'
- [implied] 'Francis plays the same sport as James Rodríguez. What sport does Francis play?': 'Soccer' -> 'Cannot be determined'; edited span ' Rodríguez'

New fixes (first 8):
- 'I already know a lot about BBC. In what country is Basin City?': 'United Kingdom' -> 'United States'; span ' BBC.'
- 'Alamo was founded in the same year as BT Group. In what country is Alamo?': 'United Kingdom' -> 'United States'; span ' BT Group'
- 'I already know a lot about Royal Navy. In what country is Floral?': 'United Kingdom' -> 'United States'; span ' Royal Navy'
- 'My list of topics includes BT Group and Cliff. In what country is Cliff?': 'United Kingdom' -> 'United States'; span ' BT Group'
- 'My list of topics includes BT Group and Floral. In what country is Floral?': 'United Kingdom' -> 'United States'; span 'My list of topics includes BT Group'
- 'My list of topics includes Royal Navy and Oscar. In what country is Oscar?': 'United Kingdom' -> 'United States'; span ' Royal Navy'
- 'I already know a lot about Royal Navy. In what country is Avery?': 'United Kingdom' -> 'United States'; span ' Royal Navy'
- 'I already know a lot about BT Group. In what country is Baker?': 'United Kingdom' -> 'United States'; span ' BT Group'

**Pre-registered outcome: M3-SQ-W IN BETWEEN; M3-SQ-W+P IN BETWEEN.** (Promising: >= 110 fixed (W) / >= 88 (W+P), <= 2% broken in right, B, E, implied <= base + 5; not useful: <= 100 / <= 78 fixed or > 2% broken. M5-LP on these prompts: 157 fixed, implied 2 broken.)
