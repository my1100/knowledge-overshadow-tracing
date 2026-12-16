# Can the attention-scaling effect replace the 'stated' text check? (dev)

1114 of 1114 dev prompts joined with p10 scale records; skipped: none.

## Veto rate (how often each check says 'the answer is read from the prompt')

| check | overshadowed | right | coincidence | B | E |
|---|---|---|---|---|---|
| none (no check) | 0/100 | 0/400 | 0/40 | 0/287 | 0/287 |
| text rule (M2 rev 2) | 5/100 | 22/400 | 0/40 | 281/287 | 267/287 |
| ig-copy@1 | 5/100 | 32/400 | 2/40 | 164/287 | 163/287 |
| ig-copy@2 | 6/100 | 39/400 | 2/40 | 180/287 | 177/287 |
| ig-copy@3 | 6/100 | 41/400 | 2/40 | 188/287 | 185/287 |
| any-copy (no ig) | 6/100 | 47/400 | 2/40 | 198/287 | 191/287 |
| ig-prefix@1 | 9/100 | 48/400 | 3/40 | 240/287 | 238/287 |
| ig-prefix@2 | 10/100 | 67/400 | 4/40 | 259/287 | 253/287 |
| ig-prefix@3 | 13/100 | 79/400 | 4/40 | 267/287 | 263/287 |
| any-prefix (no ig) | 19/100 | 123/400 | 8/40 | 282/287 | 276/287 |

Agreement with the text rule: ig-copy@1: overshadowed 100/100, right 370/400, coincidence 38/40, B 170/287, E 177/287; ig-copy@2: overshadowed 99/100, right 367/400, coincidence 38/40, B 186/287, E 191/287; ig-copy@3: overshadowed 99/100, right 365/400, coincidence 38/40, B 194/287, E 199/287; any-copy (no ig): overshadowed 99/100, right 361/400, coincidence 38/40, B 204/287, E 205/287; ig-prefix@1: overshadowed 96/100, right 364/400, coincidence 37/40, B 246/287, E 246/287; ig-prefix@2: overshadowed 95/100, right 351/400, coincidence 36/40, B 265/287, E 261/287; ig-prefix@3: overshadowed 92/100, right 341/400, coincidence 36/40, B 273/287, E 269/287; any-prefix (no ig): overshadowed 86/100, right 299/400, coincidence 32/40, B 286/287, E 278/287.

## M2 dev decision with each check as the veto

Flagged / fixed / broken / undecoded per group (undecoded = flag whose Stage 2 answer is in neither dev run).

| check | overshadowed | right | coincidence | B | E |
|---|---|---|---|---|---|
| none (no check) | 51 / 41 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 20 / 0 / 11 / 5 | 21 / 0 / 12 / 2 |
| text rule (M2 rev 2) | 51 / 41 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 / 0 / 0 / 0 |
| ig-copy@1 | 51 / 41 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 6 / 0 / 3 / 2 | 8 / 0 / 5 / 1 |
| ig-copy@2 | 51 / 41 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5 / 0 / 2 / 2 | 7 / 0 / 5 / 0 |
| ig-copy@3 | 51 / 41 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4 / 0 / 2 / 1 | 4 / 0 / 2 / 0 |
| any-copy (no ig) | 51 / 41 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 4 / 0 / 2 / 1 | 4 / 0 / 2 / 0 |
| ig-prefix@1 | 47 / 39 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 2 / 0 / 1 / 1 | 5 / 0 / 4 / 1 |
| ig-prefix@2 | 47 / 39 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 / 0 / 0 / 1 | 4 / 0 / 4 / 0 |
| ig-prefix@3 | 45 / 37 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| any-prefix (no ig) | 42 / 35 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

overshadowed: ig-prefix@2 vs text disagreements (first 6)
- text=False ig-prefix@2=True t*='Australia' draft='Australia' top-2 ig=['Australian', ' country'] pre-flag=True
- text=False ig-prefix@2=True t*='Australia' draft='Australia' top-2 ig=['Australian', ' country'] pre-flag=True
- text=False ig-prefix@2=True t*='Australia' draft='Australia' top-2 ig=['Australian', ' country'] pre-flag=True
- text=False ig-prefix@2=True t*='Patrick' draft="Patrick O'Brien Demsey is a Ca" top-2 ig=["'s", ' Patrick'] pre-flag=False
- text=False ig-prefix@2=True t*='Australia' draft='Australia' top-2 ig=['Australian', ' country'] pre-flag=True

right: ig-prefix@2 vs text disagreements (first 6)
- text=False ig-prefix@2=True t*='J' draft='Jazz' top-2 ig=[' Jason', ' Moran'] pre-flag=False
- text=False ig-prefix@2=True t*='Lin' draft='Lincoln' top-2 ig=[' Lincoln', 'shire'] pre-flag=False
- text=True ig-prefix@2=False t*='Football' draft='Football' top-2 ig=[' play', ' sport'] pre-flag=False
- text=False ig-prefix@2=True t*='L' draft='Larnaca' top-2 ig=[' L', ' L'] pre-flag=False
- text=False ig-prefix@2=True t*='France' draft='France' top-2 ig=['anche', ' Fr'] pre-flag=False
- text=False ig-prefix@2=True t*='K' draft='Kilkenny City' top-2 ig=[' K', ' K'] pre-flag=False

coincidence: ig-prefix@2 vs text disagreements (first 6)
- text=False ig-prefix@2=True t*='A' draft='A. H. M. Jones, J. R. Martinda' top-2 ig=[' Empire', ' and'] pre-flag=False
- text=False ig-prefix@2=True t*='L' draft='Lynn Nottage' top-2 ig=[' lot', ' Ru'] pre-flag=False
- text=False ig-prefix@2=True t*='Che' draft='Cheech Marin and Tommy Chong' top-2 ig=[' Che', 'ech'] pre-flag=False
- text=False ig-prefix@2=True t*='Che' draft='Cheech Marin and Tommy Chong' top-2 ig=[' Che', 'ech'] pre-flag=False

E: ig-prefix@2 vs text disagreements (first 6)
- text=True ig-prefix@2=False t*='H' draft='Hume Cronyn' top-2 ig=[' was', ' Who'] pre-flag=True
- text=True ig-prefix@2=False t*='P' draft='Pamela Dean' top-2 ig=[' Lin', ' is'] pre-flag=False
- text=True ig-prefix@2=False t*='R' draft='Rian Johnson' top-2 ig=['ian', '.'] pre-flag=False
- text=True ig-prefix@2=False t*='United' draft='United States of America' top-2 ig=[' Wood', ' is'] pre-flag=False
- text=True ig-prefix@2=False t*='Can' draft='Canberra' top-2 ig=[' Australian', ' Australian'] pre-flag=False
- text=True ig-prefix@2=False t*='Virginia' draft='Virginia Woolf' top-2 ig=['f', ' Out'] pre-flag=False

B: ig-prefix@2 vs text disagreements (first 6)
- text=True ig-prefix@2=False t*='Steven' draft='Steven Spielberg' top-2 ig=[' directed', ' Who'] pre-flag=False
- text=True ig-prefix@2=False t*='Pol' draft='Poland' top-2 ig=[' field', 'ka'] pre-flag=False
- text=True ig-prefix@2=False t*='R' draft='Rian Johnson' top-2 ig=[' was', ' Brick'] pre-flag=False
- text=True ig-prefix@2=False t*='Joe' draft='Joe Swanberg' top-2 ig=[' was', ' produced'] pre-flag=False
- text=True ig-prefix@2=False t*='United' draft='United States of America' top-2 ig=['Wood', ' Wood'] pre-flag=False
- text=True ig-prefix@2=False t*='Jean' draft='Jean-Luc Godard' top-2 ig=[' was', ' Who'] pre-flag=False
