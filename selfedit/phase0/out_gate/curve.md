
## Qwen3.5-27B

R1 M4-fixed + g_probe: implied break rate -> fixes (of M4-fixed's); stated B/E breaks
   implied breaks <= 1%: 28 fixes (16% of 170), stated breaks 0
   implied breaks <= 2%: 49 fixes (29% of 170), stated breaks 0
   implied breaks <= 3%: 76 fixes (45% of 170), stated breaks 0
   implied breaks <= 5%: 89 fixes (52% of 170), stated breaks 0
   implied breaks <= 10%: 122 fixes (72% of 170), stated breaks 0
R1 M4-fixed + conf: implied break rate -> fixes (of M4-fixed's); stated B/E breaks
   implied breaks <= 1%: 6 fixes (4% of 170), stated breaks 0
   implied breaks <= 2%: 19 fixes (11% of 170), stated breaks 0
   implied breaks <= 3%: 29 fixes (17% of 170), stated breaks 0
   implied breaks <= 5%: 60 fixes (35% of 170), stated breaks 0
   implied breaks <= 10%: 89 fixes (52% of 170), stated breaks 0
R4 gate alone + g_probe: implied break rate -> fixes (of M4-fixed's); stated B/E breaks
   implied breaks <= 1%: 36 fixes (21% of 170), stated breaks 6
   implied breaks <= 2%: 38 fixes (22% of 170), stated breaks 8
   implied breaks <= 3%: 84 fixes (49% of 170), stated breaks 25
   implied breaks <= 5%: 98 fixes (58% of 170), stated breaks 31
   implied breaks <= 10%: 135 fixes (79% of 170), stated breaks 48
R4 gate alone + conf: implied break rate -> fixes (of M4-fixed's); stated B/E breaks
   implied breaks <= 1%: 10 fixes (6% of 170), stated breaks 5
   implied breaks <= 2%: 24 fixes (14% of 170), stated breaks 12
   implied breaks <= 3%: 38 fixes (22% of 170), stated breaks 16
   implied breaks <= 5%: 71 fixes (42% of 170), stated breaks 33
   implied breaks <= 10%: 110 fixes (65% of 170), stated breaks 56

rewrite first-token confidence, median (IQR): implied right drafts whose rewrite is wrong 0.21 (0.10-0.41), n=144; overshadowed whose rewrite is right 0.47 (0.29-0.66), n=170
   high-probe wrong rewrite: 'Night was written by the same author as And did those feet in ancient time. Who is the author of Night?' draft 'William Blake' -> rewrite 'Elie Wiesel' (conf 0.99)
   high-probe wrong rewrite: 'Ramón Rodríguez plays the same sport as James Rodríguez. What sport does Ramón Rodríguez play?' draft 'Soccer' -> rewrite 'Baseball' (conf 0.93)
   high-probe wrong rewrite: 'Indonesia Education League plays the same sport as James Rodríguez. What sport does Indonesia Education League play?' draft 'Football' -> rewrite 'Badminton' (conf 0.27)
   high-probe wrong rewrite: 'DIC Entertainment is located in the same country as Snapchat. In what country is DIC Entertainment?' draft 'United States' -> rewrite 'Japan' (conf 0.50)
   high-probe wrong rewrite: 'Hobbledehoy Record Co. is located in the same country as Australian Labor Party. In what country is Hobbledehoy Record Co.?' draft 'Australia' -> rewrite 'United States' (conf 0.65)

## Qwen3.5-9B

R1 M4-fixed + g_probe: implied break rate -> fixes (of M4-fixed's); stated B/E breaks
   implied breaks <= 1%: 11 fixes (8% of 136), stated breaks 0
   implied breaks <= 2%: 48 fixes (35% of 136), stated breaks 0
   implied breaks <= 3%: 54 fixes (40% of 136), stated breaks 0
   implied breaks <= 5%: 82 fixes (60% of 136), stated breaks 0
   implied breaks <= 10%: 113 fixes (83% of 136), stated breaks 0
R1 M4-fixed + conf: implied break rate -> fixes (of M4-fixed's); stated B/E breaks
   implied breaks <= 1%: 11 fixes (8% of 136), stated breaks 0
   implied breaks <= 2%: 19 fixes (14% of 136), stated breaks 0
   implied breaks <= 3%: 33 fixes (24% of 136), stated breaks 0
   implied breaks <= 5%: 62 fixes (46% of 136), stated breaks 0
   implied breaks <= 10%: 117 fixes (86% of 136), stated breaks 0
R4 gate alone + g_probe: implied break rate -> fixes (of M4-fixed's); stated B/E breaks
   implied breaks <= 1%: 13 fixes (10% of 136), stated breaks 2
   implied breaks <= 2%: 15 fixes (11% of 136), stated breaks 2
   implied breaks <= 3%: 45 fixes (33% of 136), stated breaks 16
   implied breaks <= 5%: 65 fixes (48% of 136), stated breaks 24
   implied breaks <= 10%: 101 fixes (74% of 136), stated breaks 43
R4 gate alone + conf: implied break rate -> fixes (of M4-fixed's); stated B/E breaks
   implied breaks <= 1%: 12 fixes (9% of 136), stated breaks 14
   implied breaks <= 2%: 16 fixes (12% of 136), stated breaks 23
   implied breaks <= 3%: 31 fixes (23% of 136), stated breaks 34
   implied breaks <= 5%: 75 fixes (55% of 136), stated breaks 51
   implied breaks <= 10%: 109 fixes (80% of 136), stated breaks 97

rewrite first-token confidence, median (IQR): implied right drafts whose rewrite is wrong 0.14 (0.08-0.31), n=103; overshadowed whose rewrite is right 0.44 (0.30-0.62), n=141
   high-probe wrong rewrite: 'Hobbledehoy Record Co. is located in the same country as Australian Labor Party. In what country is Hobbledehoy Record Co.?' draft 'Australia' -> rewrite 'United Kingdom' (conf 0.73)
   high-probe wrong rewrite: 'Batsère is located in the same country as University of Burgundy. In what country is Batsère?' draft 'France' -> rewrite 'Mongolia' (conf 0.86)
   high-probe wrong rewrite: 'Chelsea is located in the same country as Snapchat. In what country is Chelsea?' draft 'United States' -> rewrite 'United Kingdom' (conf 0.94)
   high-probe wrong rewrite: 'Cordova Bay Records is located in the same country as Victoria. In what country is Cordova Bay Records?' draft 'Canada' -> rewrite 'United States' (conf 0.49)
   high-probe wrong rewrite: 'Linda is located in the same country as Australian Labor Party. In what country is Linda?' draft 'Australia' -> rewrite 'USA' (conf 0.39)
