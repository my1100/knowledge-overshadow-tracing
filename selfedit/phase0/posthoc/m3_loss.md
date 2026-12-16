# M3 losses on dev overshadowed (100)

| outcome | internal subject | gold subject |
|---|---|---|
| FIXED | 35 | 46 |
| independence: draft not top without subject | 15 | 9 |
| LLR <= 0 for every candidate | 14 | 6 |
| no candidate removal changes the answer | 13 | 13 |
| graded edit gives another wrong answer | 10 | 11 |
| graded edit keeps the draft | 8 | 10 |
| stated (text veto) | 5 | 5 |

Changes internal -> gold subject:
- LLR <= 0 for every candidate -> FIXED: 6
- independence: draft not top without subject -> FIXED: 5
- independence: draft not top without subject -> graded edit keeps the draft: 1
- LLR <= 0 for every candidate -> graded edit keeps the draft: 1
- LLR <= 0 for every candidate -> graded edit gives another wrong answer: 1

{'partner among candidates': 96, 'partner is top candidate (c0)': 85}

Subject span exact (R_pos == gold R) by internal outcome:
- FIXED: 14/35 exact
- no candidate removal changes the answer: 9/13 exact
- LLR <= 0 for every candidate: 2/14 exact
- independence: draft not top without subject: 4/15 exact
- graded edit gives another wrong answer: 5/10 exact
- graded edit keeps the draft: 6/8 exact
- stated (text veto): 4/5 exact
