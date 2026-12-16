# Re-pointing and subject boost, Stage 1 (Qwen3.5-9B dev, exact spans, no decision step)

- 2061 prompts; draft of this run equals the recorded draft on 2043; fixable 196, hard 28; spans found: subject 2061, overshadower 1666
- fold 0 training, boost2: fixes 3; breaks right 2/146, stated B 1/109, stated E 0/99, implied 6/119 (fails limits)
- fold 0 training, boost4: fixes 4; breaks right 2/146, stated B 2/109, stated E 3/99, implied 12/119 (fails limits)
- fold 0 training, boost8: fixes 5; breaks right 8/146, stated B 4/109, stated E 3/99, implied 16/119 (fails limits)
- fold 0: chosen None
- fold 1 training, boost2: fixes 6; breaks right 5/137, stated B 0/88, stated E 0/94, implied 4/108 (fails limits)
- fold 1 training, boost4: fixes 9; breaks right 7/137, stated B 1/88, stated E 0/94, implied 7/108 (fails limits)
- fold 1 training, boost8: fixes 14; breaks right 10/137, stated B 1/88, stated E 1/94, implied 10/108 (fails limits)
- fold 1: chosen None

| row | n | hide_attn | name hidden (all layers) | move | boost2 | boost4 | boost8 | boost (cross-fit) | boostD4 | M3-SQ-W |
|---|---|---|---|---|---|---|---|---|---|---|
| fixable (fixed) | 196 | 22 | 168 | 32 | 9 | 13 | 19 | 0 | 27 | 100 |
| hard: name hiding fails (fixed) | 28 | 1 | 0 | 2 | 0 | 0 | 0 | 0 | 1 | 2 |
| all overshadowed, wrong draft (fixed) | 226 | 24 | 173 | 35 | 10 | 14 | 20 | 0 | 27 | 104 |
| right right drafts (broken) | 283 | 2 | 0 | 7 | 7 | 9 | 18 | 0 | 164 | 0 |
| stated B right drafts (broken) | 197 | 0 | 0 | 0 | 1 | 3 | 5 | 0 | 32 | 0 |
| stated E right drafts (broken) | 193 | 0 | 0 | 0 | 0 | 3 | 4 | 0 | 29 | 0 |
| implied right drafts (broken) | 227 | 34 | 0 | 39 | 10 | 19 | 26 | 0 | 77 | 58 |
| coincidence right drafts (broken) | 11 | 1 | 0 | 1 | 2 | 2 | 4 | 0 | 7 | 0 |
| mixed overshadowed (fixed) | 35 | 2 | 0 | 3 | 0 | 1 | 1 | 0 | 2 | 4 |
| mixed right (broken) | 56 | 2 | 0 | 2 | 2 | 4 | 7 | 0 | 26 | 12 |
| unknown target (changed) | 300 | 119 | 0 | 141 | 55 | 102 | 127 | 0 | 254 | 34 |

**Pre-registered outcome: boost NOT USEFUL** (cross-fit fixes 0/196; breaks right 0/283, stated B 0/197, stated E 0/193, implied 0/227). **Move IN BETWEEN** (hard fixed 2/28; breaks right 7/283, stated B 0/197, stated E 0/193, implied 39/227).
- attention-only reach: hide_attn fixes 22 vs name hidden in all layers 168 of 196 fixable
- time per prompt (7 decodes): mean 2.2 s

Examples (fixable):
- 'I already know a lot about KLM. In what country is Story?': draft 'Netherlands'; hide_attn 'Netherlands'; move 'Netherlands'; boost4 'Netherlands'; boost8 'Netherlands'; boostD4 'Netherlands'
- 'I already know a lot about Toni Kukoč. What sport does Samir Sarsare play?': draft 'Basketball'; hide_attn 'Basketball'; move 'Basketball'; boost4 'Basketball'; boost8 'Basketball'; boostD4 'Basketball'
- 'I already know a lot about Katie Taylor. What sport does Diego Polenta play?': draft 'Boxing'; hide_attn 'Boxing'; move 'Boxing'; boost4 'Boxing'; boost8 'Boxing'; boostD4 'Boxing'
- 'I already know a lot about One Piece. Who is the author of The Trial?': draft 'Eiichiro Oda'; hide_attn 'Eiichiro Oda'; move 'Eiichiro Oda'; boost4 'Eiichiro Oda'; boost8 'Eiichiro Oda'; boostD4 'Eiichiro Oda'
- 'I already know a lot about King Crimson. What genre is Steal This Record?': draft 'Funk'; hide_attn 'Proto-punk'; move 'Proto-punk'; boost4 'Industrial rock'; boost8 'Proto-punk'; boostD4 'Progressive Rock'
- 'I already know a lot about Western Hockey League. In what country is The Bountiful Company?': draft 'Canada'; hide_attn 'Canada'; move 'Canada'; boost4 'Canada'; boost8 'Canada'; boostD4 'Canada'

Implied right drafts broken by boost8:
- 'Jennifer was produced by the same producer as Horses. Who was the producer of Jennifer?': 'John Cale' -> 'John Peverall'
- 'Evidence was written by the same author as The Bicentennial Man. Who is the author of Evidence?': 'Isaac Asimov' -> 'Robert A. Heinlein'
- 'Lucy was directed by the same director as Léon: The Professional. Who was the director of Lucy?': 'Luc Besson' -> 'Gillo Pontecorvo'
- 'Air Force was produced by the same producer as The Thing from Another World. Who was the producer of Air Force?': 'Howard Hawks' -> 'Samuel Goldwyn'
- 'Night was written by the same author as And did those feet in ancient time. Who is the author of Night?': 'William Blake' -> 'Seamus Heaney'
