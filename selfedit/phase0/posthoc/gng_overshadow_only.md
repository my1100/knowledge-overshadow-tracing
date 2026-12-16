Overshadowed queries: 965 on 218 targets (all draft = partner's answer)

| method | fixed (correct) | 95% CI | still partner's answer | other wrong answer | non-answer |
|---|---|---|---|---|---|
| **— our method —** | | | | | |
| probe: damp top word, always (κ=0.3) | 25% | 22%–29% | 44% | 30% | 1% |
| probe: damp top word, always (κ=0.7) | 21% | 17%–24% | 59% | 21% | 0% |
| probe + 27B agent says distractor → damp top word (κ=0.3) | 19% | 16%–22% | 67% | 14% | 0% |
| probe + 27B agent says distractor → damp top word (κ=0.7) | 16% | 13%–19% | 71% | 13% | 0% |
| probe + 27B agent → damp the whole name containing it (κ=0.3) | 23% | 20%–27% | 66% | 11% | 0% |
| probe + 27B agent → damp the whole name containing it (κ=0.7) | 19% | 16%–22% | 68% | 12% | 0% |
| probe + 27B agent → tell it in words | 3% | 2%–5% | 91% | 5% | 0% |
| **— baselines (no probe) —** | | | | | |
| B1 prompt: ignore other entities | 3% | 2%–5% | 92% | 5% | 0% |
| B2 damp all context (κ=0.3) | 70% | 63%–77% | 6% | 24% | 0% |
| B2 damp all context (κ=0.7) | 46% | 40%–52% | 30% | 24% | 0% |
| B3 damp the other entity's whole name (κ=0.3) | 63% | 57%–70% | 8% | 28% | 0% |
| B3 damp the other entity's whole name (κ=0.7) | 47% | 41%–52% | 25% | 28% | 0% |
| B4 amplify the question (κ=1.43) | 30% | 26%–36% | 38% | 32% | 0% |
| B4 amplify the question (κ=3.0) | 17% | 13%–20% | 12% | 63% | 8% |

## Where the probe's top word sits, and how often damping it (κ=0.3) fixes the answer

| top word in | share of overshadowed queries | 27B says distractor | fixed by damping the word | fixed by damping the whole other entity (κ=0.3) |
|---|---|---|---|---|
| the other (overshadowing) entity | 38% | 92% | 52% | 66% |
| the asked-about entity | 24% | 36% | 9% | 67% |
| other words | 37% | 3% | 9% | 59% |

## By template and by popularity ratio (fixed rate)

| subset | n | probe+agent damp word (0.3) | B3 damp other entity (0.3) | B2 damp context (0.7) |
|---|---|---|---|---|
| template A | 248 | 18% | 58% | 48% |
| template B | 498 | 20% | 68% | 45% |
| template C | 219 | 18% | 58% | 46% |
| log10 ratio < 2.12 | 482 | 18% | 60% | 48% |
| log10 ratio ≥ 2.12 | 483 | 20% | 66% | 44% |

## Examples (probe + 27B agent, κ=0.3)

- top word 'is' (Q), agent relevant: draft 'United Kingdom' → word-damp 'United Kingdom' | entity-damp 'United States'
- top word 'Momo' (R), agent distractor: draft 'Chess' → word-damp 'Momo Wall Blamo plays basketball.' | entity-damp 'Soccer'
- top word 'Coulthard' (P), agent distractor: draft 'Formula One' → word-damp 'football (soccer)' | entity-damp 'football (soccer)'
- top word 'Sea' (P), agent distractor: draft 'Vietnam' → word-damp 'USA' | entity-damp 'USA'
- top word 'Canada' (P), agent distractor: draft 'Canada' → word-damp 'Scotland' | entity-damp 'Scotland'
- top word 'Things' (R), agent distractor: draft 'Science fiction' → word-damp 'Science fiction' | entity-damp 'Rock'
- top word 'Piece' (P), agent distractor: draft 'Eiichiro Oda' → word-damp 'Steven Pressfield' | entity-damp 'Steven Pressfield'
- top word 'River' (R), agent distractor: draft 'Canada' → word-damp 'Canada' | entity-damp 'Canada'
