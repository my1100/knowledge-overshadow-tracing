## E. Where does a wrong draft come from, and would judge-based pruning remove that paragraph?

- draft string in no paragraph (sentence, refusal, or composed): 36
- only in supporting paragraphs: 36
- only in non-supporting paragraphs: 31
- in both supporting and non-supporting: 25

wrong drafts found only in non-supporting paragraphs: 31. Best judge rank of such a paragraph: top-1: 4, top-2: 8, top-3: 16, top-5: 22, top-8: 28, top-10: 28; judge >= 0.5: 10, >= 0.1: 26
of these 31, evidence-only rerun right: 20; with the source paragraph outside judge top-5: 9, outside top-5 AND all supporting inside top-5: 4

## F. Evidence-only rerun (gold supporting paragraphs, text deletion) by cause

| cause | n | evidence-only right |
|---|---|---|
| other | 44 | 44 |
| cannot use the evidence | 38 | 0 |
| stopped short | 34 | 12 |
| overshadowing (confirmed or K5 stands) | 11 | 11 |
| perturbation | 1 | 1 |
| right items | 126 | 115 |

## G. Shape of the pairs an arbiter would score

- decomposition answer: differs from draft on 95; decisive pairs 25 (alternative right) + 21 (draft right); alternative longer than 8 words: 5 + 12; median share of the alternative's words that also occur in the question: 0.00 / 0.29; draft longer than 8 words: 1 + 1
- ungated power edit answer: differs from draft on 143; decisive pairs 22 (alternative right) + 46 (draft right); alternative longer than 8 words: 3 + 12; median share of the alternative's words that also occur in the question: 0.00 / 0.00; draft longer than 8 words: 4 + 7
- drafts longer than 8 words: right 19, wrong 12
- gold vs wrong draft pairs: 128; gold answer string present in a supporting paragraph: 127
