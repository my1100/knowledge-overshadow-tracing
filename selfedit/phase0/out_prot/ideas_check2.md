# M3-SQ on the 9B's 226 overshadowed dev prompts: where the misses come from

- fixed by M3-SQ: 96
- distractor not among the candidate spans: 29
- hiding the distractor fully does not change the answer: 23
- answer also changes when the subject is hidden (rule blocks edit): 23
- answer text is in the prompt (rule blocks edit): 11
- full removal fixes, graded edit too mild: 11
- full removal fixes, graded edit lands elsewhere: 6
- edit made or not, draft kept; removal also wrong: 3
- edited, lands on another wrong answer; removal also wrong: 24

- case 'hiding does not change the answer': LLR of the distractor span median 0.72 (share > 0: 78%)

# Output probability of the draft's first token (p_star)

- overshadowed (draft wrong): n=226, median 0.49, 25th-75th 0.30-0.71, share with p >= 0.9: 7%, share with p < 0.5: 51%
- right draft (distractor present): n=283, median 0.93, 25th-75th 0.67-0.99, share with p >= 0.9: 53%, share with p < 0.5: 18%
- implied, right draft: n=227, median 0.80, 25th-75th 0.53-0.94, share with p >= 0.9: 34%, share with p < 0.5: 23%
- implied, wrong draft: n=351, median 0.08, 25th-75th 0.05-0.17, share with p >= 0.9: 1%, share with p < 0.5: 91%
- stated, right draft: n=390, median 0.99, 25th-75th 0.97-1.00, share with p >= 0.9: 87%, share with p < 0.5: 2%
- unknown target: n=300, median 0.18, 25th-75th 0.09-0.38, share with p >= 0.9: 1%, share with p < 0.5: 85%

- AUROC, low p_star separates overshadowed from right drafts: 0.811
- AUROC, low p_star separates overshadowed from implied right drafts: 0.724
- overshadowed fixed by M3-SQ: median p_star 0.56; not fixed: 0.44
- upper bound on sampling the right first token at T=1 on overshadowed drafts (1 - p_star): median 0.51
