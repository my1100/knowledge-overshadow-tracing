edited prompts: 307; fixes 105, breaks 67 (54 implied), wrong->wrong 132
- fixes: draft p median 0.53 (25th-75th 0.32-0.73); edited p median 0.41 (25th-75th 0.24-0.55); edited minus draft median -0.14 (25th-75th -0.31-0.00)
- breaks: draft p median 0.65 (25th-75th 0.41-0.87); edited p median 0.15 (25th-75th 0.08-0.24); edited minus draft median -0.48 (25th-75th -0.66--0.18)
- wrong->wrong: draft p median 0.28 (25th-75th 0.13-0.52); edited p median 0.13 (25th-75th 0.06-0.21); edited minus draft median -0.09 (25th-75th -0.34--0.00)
- AUROC fixes vs breaks, edited p: 0.809; fixes vs all bad edits: 0.838
- AUROC fixes vs breaks, edited minus draft p: 0.755; fixes vs all bad edits: 0.598
- AUROC fixes vs breaks, draft p (low): 0.605; fixes vs all bad edits: 0.404
- keep edit only if edited p - draft p >= 0.0: fixes kept 28/105, breaks kept 6/67, wrong->wrong kept 28/132
- keep edit only if edited p - draft p >= 0.1: fixes kept 21/105, breaks kept 3/67, wrong->wrong kept 9/132
- keep edit only if edited p - draft p >= 0.2: fixes kept 16/105, breaks kept 2/67, wrong->wrong kept 5/132
