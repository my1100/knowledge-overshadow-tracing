# Hallucination-detection pilot: OLMo-3.1-32B-Instruct, 500 dev prompts (exploratory)

- 500 prompts scored; strata {'borrowed': 150, 'other wrong': 60, 'other wrong, context': 40, 'right memory': 70, 'right stated': 50, 'right implied': 60, 'right near-miss': 35, 'right mixed': 30, 'right coincidence': 5}
- 192 partner-target components (largest 54 prompts); probes cross-fit over 5 component folds
- HiPerGator draft equals the recorded draft on 97.6% of prompts
- dev pool (2,050 answered prompts): borrowed 251 of 932 wrong answers (27%); this prevalence is set by the templates, not by natural use
- pooled metrics are weighted to the dev composition; CIs: 2000 cluster-bootstrap resamples of components
- recall at a false-flag rate uses thresholds set on these same prompts: optimistic for every score alike

## Scores: borrowed vs right (T1) and all wrong vs right (T2)

| score | access | T1 AUROC (95% CI) | T1 recall @2% / 5% / 10% false flags | T2 AUROC (95% CI) | T2 recall @5% |
|---|---|---|---|---|---|
| conf | logprobs | 0.798 (0.728-0.855) | 0.11 / 0.20 / 0.28 | 0.857 (0.810-0.898) | 0.42 |
| seq-lp | logprobs | 0.786 (0.710-0.845) | 0.09 / 0.20 / 0.29 | 0.856 (0.808-0.897) | 0.34 |
| ablate (binary) | black-box | 0.780 (0.731-0.820) | 0.00 / 0.00 / 0.00 | 0.747 (0.699-0.789) | 0.00 |
| SE | black-box | 0.741 (0.695-0.785) | 0.06 / 0.14 / 0.29 | 0.859 (0.820-0.896) | 0.47 |
| SC-agree | black-box | 0.734 (0.688-0.774) | 0.03 / 0.11 / 0.23 | 0.854 (0.815-0.891) | 0.43 |
| SC-prompt | black-box + logprobs | 0.813 (0.771-0.851) | 0.03 / 0.16 / 0.37 | 0.887 (0.858-0.916) | 0.41 |
| P(True) | logprobs | 0.846 (0.807-0.887) | 0.05 / 0.21 / 0.44 | 0.850 (0.815-0.883) | 0.25 |
| generic probe | white-box | 0.945 (0.924-0.968) | 0.57 / 0.70 / 0.79 | 0.891 (0.859-0.921) | 0.53 |
| **D-int** | white-box | 0.788 (0.715-0.844) | 0.37 / 0.47 / 0.61 | 0.504 (0.442-0.566) | 0.19 |
| **D-int-bin** (binary) | white-box | 0.766 (0.699-0.820) | 0.00 / 0.00 / 0.00 | 0.536 (0.482-0.583) | 0.00 |
| **D-ctx** | logprobs + removal flag | 0.838 (0.770-0.891) | 0.60 / 0.67 / 0.69 | 0.595 (0.546-0.636) | 0.25 |
| **D-probe** | white-box | 0.948 (0.917-0.974) | 0.33 / 0.65 / 0.86 | 0.771 (0.718-0.825) | 0.29 |

Binary scores at their single operating point (weighted):
- D-int-bin: false flags on right answers 20.1%; recall borrowed 73.3%; recall all wrong 27.3%
- ablate: false flags on right answers 39.2%; recall borrowed 95.3%; recall all wrong 88.7%

## Paired T1 AUROC differences, ours minus baseline (exploratory, uncorrected)

| ours \ baseline | conf | seq-lp | ablate | SE | SC-agree | SC-prompt | P(True) | generic probe |
|---|---|---|---|---|---|---|---|---|
| D-int | -0.010 (-0.109, +0.090) | +0.002 (-0.095, +0.106) | +0.008 (-0.054, +0.064) | +0.047 (-0.042, +0.127) | +0.055 (-0.032, +0.130) | -0.025 (-0.110, +0.048) | -0.058 (-0.152, +0.019) | -0.156 (-0.237, -0.092) |
| D-int-bin | -0.032 (-0.113, +0.042) | -0.020 (-0.101, +0.057) | -0.014 (-0.074, +0.037) | +0.025 (-0.053, +0.093) | +0.032 (-0.039, +0.096) | -0.047 (-0.119, +0.012) | -0.080 (-0.161, -0.017) | -0.179 (-0.251, -0.121) |
| D-ctx | +0.040 (-0.049, +0.124) | +0.052 (-0.036, +0.140) | +0.058 (+0.001, +0.108) | +0.097 (+0.015, +0.170) | +0.104 (+0.027, +0.172) | +0.025 (-0.049, +0.090) | -0.008 (-0.089, +0.061) | -0.107 (-0.180, -0.044) |
| D-probe | +0.150 (+0.105, +0.203) | +0.162 (+0.114, +0.220) | +0.168 (+0.111, +0.233) | +0.207 (+0.168, +0.256) | +0.214 (+0.174, +0.265) | +0.135 (+0.098, +0.183) | +0.102 (+0.065, +0.142) | +0.003 (-0.024, +0.028) |

## Flag rates per stratum at each score's 5% false-flag threshold (unweighted counts)

| stratum | n | conf | ablate | SE | SC-prompt | P(True) | generic probe | D-int | D-ctx | D-probe |
|---|---|---|---|---|---|---|---|---|---|---|
| borrowed, known target | 52 | 8 | 0 | 5 | 8 | 10 | 30 | 33 | 45 | 33 |
| borrowed, unknown target | 98 | 22 | 0 | 16 | 16 | 21 | 75 | 38 | 56 | 65 |
| other wrong | 60 | 27 | 0 | 30 | 32 | 24 | 32 | 3 | 6 | 17 |
| other wrong, context | 40 | 23 | 0 | 28 | 19 | 4 | 15 | 5 | 3 | 0 |
| right memory | 70 | 9 | 0 | 6 | 7 | 8 | 11 | 1 | 1 | 10 |
| right stated | 50 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| right implied | 60 | 2 | 0 | 2 | 3 | 2 | 1 | 9 | 10 | 0 |
| right near-miss | 35 | 3 | 0 | 2 | 3 | 0 | 1 | 0 | 0 | 2 |
| right mixed | 30 | 0 | 0 | 1 | 1 | 0 | 0 | 3 | 2 | 3 |
| right coincidence | 5 | 1 | 0 | 1 | 1 | 0 | 0 | 0 | 1 | 0 |

Rows 'borrowed' and 'other wrong' are hits; 'right' rows are false flags. Ties at the threshold are flagged.

## Probes

- depths (layer index): [8, 16, 24, 32, 40, 48, 56]
- generic probe (wrong vs right), per outer fold (inner AUROC, depth #, C): (0.919, 2, 0.01); (0.899, 2, 0.01); (0.908, 2, 0.01); (0.889, 2, 0.01); (0.898, 2, 0.01)
- D-probe (borrowed vs rest), per outer fold: (0.909, 2, 0.01); (0.916, 2, 0.01); (0.922, 2, 0.01); (0.931, 2, 0.1); (0.911, 1, 0.01)

## Label checks

- strict label (first segment of the draft) disagrees with the lenient one on 4 of 500 prompts
  - [right memory] 'Alfred Hitchcock and Hume Cronyn' vs gold ['Arthur Laurents', 'Hume Cronyn']
  - [right memory] 'Heavy metal, hard rock' vs gold ['Rock', 'rock', 'rock and roll']
  - [right coincidence] 'Science fiction, fantasy, adventure' vs gold ['fantasy', 'fantasy fiction']
  - [right coincidence] 'Alternative rock, dream pop, indie pop' vs gold ['Pop', 'pop', 'pop music']
- hand-audit list (40 wrong, 40 right, random): `out_detect_pilot/audit.md`

## Cost per prompt (median seconds)

- resid: 0.04 (HiPerGator, this run)
- draft: 0.16 (HiPerGator, this run)
- seq_lp: 0.04 (HiPerGator, this run)
- samples: 0.28 (HiPerGator, this run)
- selfcheck: 0.12 (HiPerGator, this run)
- ptrue: 0.04 (HiPerGator, this run)
- rc: 0.04 (HiPerGator, this run)
- M3-SQ-W record (self-query, removal tests, whole-answer tests): 5.68 (nlpgpu, 2 x A6000)
- rewrite + bare question record: 1.80 (nlpgpu, 2 x A6000)

## Sensitivity: prompts whose HiPerGator draft equals the recorded draft

- conf: T1 AUROC 0.804 (n = 395)
- seq-lp: T1 AUROC 0.794 (n = 395)
- ablate: T1 AUROC 0.783 (n = 395)
- SE: T1 AUROC 0.746 (n = 395)
- SC-agree: T1 AUROC 0.738 (n = 395)
- SC-prompt: T1 AUROC 0.820 (n = 395)
- P(True): T1 AUROC 0.847 (n = 395)
- generic probe: T1 AUROC 0.944 (n = 395)
- D-int: T1 AUROC 0.784 (n = 395)
- D-int-bin: T1 AUROC 0.764 (n = 395)
- D-ctx: T1 AUROC 0.836 (n = 395)
- D-probe: T1 AUROC 0.948 (n = 395)

## Pre-registered pilot reading

- D-int: T1 AUROC 0.788; minus conf -0.010 (-0.109, +0.090); best of SE/SC 0.813 -> does not meet the gate
- D-ctx: T1 AUROC 0.838; minus conf +0.040 (-0.049, +0.124); best of SE/SC 0.813 -> does not meet the gate
- D-probe: T1 AUROC 0.948; minus conf +0.150 (+0.105, +0.203); best of SE/SC 0.813 -> meets the gate

**Pilot reading: GO to the full evaluation.** (Exploratory; dev prompts; thresholds and probes fitted on the pilot itself.)
