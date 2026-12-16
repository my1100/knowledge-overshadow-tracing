# Improved judge gate on the clause outlier rule (OLMo-3.1-32B-Instruct, MuSiQue dev)

Pre-registration: PREREG_MUSIQUE.md, "Improved judge gate on the clause outlier rule". Items 2 (1 right, 1 wrong); without a stage-1 signal (no edit): 0. Clause outlier selection, 64 heads, power. No edit or a rejected edit keeps the stored draft. Numbers only.

Diagnostic: unedited rerun = stored draft on 0/2.

## Results

| arm | prompts edited: right / wrong | wrong: fixed | wrong: changed, still wrong | right: broken | net | mean per-item net (95% CI) | paired vs previous gate (95% CI) | paired vs ungated (95% CI) |
|---|---|---|---|---|---|---|---|---|
| ungated | 0 / 1 | 0 | 1 | 0 | +0 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| paragraph judge (previous), both gated | 0 / 1 | 0 | 1 | 0 | +0 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| hop judge, both gated | 0 / 0 | 0 | 0 | 0 | +0 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| agreement gate | 0 / 0 | 0 | 0 | 0 | +0 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| agreement gate + hop judge | 0 / 0 | 0 | 0 | 0 | +0 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| agreement gate + hop judge + acceptance (primary) | 0 / 0 | 0 | 0 | 0 | +0 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| agreement gate + acceptance | 0 / 0 | 0 | 0 | 0 | +0 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| gold clause gate, both gated | 0 / 0 | 0 | 0 | 0 | +0 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| baseline: decomposition answer where the item gate fires | 0 / 0 | 0 | 0 | 0 | +0 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| previous judge gate (paragraph rule, context judge both gated), draft-kept scoring | 0 / 0 | 0 | 0 | 0 | +0 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |

Primary: edits run 0, rejected by the acceptance check 0 (right items 0, wrong 0).

## The decomposition and the item gate

- a_dec missing: 2; generation hit 256 tokens: 2.
- right items: item gate fires (a_dec disagrees with the draft) 0/1; a_dec right 0/1
- wrong items: item gate fires (a_dec disagrees with the draft) 0/1; a_dec right 0/1
- item gate as a wrong-vs-right signal: AUC 0.500

## Hop-resolved clause judge on the selected clauses (judged needed / n)

| clauses | right items | wrong items |
|---|---|---|
| O (suppress), supporting paragraph | 0 / 0 | 1 / 1 |
| O (suppress), not supporting paragraph | 0 / 0 | 0 / 0 |
| E (amplify), supporting paragraph | 0 / 0 | 0 / 0 |
| E (amplify), not supporting paragraph | 0 / 0 | 0 / 0 |

## Wrong answers fixed by cause label

| arm | confirmed overshadowing (0) | other overshadowing (K5 stands) (0) | stopped short (0) | cannot use the evidence (1) | other (0) | perturbation (0) |
|---|---|---|---|---|---|---|
| ungated | 0 | 0 | 0 | 0 | 0 | 0 |
| paragraph judge (previous), both gated | 0 | 0 | 0 | 0 | 0 | 0 |
| hop judge, both gated | 0 | 0 | 0 | 0 | 0 | 0 |
| agreement gate | 0 | 0 | 0 | 0 | 0 | 0 |
| agreement gate + hop judge | 0 | 0 | 0 | 0 | 0 | 0 |
| agreement gate + hop judge + acceptance (primary) | 0 | 0 | 0 | 0 | 0 | 0 |
| agreement gate + acceptance | 0 | 0 | 0 | 0 | 0 | 0 |
| gold clause gate, both gated | 0 | 0 | 0 | 0 | 0 | 0 |
| baseline: decomposition answer where the item gate fires | 0 | 0 | 0 | 0 | 0 | 0 |
| previous judge gate (paragraph rule, context judge both gated), draft-kept scoring | 0 | 0 | 0 | 0 | 0 | 0 |

## The 5 confirmed overshadowing cases

