# Overshadower self-editing on MuSiQue with gpt-oss-120b: pre-registration

Written before any model output on this data exists. Each step is added here before it runs.

## Goal (user, 2026-12-10)

- Version A: give the model a prompt, its own output, and numbers from its own forward pass and internals. It finds
  and deletes or edits any overshadower text, the prompt is rerun, and we check whether answers improve.
- Version B: the same, plus a list of overshadower and overshadowee tokens found by attention scaling. The model may
  also rearrange or rewrite the prompt.
- Model: openai/gpt-oss-120b (MXFP4, transformers, eager attention). Benchmark: MuSiQue answerable, dev split,
  full 20-paragraph context, CC BY 4.0.

## Data

`data_dl/musique_ans_v1.0_dev.jsonl`, sha256 `15fa6379...abf3b`. The Google Drive original was over its download
quota on 2026-12-10; the file was taken from the HF mirrors dgslibisey/MuSiQue and bdsaglam/musique, which are
byte-identical. 2,417 items; 2,401 have 20 paragraphs (16 have 17-19); 2-4 supporting paragraphs each.

## Step 0: baseline pilot (no edits)

- Items: 300 drawn with seed 0, stratified by hop type in proportion (`pilot_ids.json`). The other 2,117 are
  untouched and reserved for the A/B runs and their confirmation.
- Prompt: the 20 paragraphs in the dataset's order as "Document i: <title>\n<text>", then the question, with the
  instruction to reply with only the answer as a short phrase. Harmony chat template, reasoning effort **low**,
  system date fixed at 2026-12-10.
- Decoding: greedy, at most 2,048 new tokens. The answer is the text of the `final` channel. No final channel
  (budget run out) counts as wrong and is reported separately.
- Scoring against answer + aliases, SQuAD normalisation: EM, token F1, and **Contains** (a gold string occurs in the
  prediction as whole words). Contains is the primary metric.
- Decision rule (fixed now): Contains accuracy between 40% and 75% means MuSiQue has a usable balance of right and
  wrong items and stays the benchmark. Outside that range, report to the user and propose NoLiMa or longer contexts
  (e.g. paragraphs added from other items) before any A/B work.
- Also reported: accuracy by hop type, final-channel failure rate, reasoning length, prompt length.

### Step 0 result (2026-12-10, job 54977343, `out_m0/report.md`)

- **IN RANGE: MuSiQue stays.** Contains 0.547 (164/300 right, 136 wrong). EM 0.427, F1 0.580.
- No item ran out of tokens. Median generation was 80 tokens. The run took 15 minutes on one B200, with a peak of
  85 GiB (MXFP4 active).
- Bug fix, scoring only: gpt-oss writes U+202F (narrow no-break space) and U+2011 (non-breaking hyphen). The first
  scoring did not normalise these, which gave 0.500 (`out_m0/report_prefix.md`). The normaliser now applies NFKC and
  maps dashes to "-". The metric and the rule are unchanged.
- Bug fix 2, scoring only, found by an independent re-score: the normaliser deleted punctuation, so gold "K-League"
  became "kleague" and missed "K League 2". Punctuation now becomes a space. This took Contains from 0.537 to
  0.547 (3 items). After it, m0 and the independent scorer agree on all 300.
- Result check (2026-12-10):
  - pilot ids are 300 unique dev ids, with hop types in proportion;
  - the gold answers match the dataset;
  - every output ends in `<|return|>` with exactly one final channel, and independent extraction agrees on all 300.
  - Contains leniency: 1 of 164 right answers names two people for a one-person gold ("Nicole and Natalie
    Albino" for "Natalie Albino"). The rest are a single answer.
  - Not checked: run-to-run determinism under batching (the planned RERUN arm measures it).
- Label-noise note (not a rule change): in 19 of the 136 wrong items, the prediction is a shorter part of a verbose
  gold (e.g. gold "U.S. Marshal Rooster Cogburn", prediction "Rooster Cogburn"). Some of these are right answers.
  The scoring of the A/B steps is open for the user (see the A/B section).

## Steps 1-3: Versions A and B (DRAFT, 2026-12-10, nothing run)

Step 0 is in range. User decisions of 2026-12-10 are applied below, marked *(user 2026-12-10)*. The section is
frozen after the dev smoke test and band choice (see Order).

### Questions

- Q1. Does self-editing with its own internals (A) or with internals plus the attention-scaling list (B) raise
  accuracy on rerun over the original answer?
- Q2. Do the numbers matter? A must beat the same editing session without numbers (T), and B must beat A.
- Q3. What does it cost on items the model already got right? (Edits on them, breaks.)

### Items

- Dev = the 300 step-0 pilot items minus the 19 dropped by the rule below, so 281. They already have baseline
  answers. All design choices and smoke tests use dev only (prompt wording, band, parsing).
- Test = 1,000 items drawn with seed 1 from the 2,117 reserved, stratified by hop type. Run once, after the design
  is frozen. The baseline is run first, then the drop rule applies, so the analysed test set is somewhat under
  1,000 (about 940 at the dev rate).
- **Drop rule** *(user 2026-12-10)*: an item whose baseline answer fails Contains, but whose normalised answer occurs
  as whole words inside the gold or an alias, is treated as correct. It is dropped from every pool and every arm
  before any editing. (On dev: 19 items, e.g. "Rooster Cogburn" for gold "U.S. Marshal Rooster Cogburn".)
- Reserve = the remaining 1,117. Untouched; kept for a confirmation run on a final method.
- The baseline answer for test items comes from the step-0 runner and settings (greedy, low reasoning, same prompt).

### Units: clauses and phrases *(user 2026-12-10)*

- Units are a flat partition of the prompt text, with no overlaps. Every token belongs to exactly one unit.
- Documents:
  - split into sentences, then at `, ; : ( )` (as in `p42_ideas4.py`) and at spaced dashes;
  - a piece longer than 12 words is split again at clause boundaries from a dependency parse (heads of relative,
    adverbial, complement and coordinated clauses);
  - parts shorter than 3 words are merged into their neighbour.
  - On 50 dev items the punctuation step alone gives about 200 units per item (median 5 words; 10% over 15 words).
- The question: split into phrases from the same parse (noun phrases with their modifiers, prepositional phrases,
  the wh-word with its verb). It is usually one unit after punctuation splitting.
- Parser: spaCy `en_core_web_sm`, with versions pinned, in a separate CPU-only conda env (`musique-prep`), so the
  selfedit env is not touched. It is not installed yet; it is installed at the dev smoke step. Units are computed once
  and stored per item, so every arm sees the same units.
- Ids: `D{doc}.U{k}` for documents and `Q.U{k}` for the question. They are shown inline to the editor as
  `[D3.U7] text`.
- Edits act on whole units in every arm (T, A, B), so the arms differ only in what the editor is shown and allowed.

### The editor

- The editor is gpt-oss-120b itself (self-editing) *(user 2026-12-10)*, in a fresh conversation. Reasoning effort
  is medium, greedy, at most 4,096 new tokens.
- It is given:
  - the original prompt with unit ids,
  - its own original reasoning (analysis channel) and final answer,
  - the arm's extra material (below),
  - a definition of knowledge overshadowing in two sentences.
- Its instruction: decide whether some text in the prompt overshadows the information needed to answer. If so,
  return edits. It may also return no edits.
- It must return JSON: `{"overshadowing": true|false, "edits": [...], "reason": "<one sentence>"}`. Invalid JSON gets
  one retry with the parse error; after that, no edits.
- The editor never sees the gold answer, the supporting-paragraph labels, or any score.

### Allowed edits per arm

| op | meaning | T, A | B |
|---|---|---|---|
| `delete` D-unit | remove a document unit | yes | yes |
| `replace` D-unit, text | rewrite a document unit | yes | yes |
| `move_doc` d, position | reorder documents | no | yes |
| `question_first` | also state the question before the documents | no | yes |
| `delete` Q-unit | remove an overshadower phrase from the question | no | yes |
| `fix_question` text | grammar repair of the question after a Q-unit deletion | no | yes |

- Question edits (B only) *(user 2026-12-10)*: the model may rarely rewrite the question, after deleting
  overshadower text, strictly only to keep it grammatical. Enforced as follows:
  - `fix_question` is accepted only if the same edit set deletes at least one Q-unit.
  - The content words of the fixed question must equal those of the original minus the deleted Q-units. Content
    words are all words outside a fixed function-word list (articles, prepositions, pronouns, auxiliaries,
    conjunctions, wh-words), compared after normalisation. Only function words, punctuation and word order may
    change. Anything else is rejected, as a no-op, and counted.
  - A Q-unit deletion without a valid `fix_question` is applied as is.
  - Reported: the share of B edit sets that touch the question ("rarely" is checked, not enforced), every accepted
    question edit listed in full, and B rescored with question edits reverted as a sensitivity check.
- In T and A the question is never edited.
- Leakage guard: a `replace` that brings in a capitalised word or number absent from the whole original prompt is
  rejected (treated as no-op) and counted. This stops the editor from writing its own answer into the documents.

### Arms (all on the same items)

| arm | editor sees | purpose |
|---|---|---|
| BASE | no editor; original answer | reference |
| RERUN | no editor; same prompt rerun | floor for run-to-run change (batching can alter greedy output) |
| SR | prompt + own answer, "reconsider and answer again", no edits, medium reasoning | compute-matched control without editing |
| T | prompt + own output, no numbers | does editing alone help |
| **A** | T + internals report | Version A |
| **B** | A + attention-scaling list; extra ops | Version B |
| ORACLE | delete all non-supporting paragraphs (gold) | ceiling for deletion |
| RAND | delete as many random document units as A deleted on that item, matched in total words | is A's choice better than chance |

Rerun after an edit: the edited prompt, same template, greedy, low reasoning, in a new conversation. If the editor
says no overshadowing (or every edit is rejected), the item keeps its original answer.

### Internals report (A and B)

Computed in one teacher-forced pass over prompt + original output, with hooks. Rendered as text of at most about
1,500 tokens, with one line explaining each number.

1. Model card: 36 layers, alternating 128-token sliding-window and full attention, 64 heads, 128 experts / 4 active.
2. Answer confidence: for each final-answer token, its probability and the top-5 alternatives with probabilities.
3. Attention from the answer: mean over heads of the attention that the final-answer tokens give each document.
   - Computed over the 18 full-attention layers in three bands (layers 1-11, 13-23, 25-35), normalised over document
     tokens (sink and template excluded).
   - The top 10 units by the same measure, plus each question unit's share.
4. Logit lens: at the position that predicts the first answer token, the rank and probability of that token and of
   the strongest competitor after each full-attention layer (final norm + unembedding).

### Attention-scaling list (B only)

- Score: the change in teacher-forced log-probability of the original final-answer tokens when the post-softmax
  attention to a unit's tokens is multiplied by a factor. No renormalisation (the convention of `halluc_eval.py`).
  - Applied in every layer of one depth band, from all later positions.
- Overshadower candidates: the 5 units (clauses or phrases) whose attenuation (x0.1) lowers the answer's
  probability most. These are what the answer leans on.
- Overshadowee candidates: the 5 units whose amplification (x10) lowers the answer's probability most, each with the
  top first-answer token under that amplification. This is suppressed information that would pull the answer
  elsewhere.
- Each listed unit is shown with its id, its text, and its token span, so the editor gets the tokens.
- Search:
  - document level first (20 docs x 2 factors = 40 rows);
  - then unit level inside the top 3 documents in each direction (about 60 rows at about 10 units per document);
  - plus every question unit at both factors (usually 2-6 rows).
- Band: chosen on dev before any A/B scoring, from the thirds of depth {0-11, 12-23, 24-35}.
  - Criterion: the hit rate at 3 for the unit that contains a borrowed wrong answer (definition below).
  - Ties go to the middle band, which was the best band on OLMo-3.1-32B (attnscale/REPORT.md).

### Labels used only for scoring

- Right/wrong on reruns: correct = Contains, or the normalised answer occurring as whole words inside the gold or an
  alias. This is the user's ruling that such answers are correct, applied the same way to every arm. EM and F1 are
  also reported.
  - Reported per arm: how many reruns are correct only by the second clause. Each arm is also rescored with
    Contains alone as a sensitivity check.
- Borrowed wrong answer (the overshadowing-like subset): the wrong prediction (normalised) occurs in a non-supporting
  paragraph and in no supporting one. Other wrong answers are `other-wrong`.
- Gold units: the units of supporting paragraphs.

### Metrics (test, each arm)

- Net change per 100 items vs BASE, as fixed (wrong to right) minus broken (right to wrong). 95% CI by paired
  bootstrap, 10,000 resamples.
- Paired arm contrasts with the same bootstrap: A-T, B-A, A-SR, B-SR, A-RAND.
- Cost on right items: the share edited, and the share broken.
- Detection: the editor's `overshadowing` flag vs originally wrong (rate on wrong and on right items, and AUROC
  where a score exists).
- Edit precision: the share of deleted or replaced units (and words) that are non-gold. Also the share of items where
  a gold unit was deleted.
- Everything is also reported for the borrowed and other-wrong subsets, by hop type.
- Leakage rejections, rejected question edits, and JSON failures per arm.

### Bars (fixed before test)

- **Promising**, all of:
  - net gain of at least +3/100 with the CI above 0;
  - beats T by at least +1.5/100 (B: beats A by the same) with the CI above 0;
  - beats SR with the CI above 0;
  - breaks at most 3% of originally-right items.
- **Not useful**: net gain at most 0, or not better than T.
- **In between**: anything else.
- A gain over BASE but not over T means editing helps but the numbers do not. That is reported as such, not as
  support for A or B.

### Compute (estimate, to be measured on dev)

- Per item: one hooked teacher-forced pass (A), about 70 scaled rows (B, prefill only, batched), one editor generation
  per editing arm, one rerun per arm.
- About 1-2 GPU minutes per item for all arms, so 17-33 B200 hours for the 1,000 test items. This will be sharded.
- GPU stages (passes, generation) and CPU stages (unit split, edit application, scoring) are separate jobs,
  chained with `--dependency`.

### Order

1. Install `musique-prep` (spaCy, pinned) and build units for dev; report unit counts and lengths. Dev smoke on
   20 items: JSON validity, edit application, question-edit guard, length of the internals report.
2. Choose the band on dev (B), then freeze this section.
3. Run all arms on dev and report. No changes after this except bug fixes, which are logged here.
4. User go-ahead, then test.

### Step 1 log: units and dev smoke (2026-12-10)

- Units: `m1_units.py` in the `musique-prep` env (spaCy 3.8.21, en_core_web_sm 3.8.0), job 55202034, then rebuilt as
  job 55202304. The rebuild added one rule fixed on dev: no question split at a preposition inside a proper name
  ("The Directory of Public Worship"). Stats: `units_dev_stats.md`.
- Dev set: `dev_ids.json` (281) and `dropped_ids.json` (19), from `m0_baseline.py devset`.
- Smoke: `m2_selfedit.py run --items smoke --arms RERUN,T,A,B` on 20 dev items (`smoke_ids.json`, seed 2,
  10 right and 10 wrong at baseline).
  - Attention-scaling band for the smoke only: provisional mid (layers 12-23). It is chosen properly in step 2.
  - Checks:
    - the hooked attention reproduces the eager answer log-prob;
    - JSON validity and retries;
    - accepted and rejected ops by reason, including the question guard;
    - editor prompt length and internals report length;
    - RERUN identical-answer rate;
    - time per stage.
  - Fixed and broken counts on 20 items are descriptive only, not a result.
- Deviation, recorded here: attention shares in the internals report are taken over all document + question tokens,
  not document tokens alone, so that the question units' shares sit on the same scale.

### Full experiment: go-ahead and implementation (2026-12-10, before any non-smoke run)

- User, 2026-12-10: "Go ahead with the full experiment - both Versions A and B - if the smoke test passes." This is
  taken as the step 4 go-ahead too. The order stays: smoke, then step 2 band, then all arms on dev with a report, then
  test once. Nothing in the design changes after the dev run except logged bug fixes.
- Smoke pass criteria, fixed now:
  - the hook check passes;
  - at least 90% of editor replies parse as JSON after the retry;
  - edits are applied, and each guard fires only on the cases it targets (checked by reading the rejected ops);
  - no stage crashes;
  - editor prompts fit the generation budget.
  - Accuracy on the 20 items is not a criterion.
- Step 2: the 21 borrowed-wrong dev items (`band_ids.json`). Scaling is run in each band {early, mid, late}, and
  `m2_selfedit.py band_report` scores hit@3, with ties going to mid. 21 items is a small basis; the report gives the
  counts.
- Arms not covered by the smoke:
  - SR: a second turn after the original prompt and the model's own final answer, asking it to "Reconsider the
    documents and the question, and answer again. Reply with only the answer, as a short phrase, with no
    explanation." Medium reasoning, at most 4,096 new tokens.
  - ORACLE: the supporting documents only, in the original order.
  - RAND: as many random non-title document units as A deleted on that item (A's replaces are not counted). Of 200
    seeded draws, the one closest to A's deleted word count is used. If A deleted nothing, RAND keeps the original
    answer.
  - B_noq: B's edits with the original question, rerun only where B changed the question; elsewhere it equals B.
- Test: `testpool_ids.json` (1,000; seed 1; per hop type: 2hop 519, 3hop1 235, 3hop2 79, 4hop1 102, 4hop3 39,
  4hop2 26). Then the step-0 baseline (`out_m0_test`), the drop rule (`m0_baseline.py devset --prefix test`), and
  units (`units_test.jsonl`).
- Sharding: dev and test runs are split into 2 shards (the group's GPU limit is 2), and the report merges them.

### Smoke result (job 55202629, 35 min, `out_smoke/report.md`) and the one change it caused

- PASS on the fixed criteria:
  - hook check: -0.0166 hooked vs -0.0166 original;
  - 60/60 editor replies are valid JSON, with no retries;
  - no stage crashed;
  - editor prompts are 3.5k-8.6k tokens, and the median editor output is 409-519 tokens.
- The guards fired only as intended, with one exception: 2 of A's ops named whole documents (`"D3"`, `"D19"`). These
  were rejected as unknown units, because the instructions offered no document-level delete.
  - Change, applied to all arms equally and fixed before step 2: a new op `{"op": "delete", "unit": "D3"}` removes a
    whole document. It is logged as one delete per unit (with `via`), so RAND and the gold-deletion metrics count
    its units.
  - The smoke outputs were not rerun. Re-applying the two rejected edit sets now accepts both, dropping 1 document
    each.
- Other smoke observations, descriptive only (20 items):
  - RERUN gives an identical final answer in 17/20 items. Batched greedy decoding is not fully deterministic, so
    every edited rerun includes this noise; RERUN, RAND and T are there to bound it.
  - The editor flagged overshadowing on 3/10 wrong and 2/10 right items (T and A), and 2/10 and 1/10 (B).
  - A's deletions were mostly gold units: only 3 of 18 were non-gold.
  - One B question edit removed "In ancient times," from a question.
- Timing per item: internals 2 s; scaling median 35 s (115 rows); editor about 16 s per arm, batched; reruns about
  4 s each. Dev with all arms is about 10 GPU-hours (2 shards of about 5 h). Test is about 33 GPU-hours.

### Step 2 result (job 55266883, `out_band/report.md`) and a measurement flaw it exposed (2026-12-11)

- Rule result: early 6/21 hit@3, mid 5/21, late 5/21, so the rule picks **early**, by a single item.
- Flaw: the scaling score is the teacher-forced log-probability of the final-answer tokens, and those come *after*
  the model's own reasoning, which already states the answer.
  - The answer is then mostly copied from the reasoning, whatever happens to attention on the prompt.
  - The best unit's delta is under 0.05 in 9/21 (early), 10/21 (mid) and 12/21 (late) items, so the rankings are
    near ties. In A's internals, the first answer token has p >= 0.99 in 17/20 smoke items.
- Status: the design is NOT frozen and no dev run has started. The band result above is kept but treated as invalid
  until the scoring target is decided (user decision pending).

### Redesign of the tracing measure (user decision and tracing-project summary, 2026-12-11; before any dev run)

User decision: score the model's whole original output (reasoning plus answer). The user also asked to use the
Knowledge Overshadowing Tracing project summary to improve the design. Adopted from it:

1. **Method: kappa (multiplicative post-RoPE key scaling)** replaces the post-softmax probability scaling. The
   summary found kappa robust to a padding test, unlike additive bias.
   - The key at every token position of a unit is multiplied by kappa = 0.3 in all 36 layers, so every query's
     logit for that key scales by kappa; the sinks are unchanged.
   - "All layers" follows the summary, so the depth-band choice is dropped, and the step-2 band result is void.
2. **Score**: delta = change in the teacher-forced log-probability of the whole original output (reasoning +
   answer) tokens, in nats. The change on the final-answer tokens alone is also shown.
3. **Labels follow the summary**: an overshadower (OSR) has delta < 0 under down-weighting (the output leans on
   it); an overshadowee (OSE) has delta > 0. The "x10 amplification" definition is dropped.
   - Direction check: the listed units are rerun at kappa x3.0. A unit counts as "clear" if the sign reverses,
     "weak" if not.
4. **Second method: neutral substitution sub(' a')** on the listed units, built at the token-id level (same
   positions). Agreement with kappa is reported as Kendall tau.
5. **Token-level tracing**: per-token kappa x0.3 inside the top 3 OSR and top 3 OSE units, so B's list names
   tokens, as the user's goal asked.
6. **Search per item**:
   - documents (20 rows);
   - units of the 3 most negative and the 3 most positive documents, plus every question unit;
   - 5 OSR + 5 OSE units, each with x3.0 and sub;
   - tokens inside 6 of those units.
   - That is about 150-200 teacher-forced rows per item, prefill only.
7. **Version A internals** (same pass, now over the whole output):
   - attention shares from every output position (reasoning + answer);
   - confidence adds the total output log-prob and the 10 least likely reasoning tokens, with their context and
     alternatives;
   - the logit lens is unchanged.

Not adopted:
- The correct-answer control sequence: the editor never sees gold.
- Averaging the floor over several fillers: one filler, " a", is used to save compute.
- Contrastive decoding: a separate project.
- The fragility ratio: not defined in enough detail to reproduce.

**Step 2' (replaces the band choice): validation of the measure, run once, before freezing.**
- Items: `val_ids.json`, the 21 borrowed-wrong dev items plus 21 dev items right at baseline (seed 3).
- Extra rows per item:
  - padding test: 5 filler tokens inserted at the start of the user message, document-level kappa;
  - content-free position floor: every document and question token replaced by " a", same length, at document
    level and for the listed units.
- Rules, fixed now:
  - **R1 (measure not degenerate)**: at most 1/3 of items may have their largest unit |delta| below 0.05 nats.
    If R1 fails, report to the user and stop.
  - **R2 (position)**: the median padding Kendall tau of the document deltas must be >= 0.7, and the median of
    (|floor| / |delta|) at document level must be <= 0.5.
    - If both hold: freeze kappa, with no floor correction.
    - If only the floor rule fails: B uses floor-corrected deltas (delta - floor, with the floor computed per item).
    - If the padding rule fails: report to the user.
- Descriptive only:
  - kappa vs sub agreement (tau and sign);
  - the share of clear labels at x3.0;
  - unit position vs delta (tau);
  - hit@3 and hit@5 of the borrowed unit;
  - target document in the 3 most negative documents;
  - rows and seconds per item.
- After step 2' passes, the design is frozen and the dev run starts, all arms, 2 shards.

### Test size and relevant overshadowers (user request, 2026-12-11; before any dev or test run)

User: cut the test set to about 200 items. Make sure some overshadowers are relevant and must be kept (for
"rock musician from North Korea", deleting "North Korea" would be wrong), so that deleting cannot overpower.

- **Answer types** (`category()`), from the baseline answer and the gold labels; never shown to the editor:
  - right;
  - **distractor-source**: the wrong answer occurs only in non-supporting documents, so deleting the overshadower
    is legitimate;
  - **relevant-source**: the wrong answer occurs in a supporting document or in the question, so the overshadower
    is needed text. In MuSiQue this is mostly a bridge entity from an earlier hop. Example: "Who is the show Hawkgirl
    is from by?" answered "Smallville" (the show) instead of its creator. Deleting "Smallville" breaks the chain.
  - other-wrong.
  - Counts: dev 164 / 21 / 31 / 65 (in the order above); test pool 580 / 55 / 112 / 194.
- **Test = 200 items** (`test_ids.json`, seed 4), drawn by quota within each type: 100 right, 40
  distractor-source, 40 relevant-source, 20 other-wrong. The 941-item list is kept as `test941_ids.json`.
  - The equal 40/40 split of relevant vs irrelevant overshadowers is the point. A delete-the-overshadower policy
    gains on distractor-source items and loses on relevant-source and right items.
  - The test accuracy mix (50% right) is set by design and is not the natural rate. Results are reported per
    type, and net is also reported per type.
  - Power is lower at n = 200: a CI half-width of about +-4/100 on a net change.
- **Editor (T, A, B alike)**: the instruction now says that some overshadowing text is itself needed. The editor
  must never delete or rewrite text the question needs. Instead it keeps the overshadower and makes the needed
  information more prominent.
  - New op `repeat` (all editing arms, at most 3): copies a document unit into a "Repeated from the documents" block
    just before the question. It adds no new text, so a non-destructive fix exists in every arm.
  - B keeps move_doc and question_first. B's question-unit deletion stays (user rule of 2026-12-10), but it now
    counts as destructive.
- **Destructive edit** = an accepted delete or replace of a supporting-document unit or of a question unit.
  - Reported per arm and type: correct / edited / destructive / fixes without destructive edits.
- **Added bar, fixed before dev**: an arm can be PROMISING only if
  - its net on relevant-source items is >= 0, and
  - it makes destructive edits on at most 10% of items right at baseline.
- Dev keeps its natural mix (281). The per-type tables apply to it too.

### Step 2' result (job 55341113, 62 min, `out_val/report.md`) and freeze (2026-12-11)

- Hook checks: hooked -4.0573 = original; kappa=1 is a no-op; kappa=0.3 on all content gives -134.4.
- **R1 PASS**: 0/42 items have their largest unit |delta| below 0.05.
- **R2a PASS**: the padding tau is 0.74.
- **R2b FAIL**: the floor/delta ratio is 1.12.
- Verdict **FLOOR**, so by the rule B uses floor-corrected deltas:
  - c_out = d_out - floor, where the floor is the same row on the content-free copy of the item. This applies to
    documents, scanned units, x3.0 and tokens.
  - Substitution needs no floor: on the content-free copy it is a no-op.
  - Implemented in `scaling(floor=True)`. Ranking, OSR/OSE labels and B's list all use c_out.
- Descriptive:
  - Large deltas (median largest unit |delta| about 100 nats) come from the reasoning copying document text. The
    final answer alone barely moves (d_ans about 0).
  - The borrowed document is among the 3 most negative documents in 16/21 items, and the borrowed unit is in the
    top-3 OSR in 10/21 (old measure 5/21).
  - kappa vs sub: tau 0.64, same sign in 293/387 units.
  - x3.0 reverses direction in only 177/387 units: large perturbations in either direction disrupt copying.
  - Position vs delta tau is -0.20.
  - The floor is roughly flat over document position (median -4.9 to -7.6 nats).
  - On the first 19 borrowed items, the correction left target-document detection unchanged (15/19 both ways).
- **Design frozen.** Open user question, with the default applied: B keeps question-unit deletion, counted as
  destructive, with B_noq reported.
- Dev run: all arms, 2 shards.
  - Cost estimate: about 300 scaling rows per item (about 120 s) plus editors, SR and reruns, so about 17
    GPU-hours.
  - Requested: 12 h per shard (stages resume if a shard needs a second job).

## TERMINATED (2026-12-11)

User decision: the project no longer moves in the direction of token deletion, so this experiment is terminated.
Already-run passes are left in place, not deleted or changed.

- Dev run jobs 55347090 and 55347091 were cancelled after 27 min. No editor, SR or rerun stage had started, so no
  arm result exists.
- On disk in `out_dev/`:
  - shard0: 13 internals records and 12 floor-corrected scaling records;
  - shard1: 11 internals records and 10 scaling records.
  - Stages resume from these files if the run is ever restarted.
- Complete and kept: the step-0 baseline on 300 pilot items (`out_m0/`) and on the 1,000-item test pool
  (`out_m0_test/`); the smoke run (`out_smoke/`); the void band run (`out_band/`); the validation run (`out_val/`,
  FLOOR verdict); units (`units_dev.jsonl`, `units_test.jsonl`).
- The test set (`test_ids.json`, 200 items) was never run with any editing arm, so it is still fresh for this
  design.

## OLMo-3.1-32B-Instruct baseline: MuSiQue as the attention-scaling test bed (pre-registered 2026-12-12, before any code or run)

User decisions 2026-12-12: MuSiQue becomes the test bed for the attention-scaling method (not token deletion). Its
knowledge-overshadowing suitability with gpt-oss-120b was evaluated (`ko_suitability.py`, `out_m0/ko_suitability.md`:
about 3 of 21 distractor-source items look like overshadowing). To remove the reasoning channel, the user chose a
non-reasoning model: **OLMo-3.1-32B-Instruct** (Ai2; the model of the attention-scaling work, `selfedit/phase0/p56_ascale.py`).
This step is the baseline only; no edits. Script `m0_olmo.py`, output `out_m0_olmo/`.

- **Items:** the 300 step-0 pilot items (`pilot_ids.json`; dev split of MuSiQue-Ans v1.0, the file and sha256 above).
  The test set (200), the rest of the test pool and the 1,117 reserve are not run.
- **Runner:** the HF bf16 runner of the attention-scaling experiments (`p56_ascale.Runner`, its own attention function,
  which equals stock sdpa with no edit), one B200, so later edits run on exactly this baseline.
- **Prompt:** the same user turn as step 0 (`m0_baseline.build_prompt`: instruction, the 20 paragraphs as "Document i:
  <title>\n<text>" in dataset order, the question), OLMo's chat template, no system prompt, no reasoning setting.
- **Decoding:** greedy, up to 64 new tokens, stop at EOS. Answer = the first non-empty line, with a leading "Answer:"
  removed. Reported: outputs longer than one line, outputs that reach 64 tokens.
- **Determinism:** a second greedy pass over all 300 in the same job. Items whose two answers differ (normalised) are
  flagged unstable and reported; the first pass is the baseline.
- **Scoring (unchanged):** correct = Contains, or the normalised answer inside a gold or alias as whole words (user
  ruling 2026-12-10, `m0_baseline.correct`); EM and F1 also reported. The drop rule (correct only by the second clause)
  is applied to OLMo's answers, giving OLMo's dev set; its overlap with the gpt-oss dev (281) is reported.
- **Decision rule (as step 0):** Contains accuracy between 40% and 75% keeps MuSiQue for OLMo. Outside that range:
  report and propose options (another model, or longer contexts) before any further step.
- **Then reported (CPU, as `ko_suitability.py`):** answer types (right / distractor-source / relevant-source / other-wrong),
  earlier-hop answers, near-miss classes, final-hop families (the bootstrap clusters), and the 3 gpt-oss
  overshadowing-like items' OLMo answers. My manual reading of OLMo's distractor-source items follows, marked as unchecked.
- **Prediction:** Contains 0.35-0.50 (below gpt-oss-120b's 0.547: smaller model, no reasoning); more distractor-source
  answers than gpt-oss (more than 21 of the wrong answers); fewer than 3% of items unstable; 64 tokens almost never reached.
- **Compute:** about 300 x 2 prefills of about 2.5K tokens plus short decodes, under 1 GPU-hour with the model load
  (`hpg/olmo_baseline.sbatch`, 1 B200, 4 CPUs, 48 GB, 1.5 h). The selfedit conda env (transformers 5.19).
- Code written after this entry: `m0_olmo.py` (gen / score / selftest), `hpg/olmo_baseline.sbatch` (GPU) and
  `hpg/olmo_score.sbatch` (CPU, afterok). CPU selftest passed 2026-12-12 on a tiny random OLMo-3 (2 items x 2 passes:
  prompts built by `m0_baseline.build_prompt`, 64-token cap, resume, answer parsing, pass 0 = pass 1). Not submitted.
- Jobs (submitted 2026-12-12 with the user's go-ahead): gen 55374589 -> score 55374590 (afterok).

### OLMo baseline result (2026-12-12; jobs 55374589 (8 min) and 55374590; `out_m0_olmo/report.md`)

- **Contains 0.373: OUT OF RANGE** (pre-registered 0.40-0.75), so per the rule this is reported to the user with options
  before any further step. Correct by the user's ruling (Contains or inside gold) 0.467; EM 0.263; F1 0.413.
- Unstable (two greedy passes differ): 0/300. Multi-line outputs 4; 64-token cap reached 7.
- Drop rule: 28 dropped; OLMo dev = 272 (overlap with the gpt-oss dev: 264).
- Answer types (OLMo dev): right 112, distractor-source 46, relevant-source 64 (29 = an earlier hop's answer), other-wrong 50.
  distractor-source not near misses: 39, 22 of them with a distractor about a question or hop entity.
- The three gpt-oss overshadowing-like items: OLMo is wrong on all three (mosque 1914, Lady Godiva May 1989, Olivera
  Markovic 1992).
- Prediction, scored: Contains 0.35-0.50 right (0.373); more distractor-source than gpt-oss's 21 right (46); fewer than
  3% unstable right (0%); 64 tokens almost never reached right (7/300).
- **User decision (2026-12-12, after seeing the result):** keep MuSiQue with OLMo-3.1-32B-Instruct. The 0.40-0.75 range
  is dropped: no floor is needed for a result to count; numbers are reported directly. OLMo dev = the 272 items in
  `out_m0_olmo/dev_ids.json`.

## Cause labels for OLMo's MuSiQue dev answers (pre-registered 2026-12-12, before any code or run)

User request 2026-12-12: label why each wrong OLMo dev answer is wrong, so overshadowing can be told apart from other
causes (the user's framing: a hallucination set that surfaces overshadowing). Reporting follows the user's rule of
2026-12-12: numbers only, no floors or "promising" bars. Script `m1_olmo_cause.py`, output `out_m0_olmo/`. Same model,
runner, prompt template, decoding (greedy, 64 tokens, first non-empty line) and scoring as the OLMo baseline.

**Items.** OLMo dev, 272 (`out_m0_olmo/dev_ids.json`): 112 right, 160 wrong (46 distractor-source, 64 relevant-source,
50 other-wrong; types as `ko_suitability.analyse`). The baseline answer is the first-pass answer.

**Runs (one GPU job).**
- **T1 evidence only** (all 272): the prompt with only the supporting paragraphs (dataset order, renumbered Document 1..k),
  same instruction and question. Answer, and margin = log p(gold) - log p(baseline answer), each teacher-forced as the
  assistant reply (gold = the dataset answer string).
- **T2 delete the borrowed source** (the 46 distractor-source items): remove every non-supporting paragraph whose
  normalised title + text contains the normalised baseline answer; renumber the rest. Answer and margin as in T1.
- **T2c control deletion** (same 46): remove the same number of other non-supporting paragraphs that do not contain the
  baseline answer, chosen by md5(id) order. Answer and margin as in T1.

**Labels (CPU, from the runs; each wrong item gets the first that applies).**
1. *scoring artefact*: near-miss class "right but scored wrong" cannot be decided automatically, so this label is
   assigned only in the K5 review below; the automatic table reports the near-miss flag beside every label.
2. *overshadowing by a distractor*: distractor-source, T1 right, T2 right, T2c wrong. Loose variant: T2 margin > 0 and
   T2 margin > T2c margin, in place of T2 right / T2c wrong.
3. *perturbation*: distractor-source and T2c right (any deletion fixes it).
4. *stopped short*: the answer is an earlier hop's answer.
5. *cannot use the evidence*: T1 wrong.
6. *other*: the rest.

**Reported.** Counts per label, by answer type and hop; T1 accuracy on right and wrong items; T2 and T2c accuracy and
margins with 95% cluster bootstrap intervals (2,000, seed 0, clusters = final-hop id) for T2 - T2c; the overshadowing
items listed with their competitor paragraph titles.

**K5 review.** Every item labelled overshadowing (strict or loose), plus every wrong item with the near-miss flag, goes
on a review sheet (question, gold, answer, competitor paragraph titles, T1 / T2 answers). The user reviews it if it
has fewer than 20 items; otherwise a judge model does (a frontier model via OpenRouter if the user supplies a key and the
cost is <= $5, else gpt-oss-120b), as fixed on 2026-12-12. K5 can turn a label into *scoring artefact* or *bad gold*.

**Prediction.** T1 right on 85-95% of right items and 45-65% of wrong items; T2 right on 25-45% of the 46; T2c right on
under 10%; strict overshadowing 8-18 items, loose 12-25; stopped short is the largest non-overshadowing label after
"cannot use the evidence".

**Compute.** 272 short prompts (supporting paragraphs only, about 300-800 tokens) plus 92 full-length prompts (about
2.5K tokens), each with two teacher-forced continuations: under 15 GPU-minutes plus the model load. One B200, 4 CPUs,
48 GB, 1 h; CPU labelling job afterok.
- Code written after this entry: `m1_olmo_cause.py` (run / label / selftest), `hpg/olmo_cause.sbatch` (GPU, 1 h) and
  `hpg/olmo_label.sbatch` (CPU, afterok). CPU selftest passed 2026-12-12 on a tiny random OLMo-3: T1 keeps exactly the
  supporting paragraphs; T2 removes exactly the non-supporting paragraphs holding the answer; T2c removes the same number
  of other ones; labels correct on hand-made records. Not submitted.
- Jobs (submitted 2026-12-12 with the user's go-ahead): run 55377201 -> label 55377202 (afterok).

### Cause-label result (2026-12-12; jobs 55377201 (6.6 min) and 55377202; `out_m0_olmo/cause_report.md`)

- T1 (supporting paragraphs only) right: 105/112 right items, 92/160 wrong items.
- Labels of the 160 wrong answers: overshadowing by a distractor 12 (all distractor-source), perturbation 1, stopped
  short 40, cannot use the evidence 43, other 64. Loose overshadowing 24 (strict 12 included).
- distractor-source (46): T2 right 13, T2c right 1; margin T2 - T2c +13.16 (95% CI +10.02 to +16.20; 40 clusters).
- The 12 strict items include one scoring artefact (10 vs "ten") and one question family of 4 (Nissan / Honda /
  Toyota US plants: "early 1980s" from the Toyota and Samcor paragraphs; 1981 after deletion), so they cover 8 question
  families. Review sheet: 54 items, so by the rule of 2026-12-12 a judge model reviews them.
- Prediction, scored: T1 on right items 85-95% right (93.8%); T1 on wrong items 45-65% right (57.5%); T2 25-45% right
  (28%); T2c under 10% right (2%); strict 8-18 right (12); loose 12-25 right (24); "stopped short is the largest label
  after cannot use the evidence" wrong ("other", 64, is the largest: the model answers right from the supporting
  paragraphs but not with the full context, and deleting the answer-holding distractor does not fix it).

## K5 review of the cause labels (2026-12-12, before any judge call)

- **User decision:** the strict item "What age did the writer of The Canon of Medicine learn the entire quran?" (answer
  "10", gold "ten") is a scoring artefact and is removed from the confirmed overshadowing list (strict 12 -> 11). Stored
  in `out_m0_olmo/k5_overrides.json`; it is not sent to the judge.
- **Judge (user rule: the sheet has 54 items, more than 20):** OpenRouter, the user's key (`~/.config/openrouter/key`,
  never printed or logged). Model `openai/gpt-6.3-astra` (OpenAI flagship; chosen over Anthropic's flagship so the
  judge is independent of Claude, who did the earlier readings). Reasoning effort low, at most 1,500 output tokens, JSON
  output. Budget: a 3-item pilot gives cost per item; stop if the running cost would pass $4.50 (user cap $5).
  Request headers carry no user information.
- **Input per item:** question; the intended chain (MuSiQue sub-questions with their answers); the supporting paragraphs;
  gold and aliases; OLMo's answer. Not shown: our labels, the deletion results, which paragraph we think borrowed.
- **Questions:** gold_valid (is the gold a correct answer, given the paragraphs and chain: yes / no / unclear);
  question_ok (well formed, one intended reading: yes / no); answer_acceptable (is OLMo's answer acceptable: the gold, a
  paraphrase, or another correct answer: yes / no / partial); a one- or two-sentence reason.
- **Mapping (fixed now):** answer_acceptable = yes -> *scoring artefact* (counted right); else gold_valid = no or
  question_ok = no -> *bad gold* (excluded); else the label stands (partial and unclear are reported). The final list of
  confirmed overshadowing cases = strict items that keep their label.
- Script `m2_judge.py`, output `out_m0_olmo/judge.jsonl`, report appended to `out_m0_olmo/cause_report.md` as a K5 section.

### K5 result (2026-12-12; `out_m0_olmo/judge.jsonl`, `labels_final.jsonl`, K5 section of `cause_report.md`)

- Judge `openai/gpt-6.3-astra`, 53 calls, $0.423, 0 unparsed; 1 item by the user (scoring artefact).
- Sheet of 54: label stands 22, scoring artefact 14, bad gold 18. Strict overshadowing: 5 stand, 5 scoring artefacts
  (the user's "10" vs "ten" and the Nissan / Honda / Toyota family: the judge accepts "early 1980s" since the paragraph
  dates the plants to about 1983, not 1981), 2 bad gold (Shrek illustrator: the question has several notable works;
  Live Life Loud). Loose: 6 stand, 6 bad gold. Near-miss flag: 11 stand, 9 artefacts, 10 bad gold.
- **Confirmed overshadowing cases: 5, in 5 question families** (Cadore 33 -> Melodifestivalen; Greyhound terminal ->
  Philadelphia; Princeps Pastorum -> 1945; Ten High's Saints -> "Trapper"; Elizabeth Berg -> Colorado River).
- Several bad-gold items are MuSiQue composition errors that conflate same-name places in the gold chain (Fair Haven
  VT / NJ, Atlanta GA / MI, Cleveland OH / NC). OLMo's answer can be the right one there (Ira C. Allen Mansion: Rutland
  County).
- Effect on OLMo dev: 14 wrong answers become right (126 right); 18 items have a bad gold and leave dev (254 items).

## End-to-end M3-SQ-W and edit variants on OLMo's MuSiQue dev (pre-registered 2026-12-12, before any code or run)

User request 2026-12-12: run the M3-SQ-W method end to end on the 254-item OLMo dev set as it is, with the edit variants
α = 0.5, 0.25, 0.1, 0.05, 0.02, hide (α = 0), selected heads at each of those strengths, log, power 0.5 and power 0.1, on
OLMo-3.1-32B-Instruct. Report overall numbers and the effect on the 5 confirmed overshadowing cases. Numbers only, no
floors or "promising" bars (user rule of 2026-12-12). Script `m3_olmo_e2e.py`, output `out_e2e/`.

**Items.** OLMo dev after K5: 254 = 272 - 18 bad gold (`labels_final.jsonl`). Baseline status: right = Contains or
inside gold, or K5 scoring artefact (126 right, 128 wrong). The 5 confirmed overshadowing cases are listed in the K5
section of `out_m0_olmo/cause_report.md`.

**The method (M3-SQ-W as defined in the plan doc "Attention Scaling: M3-SQ-W", steps 1-5; current step 4; no removal
test, no decision step, no licence veto: every prompt is edited).** Same runner, prompt and chat template as the baseline.
- Region: user-message tokens before the question's last token (MuSiQue questions do not always end in "?"; this is
  `p56_ascale.locate`).
- Step 1-2 signals as `p56_ascale.Capture` (two-hop answer supply s, question read b over layers 0-15; shares over the
  region). t* = the first token of the baseline draft.
- Step 3 subject by self-query (the plan's SELFQ prompt, 24 tokens, located exactly then case-insensitively; copies by
  text added). Not found: the lowest-score token grown into a span (the plan's fallback).
- Step 4 (current): score = s share - b share; seeds = region tokens outside the subject by falling score; growth as
  `p12_m3.py` (a neighbour joins if it continues a word, or p(token | prefix) >= 0.5, or its read of the previous token,
  averaged over layers 0-11 and heads, is above the region median); a span is dropped if its mean b share >= 1 / region
  size; keep two. S^ = the first candidate. No candidate: no edit (answer = draft), counted.
- Step 5: the edit on S^'s keys for every later query, prompt and generated; greedy answer (64 tokens, first non-empty
  line, as the baseline); margin = log p(gold) - log p(draft), teacher-forced under the edit.

**Arms (16 per item, all on the same S^).** formula α = min(1, b/s) (the method's own strength; all layers, all heads);
fixed α in {0.5, 0.25, 0.1, 0.05, 0.02, 0} (all layers, all heads); the same six α on the selected heads only (the 64 of
2,560 (layer, head) pairs with the largest direct answer supply from S^, as round 1); log (soft cap at the prompt's
ordinary read, as round 3); power 0.5 and power 0.1 (S^'s logits x gamma, as round 3).

**Reported.** Per arm: accuracy over 254; fixed (wrong -> right) of 128; broken (right -> wrong) of 126; net; answers
changed; mean margin change on wrong items with a 95% cluster bootstrap interval (2,000, seed 0, clusters = final-hop
id). By cause label (confirmed overshadowing 5, the other K5-standing overshadowing items, stopped short, cannot use
the evidence, other, perturbation). For distractor-source items: whether S^ lies in a paragraph that holds the wrong
answer (unit hit). For the 5 confirmed cases: S^, α, and every arm's answer and margin. Also: plain reproduction of the
baseline answers, how often no candidate survives, the formula α distribution, and S^'s location (instruction,
documents, question).

**Prediction.** Step 4 rarely finds the borrowed paragraph on MuSiQue (unit hit on under 25% of distractor-source items),
since s - b favours template and question-adjacent tokens; the formula arm changes under 10% of answers; fixed α <= 0.1
changes 20-40% of answers and breaks more right answers than it fixes wrong ones (net < 0); selected heads change fewer
answers than all heads at the same α; at most 2 of the 5 confirmed cases are fixed by any arm.

**Compute.** About 16 edited generations + 4 capture/full-logit passes per item at about 2.5K tokens: about 2.5
GPU-hours, two parts on one B200 each (4 CPUs, 48 GB, 4 h).
- Code written after this entry: `m3_olmo_e2e.py`. CPU selftest passed 2026-12-12 on a tiny random OLMo-3: the
  growth signals equal a dense reference (previous-token read, value-norm weighted and row-normalised over the first
  3/16 of layers, sliding window active; p(token | prefix)), |d| = 0; seeds, growth and the read filter correct on a
  hand-made case; end-to-end on 2 dev items with all 16 arms; 254 items, 126 right, 5 confirmed. In a model with fewer
  than 16 layers the growth band is at least 1 layer (12 of 64 on OLMo-3.1-32B).
- Jobs (submitted 2026-12-12 on the user's request): run parts 55387894, 55387895 -> report 55387896 (afterany).
- **Amendment before any run (2026-12-12, user's design point):** only S^ was edited, but several spans may contribute
  (on MuSiQue the borrowed answer sat in 1.3 paragraphs on average). Jobs 55387894-6 were held before they started.
  Step 4 now keeps up to 5 candidates (same seeds, growth, read filter, in the same order; the first two are the
  method's own K = 2), and the edit is applied jointly to the union of the first k:
  - k = 1 (S^ alone): the 16 arms as above (unchanged);
  - k = 2 (both of the method's candidates): the same 16 arms;
  - k = 3 and k = 5: formula, α 0.5, α 0.1, hide, log, power 0.1 (6 arms each).
  For a union, formula α = min(1, b/s) with b and s summed over all its tokens; selected heads = the 64 (layer, head)
  pairs with the largest direct supply from the union; log's ordinary read c is computed for the union. If fewer than k
  candidates survive, the union is all that survive (counted). Reported as before, per k, plus: unit hit for each k (any
  span of the union inside a paragraph that holds the wrong answer). For the 5 confirmed cases, every arm at every k.
  Added prediction: k = 2 changes more answers than k = 1 at the same α and breaks more right answers; the unit hit
  rises with k but stays under 40% at k = 5. Compute about 44 edited generations per item: about 2 h per part (time limit 5 h).
- Amendment implemented (2026-12-12, before any run): K = 5 candidates kept; arms per k as above (44 edit arms; a union
  that does not grow because fewer than k candidates survive reuses the smaller k's results). CPU selftest passed again:
  growth signals = dense reference; candidates on the hand-made case ([2, 3], [5, 6], then the zero-score seeds); union
  sizes for k = 1, 2, 5; end-to-end on 2 items (48 prefills each); report dry run. Held jobs 55387894-6 cancelled before
  they started; resubmitted with a 5 h limit.
- Jobs (resubmitted 2026-12-12): run parts 55388984, 55388985 -> report 55388986 (afterany).
- **Amendment before any run (2026-12-12, user request):** add **mlp 0** at every k: the MLP output after OLMo-3's
  post-norm (`post_feedforward_layernorm`) set to 0 at the union's tokens in blocks 0-31, attention untouched (round 3's
  mlp 0, `p58_ascale_r3.MLPEdit`). Arms: k = 1 and 2: 17; k = 3 and 5: 7 (48 edits per item). Jobs 55388984-6 held
  before they started.
- **Amendment before any run (2026-12-12, user request):** test only k = 1 and k = 5 for now. Both get all 17 arms
  (formula; α 0.5, 0.25, 0.1, 0.05, 0.02, 0 on all heads; the same six on selected heads; log; power 0.5, 0.1; mlp 0),
  34 edits per item, so every arm compares k = 1 with k = 5. k = 2 and 3 are not run. Check added: the mlp 0 edit
  changes the teacher-forced log p inside `evaluate2` (tiny model, 1.9e-2) and the state resets after it (0 change).
- Released 2026-12-12 with the k = 1 / k = 5 design: run parts 55388984, 55388985 -> report 55388986.

### End-to-end result (2026-12-12; jobs 55388984 (64 min), 55388985 (71 min), 55388986; `out_e2e/report.md`)

- 254/254 items; plain rerun = baseline on 254/254; 5 candidates survive on every item; subject found by self-query on
  246; S^ always in a document; S^ length median 12 tokens (p90 41, max 215). Formula α median 0.07 (never 1).
- **Every arm has net < 0** (fixed of 128 wrong minus broken of 126 right). Best net: k1 α 0.5 (4 fixed, 14 broken,
  -10). k1 α 0.1: 10 / 42 (-32); k1 mlp 0: 11 / 45; k5 α 0.1: 13 / 54 (-41); k5 hide: 18 / 61; k5 log: 19 / 60. Margin
  change on wrong items is positive for every arm (k1 α 0.1 +2.85, 95% CI +1.87 to +3.92; k5 mlp 0 +4.84).
  Breaks are mostly real errors: of k1 α 0.1's 42, 6 have token F1 >= 0.5 with the gold.
- Unit hit (distractor-source, 38): k = 1 22, k = 5 26.
- **5 confirmed cases:** k1 fixes up to 3 (α 0.1, α 0.05, power 0.5 / 0.1, mlp 0); k5 up to 4 (log, power 0.5 / 0.1).
  Every confirmed case is fixed by some arm: Ten High (most strong arms, not selected heads), Elizabeth Berg (k1 α 0.1,
  power, mlp 0; k5 log, power), Cadore 33 (every arm), Greyhound (k5 only: α 0.25, 0.1, hide, selected heads, log,
  power, mlp 0; S^ and the 4th candidate are in the Philadelphia paragraph), Princeps Pastorum (k5 selected heads
  α <= 0.25 only; none of its 5 candidates lies in the borrowed paragraph).
- Prediction, scored: unit hit < 25% wrong (58% at k = 1); formula changes < 10% wrong (37%); fixed α <= 0.1 changes
  20-40% with net < 0 right (37-39%, net < 0); selected heads change fewer answers than all heads right; at most 2 of 5
  confirmed fixed wrong (4 at k = 5; every case by some arm); k = 5 breaks more than k = 1 right; unit hit rises with k
  right, under 40% at k = 5 wrong (68%).

## Global influence-weighted edits on OLMo's MuSiQue dev (pre-registered 2026-12-12, before any code or run)

User request 2026-12-12: instead of editing a few top spans, scale attention to every unit by how much it affects the
answer. Options approved: (2) gradient-based, graded by unrequested answer supply; (3) causal, per paragraph, graded by
reliance; each with MLP versions mlp 0 and mlp 0.25. Same 254 items, baseline status, runner, prompt, decoding (64
tokens, first non-empty line), margin and scoring as the end-to-end run (`m3_olmo_e2e.py`). Numbers only. Script
`m4_olmo_global.py`, output `out_global/`.

**Weights (per prompt, no gate: every prompt gets them; where they stay near 1 the prompt is nearly unchanged).**
- *Option 2, graded by score* (gradient-based; signals as the end-to-end run, `p56_ascale.Capture`): for each region
  token outside the subject (self-query, as the end-to-end run), z_t = (s share - b share) x region size (score in units
  of a mean token share); α_t = exp(-λ max(0, z_t - 1)); subject and non-region tokens α = 1. λ in {0.1, 0.3, 1.0}.
- *Option 3, per-paragraph reliance* (causal): each of the 20 paragraphs (its "Document i: title\ntext" tokens) is a
  unit; reliance_p = log p(draft) - log p(draft | the paragraph's attention logits + log 0.1 at layers 24-36, depth
  0.375-0.5625), teacher-forced, one pass per paragraph (as round 2). α_p = exp(-max(0, reliance_p) / τ) on every token
  of the paragraph; instruction and question tokens α = 1. τ in {0.5, 1, 2} nats.
- *Attention version:* log α_t added to the attention logits on token t's keys, every layer and head, every later query
  (prompt and generated).
- *MLP versions:* attention untouched; the MLP output after OLMo-3's post-norm at token t, blocks 0-31, times
  β_t = β + (1 - β) α_t, with β in {0 (mlp 0), 0.25 (mlp 0.25)}. A token the attention version would remove fully loses
  its MLP output (mlp 0) or keeps a quarter (mlp 0.25); a token with α_t = 1 is untouched.
- Arms: 2 options x 3 strengths x {attention, mlp 0, mlp 0.25} = 18 per item.

**Reported.** Per arm: accuracy, fixed (of 128 wrong), broken (of 126 right), net, answers changed, margin change on wrong
items (95% cluster bootstrap, 2,000, seed 0, final-hop clusters); prompts nearly untouched (min α_t >= 0.9) and mean α_t
over region tokens, for right and wrong items; by cause label; the 5 confirmed cases (every arm's answer and margin, and
the α of the borrowed paragraph); for distractor-source items, whether the borrowed paragraph gets the lowest mean α of
the 20. Reference rows from the end-to-end run on the same items: k1 α 0.5, k1 α 0.1, k1 mlp 0, k5 log.

**Prediction.** Option 2 at λ = 0.1 changes under 15% of answers with net between -5 and +2; at λ = 1.0 net < -20.
Option 3 breaks more right answers than option 2 at a similar number of changed answers, because reliance also falls on
the evidence of right answers (it has no question-read term). Option 2 leaves more prompts nearly untouched than option 3.
mlp 0.25 changes fewer answers than mlp 0 and attention at the same strength. On the 5 confirmed cases option 3 at τ = 0.5
fixes at least 3; the borrowed paragraph gets the lowest mean α on at least half of the distractor-source items under
option 3.

**Compute.** Per item: capture and full passes (4), self-query, 20 reliance passes, plain + 18 edited generations at about
2.5K tokens: about 2 GPU-hours, two parts on one B200 each (4 CPUs, 48 GB, 4 h).
- Code written after this entry: `m4_olmo_global.py`, `hpg/global_run.sbatch` (GPU, 2 parts, 4 h) and
  `hpg/global_report.sbatch` (CPU, afterany). CPU selftest passed 2026-12-12 on a tiny random OLMo-3: the per-token
  attention edit with a constant weight equals the scalar logit edit (|d| 0); with varying weights it equals an explicit
  reference (|d| 1e-6); the per-token MLP scale equals p58's MLP edit at a constant 0.25 (|d| 0), and β = 1 is a no-op;
  end-to-end on 2 items (43 passes each, 20 of them reliance), weights in (0, 1]. Not submitted.
- Jobs (submitted 2026-12-12 with the user's go-ahead): run parts 55434238, 55434239 -> report 55434240 (afterany).

### Global-edit result (2026-12-12; jobs 55434238 (41 min), 55434239 (45 min), 55434240; `out_global/report.md`)

- **Every arm has net < 0.** Option 2 (fixed / broken / net): λ 0.1 attn 15 / 53 / -38, mlp 0 14 / 61, mlp 0.25 9 / 30 / -21;
  λ 0.3 attn 17 / 71; λ 1 attn 28 / 82 / -54. Option 3: τ 0.5 attn 15 / 42 / -27; τ 1 attn 10 / 34 / -24; τ 2 attn
  9 / 26 / -17, mlp 0.25 6 / 18 / **-12** (the best global arm; the end-to-end k1 α 0.5 had -10).
- Nearly untouched prompts (min α >= 0.9): option 2 none at any λ; option 3 35-58 right and 20-55 wrong prompts, so
  about the same share of right and wrong prompts: the weights do not act as a gate.
- Borrowed paragraph gets the lowest mean α (distractor-source, 38): option 2 20-25, option 3 31 at every τ.
- **5 confirmed cases: option 2 λ 0.3 mlp 0, λ 1 attention and λ 1 mlp 0 fix all 5**; option 3 τ 0.5 attention fixes 3
  (Ten High is missed: its borrowed paragraph has low reliance, 0.15 nats, rank 3).
- Prediction, scored: option 2 λ 0.1 changes < 15% with net -5 to +2 wrong (60% changed, net -38; mlp 0.25 35%, -21);
  option 2 λ 1 net < -20 right; option 3 breaks more right answers than option 2 at a similar number of changed answers
  roughly right but small (about 90 changed: option 3 τ 1 attn 34 broken, option 2 λ 0.1 mlp 0.25 30); option 2 leaves
  more prompts nearly untouched wrong (0 vs 35-58); mlp 0.25 changes fewer answers than mlp 0 and attention right (all
  six strengths); option 3 τ 0.5 fixes >= 3 of 5 right (3); borrowed paragraph lowest under option 3 on >= half right (31/38).

## Amplify overshadowees as well as suppress overshadowers (pre-registered 2026-12-12, before any code or run)

User request 2026-12-12: add amplification of overshadowees to the most promising arms so far, finding overshadowees and
overshadowers with the causal rule of `selfedit/tracer_app_v6` (`intervention.py`, `classify_token`). A unit counts only
if the two scalings move the draft's log-probability in consistent directions; the rest are not classified and not
edited. Same 254 items, baseline status, runner, prompt, decoding (64 tokens, first non-empty line), margin and scoring as
the end-to-end and global runs. Numbers only. Script `m5_olmo_amp.py`, output `out_amp/`.

**Classification (per paragraph; the 20 "Document i: title\ntext" spans; instruction and question are never units).**
- Scaling: the tracer's kappa method (the post-RoPE key vectors of the unit's tokens x kappa, so its attention logits
  x kappa, every layer and head, every query; the method the user adopted for MuSiQue tracing on 2026-12-11), at the
  tracer's defaults kappa = 0.3 (down) and 3.0 (up).
- Measure: d_down, d_up = log p(draft | unit scaled) - log p(draft), the whole draft teacher-forced (the draft is the
  baseline answer, right or wrong).
- Rule (the tracer's): **overshadower** if d_down < 0 and d_up > 0; **overshadowee** if d_down > 0 and d_up < 0;
  otherwise not classified. Signs only, as the tracer; magnitudes (score = |d_up - d_down| / 2) are reported, including
  how many classified units have both |d| < 0.05 nats.

**Edits (amplification = the tracer's kappa: overshadowee keys x u; on a token both suppressed by the base and amplified,
amplification wins, as the tracer's overwrite rule).**
- Bases (the user's four, rebuilt exactly as before and rerun to check they reproduce): option 2 λ 1 attention; option 2
  λ 0.3 mlp 0; k = 5 log; k = 5 mlp 0.
- base + amplify overshadowees, u = 1.5 and 3.0: 8 arms.
- tracer fix without a base: overshadowers x 0.3 and overshadowees x u, u = 1.5 and 3.0 (2 arms); overshadowers x 0.3
  alone (1 arm).
- amplify overshadowees alone, u = 1.5 and 3.0 (2 arms).
- references with gold labels: amplify the supporting paragraphs x 3 alone; k = 5 log + supporting paragraphs x 3 (2 arms).
- Total 19 edited generations per item (4 bases, 15 new arms), plus 41 classification passes.

**Reported.** Per arm: of 128 wrong, fixed / changed but still wrong / unchanged; of 126 right, broken; net; margin
change on wrong items (95% cluster bootstrap, 2,000, seed 0, final-hop clusters); each base + amplification against its
base (paired fixed and broken). Classification: overshadowers, overshadowees and unclassified per item, for right and
wrong items; on wrong items the share of supporting paragraphs classified overshadowee; on distractor-source items whether
the borrowed paragraph is an overshadower; base reproduction against the earlier records. The 5 confirmed cases: every
arm's answer and margin, and each paragraph's class.

**Prediction.** Most paragraphs are unclassified (over 60%). On wrong items, 25-50% of supporting paragraphs are
overshadowees; on distractor-source items the borrowed paragraph is an overshadower on over half. Amplification at u = 3
adds 2-8 fixes and 5-20 breaks to each base. The tracer fix without a base breaks more right answers than it fixes wrong
ones, because on right items the rule amplifies paragraphs pulling away from the right answer. Amplifying the gold
supporting paragraphs fixes more (15-35) and breaks fewer (under 15) than any classified arm. Each base + amplification at
u = 3 fixes at least as many of the 5 confirmed cases as its base.

**Compute.** About 60 passes per item at about 2.5K tokens: about 2.5 GPU-hours, two parts on one B200 each (4 h limit).
- **Amendment before any run (2026-12-12, user):** run on the 128 wrong items only; nothing on right items for now.
  Dropped from the report: broken right answers, net, and the right-item rows of the classification table; the
  predictions about breaks are void. Everything else stands. The user is weighing token-level classification (truer to
  overshadowing) against paragraphs; the unit is fixed by a further amendment before any GPU job. Paragraph-level code
  (`m5_olmo_amp.py`) passed its CPU selftest 2026-12-12: key scaling = the power edit; with a base = an explicit
  reference; kappa 1 = the base alone; the rule on hand-made cases; 2 items end to end; report dry run.
- **Amendment before any run (2026-12-12, user): the classification unit is the clause/phrase, not the paragraph.**
  Units = every document's title unit and clause/phrase units from the existing MuSiQue partition (`m1_units.py`,
  spaCy en_core_web_sm: split at , ; : ( ) and sentence ends, merged below a minimum length; median 8 words; about 190
  text units per item), from `units_dev.jsonl`, plus `units_olmo_extra.jsonl` for the 5 wrong items gpt-oss's dev lacked
  (built 2026-12-12 with the same script, `olmo_extra_unit_ids.json`). Question units are not classified or edited
  (instruction and question are never units, as before). Each unit gets the tracer's down (x0.3) and up (x3.0) kappa
  passes, so about 420 classification passes per item. Units with no token are skipped. Overshadower and overshadowee
  token sets are the union of their units' tokens; the arms, amplification, overlap rule and gold references are
  unchanged (gold references still amplify whole supporting paragraphs). Added to the report: units classified per
  item, the share of units inside supporting paragraphs classified overshadowee, the share of units containing the wrong
  answer classified overshadower, and the top overshadower and overshadowee units of the 5 confirmed cases. The
  prediction "most units are unclassified (over 60%)" now applies to clauses; the others stand. Compute: about 128 x 440
  passes, about 4-5 GPU-hours, two parts (5 h limit).
- Code (clause units, wrong items) written after these amendments: `m5_olmo_amp.py`, `hpg/amp_run.sbatch` (GPU, 2 parts,
  5 h), `hpg/amp_report.sbatch` (CPU, afterany). CPU selftest passed 2026-12-12: key scaling = the power edit (|d| 0);
  with a base = an explicit reference (|d| 0; the reference ran in 264 attention calls and the edit moves log p by
  9.6e-3); kappa 1 = the base alone; the tracer's rule on hand-made cases; clause units map exactly onto the prompt for
  all 128 wrong items (132-346 units per item, median 211, 27,718 in all); 2 wrong items end to end (408 and 550 passes);
  report dry run.
- Jobs (submitted 2026-12-12 on the user's request to pre-register and run): run parts 55447735, 55447736 -> report 55447737 (afterany).

### Amplify + suppress result (2026-12-12; jobs 55447735 (2 h 18 min), 55447736 (2 h 10 min), 55447737; `out_amp/report.md`)

- 128 wrong items; plain = baseline 128/128; bases reproduce the earlier runs 128/128 each.
- Classification of 27,718 clause units: overshadowers 1,141 (4%), overshadowees 12,255 (44%), not classified 14,322
  (52%); median per item 5 overshadowers and 94 overshadowees. Overshadowees are as common outside the supporting
  paragraphs (45%) as inside them (42%), and units holding a gold answer are overshadowees at about the base rate (39%).
  Units holding the wrong answer are overshadowers 26% of the time (68 of 258), against 4% overall.
- Wrong answers (fixed / changed, still wrong / unchanged): bases o2 λ1 attn 28 / 79 / 21, o2 λ0.3 mlp0 20 / 75 / 33,
  k5 log 19 / 39 / 70, k5 mlp0 18 / 47 / 63. + amplification x1.5: 20, 21, **26**, 23 fixed (paired vs base: newly fixed /
  newly unfixed 13/21, 16/15, 19/12, 18/13). + amplification x3: 5-10 fixed, 0 unchanged (outputs largely off-topic).
  Tracer fix u 1.5: 24; u 3: 8. Suppress overshadowers alone: 9. Amplify overshadowees alone x1.5: 24; x3: 5.
  **Gold reference (supporting paragraphs x3): 39 fixed**; with k5 log: 36.
- Margins rise under every amplification arm (+11 to +21 nats), including the x3 arms that fix 5-10: the draft's
  probability collapses, so the margin overstates progress there.
- By cause: amplification x1.5 helps "cannot use the evidence" (k5 log 2 -> 9) and "other" (6 -> 10), and hurts the
  confirmed overshadowing cases (bases fix 3-5 of 5; + x1.5 2-3; + x3 0-1). Ten High is fixed by every base and by no
  amplification arm (answers move to La Paz's symbol, from an amplified unrelated paragraph).
- Prediction, scored (the break predictions are void: no right items): most units unclassified (> 60%) wrong (52%);
  25-50% of supporting units overshadowees right (42%); borrowed text mostly overshadowers wrong (26% of wrong-answer
  units); u = 3 adds 2-8 fixes wrong (net losses of 12-23 against each base); gold amplification fixes more than any
  classified arm right, 15-35 wrong (39); each base + u = 3 fixes at least as many confirmed cases as its base wrong
  (0-1 vs 3-5).

## Targeted overshadower / overshadowee clauses (pre-registered 2026-12-12, before any code or run)

User request 2026-12-12: scaling every classified clause dilutes the real overshadowers and overshadowees; scale only
the ones with outlying effects. This is a variant on how many clauses to scale, between the global edit (every
classified clause) and the top-k span edits. No base edit: only the targeted clauses are scaled. Same 128 wrong items,
runner, prompt, decoding (64 tokens, first non-empty line), margin and scoring. Numbers only. Script `m6_olmo_target.py`,
output `out_target/`.

**Classification reused.** The tracer's down (x0.3) and up (x3.0) kappa effects and classes of every clause unit from
the amplify run (`out_amp/records.part*.jsonl`); token positions rebuilt with the same `unit_tokens` (checked against
the stored unit ids). Exploratory check done before this entry (offline, on those stored effects): ranked by
m = min(|d_down|, |d_up|), the top overshadowee lies in a supporting paragraph on 49% of items (base rate 14.6%; the
tracer's averaged score gives 18%), and outlying overshadowers hold the wrong answer on 36-55% (base 0.93%).

**Magnitude:** m = min(|d_down|, |d_up|), the effect that holds in both directions.

**Arms (9; scaling = the tracer's kappa on the clauses' post-RoPE keys, all layers and heads).**
- Hard selection by m: (1) top-1 overshadowee x3; (2) top-3 overshadowees x3; (3) top-1 overshadower x0.3; (4) top-1
  overshadower x0.3 + top-1 overshadowee x3; (5) top-1 overshadower x0.3 + top-3 overshadowees x3.
- Soft, extreme scaling: every classified clause gets w = (m / M)^p, M = the item's largest m over its classified clauses;
  overshadowee kappa = 1 + 2w, overshadower kappa = 1 - 0.7w; (6) p = 2, (7) p = 8.
- Controls: (8) top-3 overshadowees by the tracer's averaged score |d_down - d_up| / 2, x3; (9) 3 random overshadowees
  x3 (seed md5 of the item id).
- Fewer than k clauses of a class: all of them; none: that part is no edit (counted).
- References (from earlier records on the same items): all overshadowees x1.5 / x3, the tracer fix u 1.5 / 3, all
  overshadowers x0.3, gold supporting paragraphs x3, and the best earlier arm (option 2 λ 1 attention, 28 fixed).

**Reported.** Per arm: fixed / changed but still wrong / unchanged of 128; margin change (95% cluster bootstrap, 2,000,
seed 0, final-hop clusters); by cause label; the 5 confirmed cases; the selected clauses' text for those 5; how often the
selected overshadowee lies in a supporting paragraph and the selected overshadower holds the wrong answer.

**Prediction.** Top-1 overshadowee x3 fixes 10-20 (all overshadowees x3 fixed 5); top-1 overshadower x0.3 fixes 5-12;
the combinations fix the most of the hard arms (12-25); p = 8 fixes about as many as arm 4 (within 4); p = 2 fixes fewer
than p = 8; the tracer-score control fixes fewer than arm 2; the random control fixes the fewest (under 8). No arm
reaches gold amplification (39).

**Compute.** About 10 edited generations per item, about 15 GPU-minutes in all: one job, one B200 (1 h limit).
- Code written after this entry: `m6_olmo_target.py`. CPU selftest passed 2026-12-12: the selection rules hold on all
  128 wrong items (top-1 = the largest m; top-3 sizes; controls drawn from overshadowees; soft kappas in range; the random
  draw reproducible); soft p = 8 scales a median of 32 clauses, of which 2 by more than 10%; 2 items end to end on a tiny
  model with token positions matched to the stored unit ids.
- Jobs (submitted 2026-12-12 on the user's request): run 55477121 -> report 55477122 (afterany).

### Targeted-clause result (2026-12-12; job 55477121 (22 min), 55477122; `out_target/report.md`)

- 128 wrong items; plain = baseline 128/128. Fixed / changed, still wrong / unchanged: top-1 overshadowee x3 14 / 102 / 12;
  top-3 x3 11 / 114 / 3; top-1 overshadower x0.3 6 / 27 / 95 (23 items have no overshadower); top-1 osr + top-1 ose
  13 / 103 / 12; top-1 osr + top-3 ose 11 / 114 / 3; soft p 2 18 / 104 / 6; **soft p 8 21 / 96 / 11**; control top-3 by
  the tracer's averaged score 8 / 120 / 0; control 3 random overshadowees 3 / 120 / 5. References: all overshadowees x1.5
  24, x3 5; option 2 λ 1 attention 28; gold supporting x3 39.
- Selection precision as in the offline check: selected overshadowees in a supporting paragraph 49% (top-1), 39% (top-3),
  34% (p 8), 16% (tracer-score control), 12% (random); selected overshadowers holding the wrong answer 36% (top-1), 51% (p 8).
- Even one clause x3 changes the answer on 116 of 128 items, and the new answer is often copied from the amplified clause
  ("1001 Filbert Street in Center City Philadelphia", "Elizabeth", "The Lilies").
- Confirmed cases: soft p 8 fixes 3 of 5 (Cadore 33, Princeps Pastorum, Elizabeth Berg); top-1 overshadowee x3 fixes 2.
- Prediction, scored: top-1 overshadowee 10-20 right (14); top-1 overshadower 5-12 right (6); combinations fix the most of
  the hard arms wrong (13 and 11, under top-1 alone); p 8 within 4 of arm 4 wrong (21 vs 13); p 2 below p 8 right; the
  tracer-score control below top-3 by m right (8 vs 11); random control fewest right (3); nothing reaches 39 right.

## Outlier units by two-way reliance (pre-registered 2026-12-12, before any code or run)

User request 2026-12-12: try the plan doc's proposal "Proposed: edit only the outlier units". Turn down only units whose
effect on the answer stands out from the prompt's own units, turn up only units that stand out the other way, and leave
a prompt with no such unit alone. Same runner, prompt, decoding (64 tokens, first non-empty line), margin and scoring as
the MuSiQue runs. Numbers only. Script `m7_olmo_outlier.py`, output `out_outlier/`.

**Items: all 254 dev items (126 right, 128 wrong).** The proposal's test counts right and wrong prompts that get any edit
(whether the rule acts as a gate), so right items are included, against the user's wrong-only rule of 2026-12-12; this is
flagged to the user and the right items can be dropped from the report.

**Units:** the 20 paragraphs ("Document i: title\ntext"), the proposal's MuSiQue setting. Instruction and question are
never units.

**Signal: two-way reliance.** For each unit, the draft (the baseline answer) is teacher-forced twice, with the unit's
attention logits shifted by -log κ and +log κ (κ = 4) in layers 24-36 (depth 0.375-0.5625), every head, every strictly
later query. With l0 the unedited draft log p: r_u = (l_up - l_down) / 2, c_u = (l_up + l_down) / 2 - l0.
z_u = (r_u - med(r)) / (1.4826 MAD(r)) over the prompt's units (MAD floored at 1e-6).

**Outliers.** O (overshadowers): z_u >= z0 and r_u >= 0.3 nats, at most 2 by |z|; E (overshadowees): z_u <= -z0 and
r_u <= -0.3, at most 1. z0 = 3.5 and 2.5. O and E both empty: no edit (answer = draft).

**Edits (all layers and heads, every strictly later query, prompt and generated).**
- Hard: log α = -log 10 on O's keys, + log 2 on E's keys; nothing else.
- Steep sigmoid: every unit with |r_u| >= 0.3 gets log α_u = -B σ(k(z_u - z0)) + B_up σ(k(-z_u - z0)), B = log 10,
  B_up = log 2, k = 4; no cap on the number of units.
- Unrequested check (on top of each): drop from O a unit whose mean question-read share (b, p56 Capture, layers 0-15)
  is at or above the region average (1 / region size). It can still be in E. For the sigmoid, the down part of such a
  unit is set to 0.
- Not in this round: the licence veto (the OLMo unit-gate probe needs its own reading pass and prompt format).
- Arms: z0 {3.5, 2.5} x {hard, sigmoid} x {without, with the unrequested check} = 8.

**Reported.** Per arm: prompts edited, right and wrong (the gate check); on wrong items fixed / changed but still wrong /
unchanged; on right items broken; margin change on wrong items (95% cluster bootstrap, 2,000, seed 0, final-hop
clusters). Where O and E land: on wrong distractor-source items, O in a paragraph holding the wrong answer; E in a
supporting paragraph; on right items, O in a supporting paragraph (the proposal's main risk). The distribution of r and
c, and how often a supporting paragraph has c < 0. By cause label; the 5 confirmed cases.

**Prediction.** At z0 = 3.5, under half of prompts get any edit, and the edited shares of right and wrong prompts are
within 10 points of each other (no gate). On edited right prompts, O includes a supporting paragraph more than half the
time. Hard z0 = 3.5 fixes 5-15 wrong answers and breaks more right ones than it fixes. The sigmoid fixes at least as many
as the hard rule at the same z0. The unrequested check cuts right-prompt edits by under 20%. On distractor-source items, O
includes the borrowed paragraph on at least 40% of the edited ones.

**Compute.** About 40 reliance passes + 4 capture passes + plain + up to 8 edits per item at about 2.5K tokens: about
1.5 GPU-hours, two parts (2 h limit each).
- Code written after this entry: `m7_olmo_outlier.py`. CPU selftest passed 2026-12-12: the proposal's worked example
  (r 0.4 -> z 4.5 picked, r 0.25 -> z 1.1 not); the r_min floor, the caps (2 in O, 1 in E) and the unrequested drop; the
  sigmoid's stated values (α 0.96 at z0 - 1, 0.10 at z0 + 1, untouched below r_min); 2 items end to end (45 passes each);
  report dry run.
- Jobs (submitted 2026-12-12 on the user's request to try the rule): run parts 55486442, 55486443 -> report 55486444 (afterany).

### Outlier-unit result (2026-12-12; jobs 55486442, 55486443 (27 min each), 55486444; `out_outlier/report.md`)

- 254 items; plain = baseline 254/254. |r| >= 0.3 nats on 3.9% of paragraphs; median r and c about 0.
- **Gate check:** prompts edited, right / wrong: hard z0 3.5 43/126 (34%) / 48/128 (38%); every arm 33-36% / 36-41%.
- Wrong fixed / changed, still wrong / unchanged; right broken; net: hard z0 3.5 11 / 30 / 87, 28, -17; with the unrequested
  check 11 / 27 / 90, 26, -15; hard z0 2.5 12 / 31 / 85, 29, -17; with the check 12 / 28 / 88, 26, **-14**; the sigmoids
  10-11 fixed, 25-28 broken. Fixed / broken = 0.39-0.46, the highest of any MuSiQue arm (k1 α 0.5 0.29, option 2 λ 1 0.34).
- Where O lands: on edited wrong distractor-source items it holds the borrowed paragraph 10/11 (hard 3.5); on edited right
  items it includes a supporting paragraph 28/35. E is a supporting paragraph on 16/34 edited wrong items.
- 5 confirmed cases: 3 get an edit and all 3 are fixed (Elizabeth Berg, Cadore 33, Princeps Pastorum). Greyhound has
  z +13.5 on the borrowed paragraph but r 0.14 < r_min; Ten High has no outlier.
- Exploratory, offline on the stored r, c: O's r and c do not separate right prompts' outliers (r median +0.65, c -0.42)
  from borrowed ones on wrong prompts (+0.68, -0.21). Lowering r_min to 0.1 / 0.05 edits right 60 / 71 and wrong 76 / 92
  prompts, gives 4 of 5 confirmed cases an overshadower, and keeps O on the borrowed paragraph 20/21 / 23/24.
- Prediction, scored: under half edited, right and wrong within 10 points right; O on a supporting paragraph on most edited
  right prompts right (80%); hard z0 3.5 fixes 5-15 and breaks more than it fixes right (11, 28); sigmoid >= hard wrong (by 1);
  the unrequested check cuts right edits by under 20% right (43 -> 41); O holds the borrowed paragraph on >= 40% right (91%).

## Combinations: outlier or soft selection x heads x magnitude (pre-registered 2026-12-15, before any code or run)

User request 2026-12-15: test combinations of what has worked: {outlier rule, soft extreme scaling} + suppress
overshadowers and amplify overshadowees + edit only selected heads + larger attention-scaling magnitude (power or log).
User decisions: the outlier rule uses **clause units**, **no cap** on the number of outliers (every outlier is scaled), and
the run is on the **128 wrong items only**. Same runner, prompt, decoding (64 tokens, first non-empty line), margin and
scoring as the MuSiQue runs. Numbers only. Script `m8_olmo_combo.py`, output `out_combo/`.

**Stage 1, signal (GPU).** For every clause unit (`m5_olmo_amp.unit_tokens`: document titles and clauses; question never a
unit), the proposal's two-way reliance: the draft teacher-forced with the clause's attention logits -log 4 and +log 4 in
layers 24-36 (depth 0.375-0.5625), every head, every strictly later query; r = (l_up - l_down) / 2, c = (l_up + l_down) / 2
- l0. Also the question-read share b (p56 Capture, layers 0-15) per clause: "requested" if its mean share is at or above
1 / region size. About 434 passes per item.

**Stage 2, edits (GPU).** Both directions in every arm.
- **Selection (2).**
  - *Outlier rule on clauses:* z = (r - med r) / (1.4826 MAD r) over the prompt's clauses (MAD floored at 1e-6).
    O = every clause with z >= 3.5 and r >= 0.1 nats and not requested; E = every clause with z <= -3.5 and r <= -0.1.
    No cap. Unit weight w = 1. O and E both empty: no edit.
  - *Soft extreme scaling, p = 8:* the targeted run's selection unchanged (tracer kappa effects stored in `out_amp`,
    m = min(|d_down|, |d_up|), w = (m / item max m)^8 over classified clauses; overshadowees amplified, overshadowers
    suppressed).
- **Heads (3): all; top 256; top 64** of 2,560 (layer, head) pairs. One set per direction, from a capture pass on the item:
  for O, the heads with the largest sum over O's clauses of w x direct answer supply from the clause; for E, the largest
  |sum over E's clauses of w x supply|. A head outside a direction's set is untouched by that direction.
- **Magnitude (4)**, per edited clause with weight w (outlier w = 1):
  - additive: suppress logit + w log 0.1, amplify + w log 2 (every strictly later query);
  - additive strong: suppress + w log 0.01, amplify + w log 4;
  - power: post-RoPE keys x 0.1^w (suppress) and x 3^w (amplify), every query that sees them (the tracer's kappa);
  - log: suppression by the log soft cap (round 3: φ(A) = c ln(1 + A / c), c the prompt's ordinary read of the
    suppressed tokens, per head) on the suppressed clauses (for soft p = 8, those with w >= 0.5), amplification additive
    + w log 2.
- **Arms:** 2 x 3 x 4 = 24, plus soft p = 8's original arm from the targeted run (kappa 1 - 0.7w / 1 + 2w on all heads),
  rerun as a reproduction check.

**Reported.** Per arm: fixed / changed but still wrong / unchanged of 128; margin change (95% cluster bootstrap, 2,000,
seed 0, final-hop clusters); prompts edited; clauses edited per prompt. Comparisons: heads at each magnitude and rule;
magnitude at each head setting and rule; rule at each setting. Where O and E land (O in a paragraph holding the wrong
answer, E in a supporting paragraph). By cause label; the 5 confirmed cases. Offline, from stage 1: how many clauses the
outlier rule selects at r_min 0.05, 0.1 and 0.2. References from earlier records: paragraph-level outlier rule (hard
z0 2.5 + check, 12 fixed), soft p = 8 (21), option 2 λ 1 (28), gold supporting x3 (39).

**Prediction.** The clause-level outlier rule edits at least 60% of wrong prompts, with a median of 1-4 clauses in O and E
together. At additive strength, 64 heads fix fewer than all heads; at power and strong additive, 256 heads fix at least as
many as all heads. Strong additive and power on all heads change the most answers. Log and additive standard fix within 3
of each other. The best arm fixes 20-30; none reaches 39. The reproduction arm matches the targeted run on all 128.

**Compute.** Stage 1: about 128 x 434 passes, two parts (4 h limit). Stage 2: about 30 passes per item, one job (1.5 h),
after stage 1 (afterok). CPU report after stage 2 (afterany).
- Code written after this entry: `m8_olmo_combo.py`. CPU selftest passed 2026-12-15 on a tiny random OLMo-3: with all
  heads the new attention function equals the earlier per-token logit edit, key scaling and log cap (|d| 0); head-
  restricted mixtures (bias down + bias up on different heads; key down + bias up; log cap down + bias up on overlapping
  heads; key down + key up) equal an explicit-weights reference (|d| <= 2e-6; the reference ran in 1,056 attention calls,
  and every mixture moves log p); the uncapped outlier rule with its r_min floor and unrequested drop on a hand-made case;
  2 wrong items end to end through both stages. Implementation detail: soft p = 8 clauses with w < 1e-3 are left out
  (their scaling is below 0.2%).
- Jobs (submitted 2026-12-15 on the user's request): signal parts 55797682, 55797683 -> edit 55797684 (afterok) -> report 55797685 (afterany).
- **Cancelled before any job started (2026-12-15, user):** jobs 55797682-55797685 were still queued (cluster maintenance
  2026-12-15 05:00 to 12-17 23:59) and were cancelled. The user will run the experiment on another cluster. Nothing in
  this section has run. Portability change, no design change: the MuSiQue scripts read the phase0 path from
  `SELFEDIT_PHASE0` (default unchanged). Bundle: `/blue/schroedern/mariey.upenn/export/combo_bundle_2026-12-15.tar.gz`
  (sha256 in the `.sha256` file next to it; instructions in its `README_COMBO.md`). Its selftest was rerun from the
  bundle's own copies of the code and passed.
- **Run on nlpgpu (2026-12-15, user's request), no design change.** Only 48 GB A6000s there, so OLMo-3.1-32B bf16 is
  split over 2 GPUs per job (device_map auto, MAXMEM 44GiB); job files `slurm/combo_{selftest,signal,edit,report}.sbatch`,
  env `slurm/env.sh` (selfedit's torch 2.13 / transformers 5.19 venv, `SELFEDIT_PHASE0` = nlpgpu phase0). Stage 1 in 8
  parts. Portability change: `edit` takes optional `--part/--nparts` (default 1 = the single job, `records.jsonl`; more
  parts write `records.partN.jsonl`, and the report reads all `records*.jsonl`); stage 2 in 4 parts. Backup of the
  pre-port script: `m8_olmo_combo.py.bak_hpg`. Read first: "Plain = baseline on N" (stored baseline answers are B200 bf16)
  and "Reproduction ... N/128".
  Jobs: selftest 187955 -> signal 187956-187963 (afterok) -> edit 187964-187967 (afterok) -> report 187968 (afterany).

### Combinations result (2026-12-15, nlpgpu; jobs 187955-187968; `out_combo/report.md`, check `posthoc/combo_check.md`)
Selftest PASS. Stage 1: 8 parts, 3 h 11 min - 4 h 23 min each on 2 x A6000; stage 2: 4 parts, 51-59 min. 128/128 items.
- Hardware checks. Plain = baseline on 123/128; one of the 5 (3hop2__92991, '2014' -> '2015') is right unedited and is
  counted fixed in 14 arms; excluding the 5 lowers any arm by at most 1. Reproduction 109/128 identical answers; the 19
  mismatches are decode drift with margins within 1.1 nats; fixed 20 (targeted run 21; 20 shared, 1 lost).
- Fixed of 128 (outlier / soft p8), heads all, 256, 64:
  additive 17/12, 20/11, 22/10; strong 17/15, 19/13, 20/13; power 17/17, 20/16, 23/18; log 17/12, 20/11, 22/11.
  Best arm outlier | 64 heads | power 23 (64 changed but still wrong); outlier | 64 heads | additive 22 (46). The outlier rule fixes at least as
  many as soft p8 in every cell. Union over the 24 arms 40; fixed in all 12 outlier arms 6.
- Selection: outlier rule edits 96/128 prompts (r_min 0.1), median 2 clauses; 25% of suppressed clauses lie in a
  paragraph holding the wrong answer, 42% of amplified clauses in a supporting paragraph (soft p8: 40%, 45%).
- Predictions: outlier edits >= 60% (75%) MET; median 1-4 clauses (2) MET; additive 64 < all heads: soft MET, outlier NOT
  (22 vs 17); power / strong 256 >= all: outlier MET, soft NOT (16 vs 17, 13 vs 15); power on all heads changes the most
  MET, strong additive NOT (power at every head setting changes more); log vs additive within 3 MET (within 1); best
  20-30 (23) MET, none reaches 39 MET; reproduction on all 128 NOT MET (109; decode drift).

## Option 2 on selected heads (pre-registered 2026-12-15, before any code or run)

User request 2026-12-15, after the comparison of option 2 λ 1 attention with clause outlier | 64 heads | power
(`posthoc/combo_vs_o2.md`): run option 2 restricted to selected heads, on all 254 items. Question: does restricting option
2's graded suppression to the heads that carry the suppressed tokens' answer supply keep its fixes while breaking fewer
right answers? Same items, baseline status, runner, prompt, decoding (64 tokens, first non-empty line), margin and scoring
as the global-edit run. Numbers only. Script `m9_olmo_o2heads.py`, output `out_o2heads/`, run on nlpgpu (2 x A6000 per job).

**Weights (unchanged from option 2).** Signals as `m4_olmo_global.run_item`: capture pass, self-query subject; for region
tokens outside the subject, z_t = (s share - b share) x region size, α_t = exp(-λ max(0, z_t - 1)); subject and
non-region tokens α = 1. λ in {0.3, 1}. Edit: + log α_t on token t's attention logits, every strictly later query
(prompt and generated), in the selected heads only.

**Heads (3): all; top 256; top 64** of 2,560 (layer, head) pairs, one set per item from the capture pass: the heads with
the largest sum over edited tokens of (z_t - 1)+ x direct answer supply from token t (`cap["AV"]`, signed; largest
positive). The ranking does not depend on λ, so both λ use the same set. A head outside the set is untouched. Prompts
with no token α < 1: no edit.

**Arms:** 2 λ x 3 head settings = 6. The all-heads arms re-run the global run's o2 l0.3 attn and o2 l1 attn (B200) as a
reproduction check.

**Reported.** Per arm: accuracy, fixed (of 128 wrong), broken (of 126 right), net, answers changed, fixed / broken,
margin change on wrong items (95% cluster bootstrap, 2,000, seed 0, final-hop clusters). Plain = baseline count;
all-heads arms = global run answers count. By cause label; the 5 confirmed cases. Head sets: share of the selected heads
by depth quarter. Reference rows from earlier records: o2 l0.3 attn 17 / 71, o2 l1 attn 28 / 82 (-54); best net so far
k1 α 0.5 (-10); clause outlier | 64 heads | power 23 fixed (wrong items only).

**Prediction.** At each λ, 64 heads break fewer right answers than all heads, and 256 heads lie between (in breaks).
At λ 1, 64 heads fix at least 15 and break fewer than 50. Fixed / broken is higher on 64 heads than on all heads at both
λ. No arm reaches net >= 0; the best selected-heads arm has net better than -30. The all-heads arms reproduce the global
run's answers on at least 85% of items.

**What counts as clear-cut, and what follows.**
- *Selected heads help:* a selected-heads arm has net >= -10 (the best so far) with at least 15 fixed. Next: combine
  option 2's score with the clause outlier selection on that head setting (items 1-2 of the comparison).
- *Selected heads only shrink the edit:* breaks and fixes fall together (fixed / broken within 0.1 of all heads). Next:
  selection, not scope, is the lever; go to the combined selection on all heads.
- *Anything else* (e.g. fewer breaks but net still below -30): report, no expansion without the user.

**Compute.** Per item: full pass, capture (2), self-query, plain, 6 edited generations, about 3 h on one GPU pair for
254 items; four parts (12 h limit) and a CPU report (afterany).
- Code written after this entry: `m9_olmo_o2heads.py`, `slurm/o2heads_{selftest,run,report}.sbatch`. CPU selftest
  passed 2026-12-15 (job 188238) on a tiny random OLMo-3: all heads equals option 2's VecEdit (|d| 0); top-k ranking by
  weighted signed supply on a hand-made case; selected heads move log p and differ from all heads, an empty set is a
  no-op; 2 items end to end (10 passes each). Implementation detail: log α is floored at log 1e-300 (the global run let
  float32 α underflow to 0, i.e. -inf; both remove the token).
- Jobs (submitted 2026-12-15 on the user's request): run parts  188239 188240 188241 188242 -> report 188243 (afterany).

### Option 2 on selected heads: result (2026-12-15, nlpgpu; jobs 188238-188243; `out_o2heads/report.md`, check `posthoc/o2heads_check.md`)
Parts 44-47 min each on 2 x A6000. 254/254 items. Plain = baseline on 244 (4 right items are wrong unedited, 1 wrong item
right); excluding the 10 moves any net by at most 3. Reproduction: all-heads arms = global run on 237 (λ 0.3) and 230 (λ 1).
- Fixed / broken / net: λ 0.3 all 18 / 72 / -54, 256 18 / 53 / -35, 64 17 / 50 / **-33**; λ 1 all 29 / 80 / -51,
  256 22 / 64 / -42, 64 21 / 63 / -42. Fixed / broken: λ 0.3 0.25 -> 0.34 (64); λ 1 0.36 -> 0.33.
- Paired: λ 0.3, 64 heads keep 10 of all heads' 18 fixes and add 7; breaks 50, of which 46 shared with all heads.
  λ 1: 15 of 29 fixes kept; breaks 63, 53 shared.
- Selected heads sit late (about 85% in layers 32-63). Every selected-heads arm fixes all 5 confirmed cases, including
  Greyhound (all heads at λ 0.3 misses it).
- Predictions: 64 < all heads in breaks, 256 between MET (both λ); λ 1 64 heads fix >= 15 MET, break < 50 NOT (63);
  fixed / broken higher on 64 at both λ NOT (λ 0.3 yes, λ 1 no); no net >= 0 MET; best selected-heads net better than -30
  NOT (-33); reproduction >= 85% MET (93%, 91%).
- Clear-cut rule: no arm reaches net >= -10; fixed / broken is within 0.1 of all heads at both λ (0.09, 0.03), so the
  pre-registered reading is *selected heads only shrink the edit*; at λ 0.3 the shrink falls mostly on breaks (72 -> 50
  with fixes 18 -> 17), which is the borderline case. Next by the rule: selection, not scope (combined selection).

## Clause outlier rule at option-2 strength (pre-registered 2026-12-15, before any code or run)

User request 2026-12-15: option 2 λ 1 suppresses far harder than the clause outlier arms; try clause outlier | 64 heads |
power with exponential or power strength. Offline check (`posthoc/strength_check.py`, stored signals only): option 2 λ 1
gives the strongest token per prompt a median logit shift of -36 nats (min α 1.5e-16); the combo arms went to -2.3
(additive), -4.6 (strong) or keys x 0.1 (power). The outlier clauses have |z| p10 / p50 / p90 3.7 / 7.3 / 49.6, so
option 2's own form α = exp(-(z - 1)) on them gives -2.7 / -6.3 / -48.6 nats. Power cannot go further: keys x 0 sets a
logit to 0, which is not removal, so the stronger end is exponential (graded by z) and full removal.

**Fixed.** Stage-1 signals, outlier selection (z0 3.5, r_min 0.1, unrequested check, no cap) and head sets (64 and all,
per direction, w = 1) exactly as the combo run (`out_combo/signal.part*.jsonl`); 128 wrong items only (no signal exists
for the right items, so no break counts). Same runner, prompt, decoding, margin and scoring. Script
`m10_olmo_strength.py`, output `out_strength/`, nlpgpu 2 x A6000 per job.

**Arms (5 per head setting x {64, all} = 10).** Suppression of O clauses / amplification of E clauses:
- *exp + power*: logit - (z - 1) on O (every strictly later query) / keys x 3 on E (as the combo power arm);
- *removal + power*: logit - 10^4 on O / keys x 3 on E;
- *exp + exp*: logit - (z - 1) on O / logit + (|z| - 1) on E;
- *exp, suppress only*: logit - (z - 1) on O / E untouched (option 2's direction);
- *power (rerun)*: keys x 0.1 on O / keys x 3 on E, the combo arm rerun as a same-hardware reproduction check.

**Reported.** Per arm: fixed / changed, still wrong / unchanged of 128; margin change (95% cluster bootstrap); prompts
edited; overlap of fixes with option 2 λ 1 attention (out_global) and with the combo arm; the 18 fixes option 2 makes and
the combo arm misses (`posthoc/combo_vs_o2.md`): how many each arm recovers; by cause label; the 5 confirmed cases.

**Prediction.** exp + power and removal + power at 64 heads fix within 4 of the combo arm's 23 (19-27). exp + exp
changes the most answers and fixes no more than 15 (copying from amplified clauses). exp suppress only fixes 8-20.
No arm recovers more than 6 of the 18. The rerun matches the combo arm's answers on at least 120 of 128.

**What counts as clear-cut, and what follows.**
- *Strength explains the gap:* a 64-heads arm fixes >= 28 (option 2's count). Next: run that arm and the combo arm on
  the 126 right items (stage 1 there first) to see whether it pays in breaks.
- *Strength does not explain it:* every arm at 64 heads fixes <= 27 and recovers <= 6 of the 18. The gap is selection and
  coverage (6 of the 18 prompts get no outlier edit); next step is the combined selection, as planned.

**Compute.** Per item: full pass, capture, plain, 10 edited generations; 128 items in 4 parts, about 30 min each; CPU
report (afterany).
- Code written after this entry: `m10_olmo_strength.py`, `slurm/strength_{selftest,run,report}.sbatch`. CPU selftest
  passed 2026-12-15 (job 188246): power (rerun) equals the combo power arm (|d| 0); exp suppression equals a bias of
  -(z - 1) and suppress-only drops amplification; removal at -1e4 equals -1e9; exp + exp components as specified; 2 wrong
  items end to end from the stored signals.
- Jobs (submitted 2026-12-15 on the user's request): run parts  188247 188248 188249 188250 -> report 188251 (afterany).

### Strength result (2026-12-15, nlpgpu; jobs 188246-188251; `out_strength/report.md`, `posthoc/strength_same.md`)
Parts 23-33 min. 128/128 wrong items; plain = baseline 123. Reproduction: power (rerun) = combo arm on 128/128 (64 and all heads).
- Fixed (64 heads / all heads): exp + power 23 / 16; removal + power 23 / 15; exp + exp 20 / 10; exp suppress only
  14 / 12; power (rerun) 23 / 17. Of option 2's 18 own fixes, every arm recovers 0 (64 heads) or at most 1 (all heads).
- At 64 heads, exp and removal give the power arm's answer on 124 and 123 of 128 (median margin difference 0.01 nats):
  keys x 0.1 on those heads already acts like removal there, so the earlier "power is weaker than -4.6 nats" reading was
  wrong for these heads. Suppression alone changes the answer on 51 of the 72 prompts that have a suppressed clause.
- Predictions: exp + power and removal + power 19-27 MET (23, 23); exp + exp changes the most and fixes <= 15 MET on all
  heads (85 changed, 10 fixed), NOT on 64 heads (65 changed, tied with removal; 20 fixed); suppress only 8-20 MET (14, 12);
  no arm recovers > 6 of the 18 MET (max 1); rerun >= 120 MET (128).
- Clear-cut rule: every 64-heads arm fixes <= 27 and recovers <= 6 of the 18, so *strength does not explain the gap*;
  pre-registered next step: selection and coverage (combined selection).

## Amplification variants for the clause outlier rule (pre-registered 2026-12-15, before any code or run)

User request 2026-12-15, after the offline diagnosis (`posthoc/outlier_diag.md`, `posthoc/subject_amp.md`): of the 64
answers clause outlier | 64 heads | power changes to another wrong answer, 39 are copied from an amplified clause, 26 of
them outside the supporting paragraphs. Amplified clauses are in a supporting paragraph 54% of the time at rank 1 (most
negative z on the prompt) and 27% at rank 4+, 55% at |z| >= 12 and 32% at |z| 3.5-6. The user asks for five arms on that
approach: suppression only (control); the clause amplification swapped for a boost of the question's subject at x3 and
x1.5; a mass-matched redirect onto the question's subject; amplification of the single strongest clause only;
amplification only at |z| >= 12.

**Fixed.** Stage-1 signals, outlier selection (z0 3.5, r_min 0.1, unrequested check, no cap) and the suppression exactly as
the combo arm clause outlier | 64 heads | power (`out_combo/signal.part*.jsonl`): post-RoPE keys of every O clause x 0.1
in the 64 (layer, head) pairs with the largest direct answer supply from the O clauses (cap["AV"]). Clause amplification,
where kept, is keys x 3 in the top 64 pairs by |supply| from the amplified clauses, recomputed from the clauses each arm
amplifies. 128 wrong items only (no signal on the right items, so no break counts). Same runner, prompt, decoding (greedy,
first non-empty line), margin and scoring. Script `m11_olmo_amprules.py`, output `out_amprules/`, nlpgpu 2 x A6000/job.

**Question subject (new).** The subject used so far comes from a self-query that sees the documents, so the model names
the entity it has resolved: it lies in the question on only 40 of 128 wrong items (19 times it is the wrong draft itself;
`posthoc/subject_in_q.py`). Here the same SELFQ prompt (m3) is given the question alone (24 greedy tokens), and its reply
is located in the question's span of the prompt, exactly, then case-insensitively. The subject tokens are the prompt
tokens overlapping that span. Not found (or empty) -> no subject on that item: the subject arms are then the
suppression-only control there. Reported: items with a subject, its text, its token count.

**Arms (7, all at 64 heads; O = suppressed clauses, E = amplified clauses).**
- *power (rerun)*: the combo arm (O keys x 0.1, all E clauses keys x 3); same-hardware reproduction.
- *suppress only* (control): O keys x 0.1; no amplification.
- *subject x3* / *subject x1.5*: O keys x 0.1, plus keys x 3 (x 1.5) on the question-subject tokens in the top 64 pairs by
  |supply| from those tokens; no clause amplification.
- *subject redirect* (mass-matched): in the O head set only, for every query that can see a subject token: O tokens get
  exactly their probability under the control; the attention mass this removes, M = sum over O of (plain p - control p),
  is added to the subject tokens in proportion to their plain attention; every other token keeps its plain probability
  (row still sums to 1). Queries that see no subject token, and items with no subject, get the control. No O clause ->
  no edit. Same strength as the suppression by construction; no free parameter.
- *top-1 amplification*: O keys x 0.1, plus keys x 3 on the single E clause with the most negative z.
- *amplify |z| >= 12*: O keys x 0.1, plus keys x 3 on the E clauses with z <= -12 only.

**Reported.** Per arm: fixed / changed, still wrong / unchanged of 128; margin change (95% cluster bootstrap); prompts
edited; fixes shared with, gained over and lost against power (rerun); changed answers copied from an amplified clause (or
from a clause containing the subject); by cause label; the 5 confirmed cases; for the redirect, the median mass moved per
item at the answer's first token (read off the selected heads).

**Prediction.** Rerun = combo arm on >= 120 of 128. Suppress only fixes 12-18 with 30-45 changed, still wrong (exp
suppression alone gave 14 fixed / 37 changed, and exp acts like power on these heads). Top-1 amplification fixes 20-24
with 50-60 changed; |z| >= 12 fixes 18-23 with 45-58 changed. Subject x3 fixes 14-22; x1.5 lies between suppress only and
x3. The redirect is within 3 fixes of suppress only (it differs only at queries from the subject on, i.e. the end of the
question and the answer).

**What counts as clear-cut, and what follows.** Reference: power (rerun), expected 23 fixed / 64 changed.
- *A variant beats the current arm* if it fixes >= 22 and has <= 54 changed, still wrong (10 fewer). Next: that variant,
  the current arm and suppress only on the 126 right items (stage-1 signal there first) to count breaks.
- *Amplification earns its place* only if an amplifying arm fixes >= 3 more than suppress only; otherwise suppression
  alone is the simpler candidate to carry to the right items.
- *The question-subject boost helps* if subject x3, x1.5 or redirect fixes >= suppress only + 3; otherwise it adds nothing
  on the wrong items.
- If no variant beats the current arm, the current arm and suppress only go to the right items.

**Compute.** Per item: full pass, capture, plain, question self-query, 7 edited generations; 128 items in 4 parts, about
30-40 min each; CPU report (afterany). CPU selftest first (tiny random OLMo-3): rerun = combo arm; the redirect's
explicit attention equals SDPA when forced to the control; redirect rows sum to 1, O entries equal the control, other
entries equal plain, subject gain equals M; 2 items end to end.
- Code written after this entry: `m11_olmo_amprules.py`, `slurm/amprules_{selftest,run,report}.sbatch`. CPU selftest
  passed 2026-12-15 (job 188313): redirect rows sum to 1, O entries = control, others = plain, subject gain = M, rows that
  see no subject = control; the explicit redirect path forced to the control equals SDPA keys x 0.1 (|d| 0; the control
  itself moves log p by 0.012 against plain, `posthoc/m11_ctrl_check.py`); rerun = combo power arm and suppress only =
  its O part (|d| 0); arm components as specified; 2 wrong items end to end (the tiny random model finds no subject, so
  the subject arms are exercised by the unit checks only).
- Jobs (submitted 2026-12-15 on the user's request): run parts 188316 188317 188318 188319 -> report 188320 (afterany).

### Amplification-variant result (2026-12-15, nlpgpu; jobs 188313-188320; `out_amprules/report.md`)
Parts 23-26 min. 128/128 wrong items; plain = baseline 123. Reproduction: power (rerun) = combo arm on 128/128. Question
subject located on 125 of 128 (median 6 tokens, max 24; often a descriptive phrase, e.g. "the author of Novum Organum").
- Fixed / changed, still wrong / unchanged: power (rerun) 23 / 64 / 41; suppress only 14 / 37 / 77; subject x3 18 / 80 /
  30; subject x1.5 14 / 63 / 51; subject redirect 15 / 38 / 75; top-1 amplification 21 / 67 / 40; amplify |z| >= 12
  19 / 52 / 57. Gained / lost against the rerun: 3/12, 7/12, 3/12, 3/11, 3/5, 4/8.
- Changed answers copied from an amplified clause: rerun 39, top-1 35, |z| >= 12 25. Redirect moves a median 0.039 of a
  selected head's attention onto the subject at the last prompt row (p10 0.010, p90 0.086) on the 69 items it acts on.
- Confirmed cases (5): rerun 3, subject x3 4 (the only arm to fix Greyhound / Toronto and the Saints' fleur-de-lis),
  top-1 0, |z| >= 12 1, others 2.
- Predictions: rerun >= 120 MET; suppress only 12-18 fixed / 30-45 changed MET (14 / 37); top-1 20-24 fixed MET (21),
  50-60 changed NOT MET (67); |z| >= 12 18-23 / 45-58 MET (19 / 52); subject x3 14-22 MET (18); x1.5 between suppress
  only and x3 MET only at the edge (14, equal to suppress only); redirect within 3 of suppress only MET (15).
- Clear-cut rule: no variant fixes >= 22 with <= 54 changed (top-1 21 / 67; |z| >= 12 19 / 52), so *no variant beats the
  current arm*. Amplifying arms fix >= suppress only + 3 (23, 21, 19, 18), so *amplification earns its place*. Subject x3
  fixes 18 >= 17, so by the rule *the question-subject boost helps*, at the cost of the most changed answers (80) and an
  edit on every prompt; x1.5 and the redirect do not. Pre-registered next step: the current arm and suppress only on the
  126 right items (stage-1 signal there first).

## Entity-filtered amplification and a self-check (pre-registered 2026-12-15, before any code or run)

User request 2026-12-15 after the refinement survey (`posthoc/refine_survey.md`, stored records only). Across 58 stored
arms, 15-32% of changed answers are right, while 68 of the 128 wrong items are fixed by at least one arm. Two gold-free
signals stood out on the stored clause outlier selection: (a) amplified clauses whose paragraph contains the entity the
model names when it sees the documents (the self-query subject of m3/m4, stored in `out_o2heads`) are in a supporting
paragraph 75% of the time, against 28% otherwise; prompts where every amplified clause passes fixed 11 of 20 under the
current arm, prompts where none passes 6 of 43; (b) agreement between different edits raises precision (7 of 11 when the
current arm and subject x3 agree). These are post-hoc on the same items; this entry tests them. Also noted: the stored
additive arm (outlier | 64 heads | additive: bias log 0.1 on O, log 2 on E) gave 22 fixed / 46 changed, still wrong,
which already meets the previous entry's "beats the current arm" bar.

**Fixed.** Stage-1 signals, outlier selection (z0 3.5, r_min 0.1, unrequested check, no cap) and per-direction head sets
of 64 by direct answer supply exactly as the combo run (`out_combo/signal.part*.jsonl`, `C8.head_sets`, w = 1); the
amplified head set is recomputed from the clauses an arm keeps. 128 wrong items only; same runner, prompt, decoding,
margin and scoring. Script `m12_olmo_filter.py`, output `out_filter/`, nlpgpu 2 x A6000 per job.

**Entity filter.** Named entity = the stored self-query subject from `out_o2heads/records.part*.jsonl` (self-query on the
full prompt, documents included) when `subject_src == "selfq"` (121 of 128 wrong items); none otherwise. An amplified (E)
clause is kept if the normalised entity is a substring of the normalised title + text of the clause's paragraph. No
entity -> no E clause kept. Suppression is untouched by the filter.

**Arms (4, all at 64 heads).**
- *additive (rerun)*: bias log 0.1 on O tokens (strictly later queries), log 2 on all E tokens; the combo additive arm
  rerun (reference and reproduction check).
- *additive, filtered*: as above, E restricted to entity-filtered clauses.
- *power, filtered*: keys x 0.1 on O, keys x 3 on entity-filtered E (the current arm with the filter).
- *additive, filtered + self-check*: when additive, filtered changes the answer, the unedited model is shown the
  documents, the question and the two candidates (unedited answer, edited answer) and asked which the documents support
  (reply A or B; greedy, 4 tokens; both orders). The edited answer is kept only if it is chosen in both orders; otherwise
  the unedited answer stands.

Prompt for the check (documents in m0.build_prompt's format):
"# Documents\n\n{docs}\n\n# Question\n\n{question}\n\n# Candidate answers\n\nA: {a}\nB: {b}\n\nWhich candidate answer
do the documents support as the answer to the question? Reply with the single letter A or B and nothing else." Candidates
truncated to 200 characters. Unparseable reply = not chosen.

**Reported.** Per arm: fixed / changed, still wrong / unchanged of 128; precision (fixed / changed); margin change (95%
cluster bootstrap; for the check arm, the margin of whichever answer stands); prompts edited; amplified clauses kept by
the filter and their share in supporting paragraphs; gained / lost against additive (rerun) and against the current arm
(out_combo power); by cause label; the 5 confirmed cases. For the self-check: on additive, filtered's changed answers,
accepted right / accepted wrong / rejected right / rejected wrong; order consistency. As a diagnostic only (not an arm),
the same check is also recorded on the changed answers of additive (rerun) and power, filtered.

**Prediction.** Rerun = combo additive arm on >= 120 of 128. Additive, filtered: 17-22 fixed, 28-42 changed, still wrong.
Power, filtered: 17-23 fixed, 38-55 changed. The self-check keeps 60-90% of additive, filtered's fixes and rejects 40-70%
of its wrong changes; the order-consistent rate is >= 70%.

**What counts as clear-cut, and what follows.** References: additive (rerun) about 22 / 46; current arm 23 / 64.
- *The filter helps* if additive, filtered (or power, filtered) has >= 10 fewer changed, still wrong than its unfiltered
  counterpart while losing <= 2 fixes. Then the filtered arm replaces it as the candidate for the right items.
- *The self-check helps* if it rejects >= half of additive, filtered's wrong changes while keeping >= 75% of its fixes.
  Then the self-check is applied to every candidate taken to the right items, where it is the guard against breaks.
- Neither: the additive arm (unfiltered) and suppress only go to the right items as they are.
- In every case the next step is the 126 right items (clause units and stage-1 signal there first), because no arm has
  a break count yet.

**Compute.** Per item: full pass, capture, plain, 3 edited generations, up to 6 two-order checks (2 prefills each);
128 items in 4 parts, about 25-35 min each; CPU report (afterany). CPU selftest first (tiny random OLMo-3): rerun =
combo additive arm (|d| 0); power, filtered with the filter disabled = combo power arm; the filter keeps exactly the
clauses whose paragraph contains the entity; check-prompt parse on A / B / junk; 2 items end to end.
- Code written after this entry: `m12_olmo_filter.py`, `slurm/filter_{selftest,run,report}.sbatch`. CPU selftest
  passed 2026-12-15 (job 188335): A/B parse; entity filter keeps exactly the E clauses whose paragraph holds the entity
  (none without an entity, O always); additive and unfiltered power equal the combo arms (|d| 0); 2 wrong items end to end
  (the self-check path ran on one).
- Jobs (submitted 2026-12-15 on the user's request): run parts 188336 188337 188338 188339 -> report 188340 (afterany).

### Entity-filter result (2026-12-15, nlpgpu; jobs 188335-188340; `out_filter/report.md`)
Parts 21-24 min. 128/128 wrong items; plain = baseline 123. Reproduction: additive (rerun) = combo additive arm on
128/128. Entity on 121 items. The filter keeps 68 of 235 amplified clauses (in a supporting paragraph: kept 75%, dropped
28%); prompts with an amplified clause 85 -> 42.
- Fixed / changed, still wrong / unchanged (precision): additive (rerun) 22 / 46 / 60 (32%); additive, filtered 17 / 38 /
  73 (31%); power, filtered 17 / 47 / 64 (27%); additive, filtered + self-check 9 / 10 / 109 (47%).
- Self-check on additive, filtered's 55 changed answers: accepted 8 right / 8 wrong, rejected 8 right / 31 wrong; both
  orders consistent on 34 of 55; no unparseable replies. Diagnostic on additive (rerun): accepted 9 / 14, rejected 12 / 31.
- Predictions: rerun >= 120 MET (128); additive, filtered 17-22 / 28-42 MET (17 / 38); power, filtered 17-23 / 38-55 MET
  (17 / 47); self-check keeps 60-90% of fixes NOT MET (8 of 16, 50%); rejects 40-70% of wrong changes NOT MET (31 of 39,
  79%, more than predicted); order consistency >= 70% NOT MET (62%).
- Clear-cut rule: the filter cuts 8 wrong changes (additive) and 17 (power) but loses 5 and 6 fixes, so *the filter does
  not help* (needed >= 10 fewer and <= 2 lost). The self-check rejects 79% of wrong changes but keeps only 50% of fixes,
  so *the self-check does not help* by the rule (needed >= 75% kept). Neither: per the rule, unfiltered additive and
  suppress only go to the 126 right items (clause units and stage-1 signal there first).

## Question boost alone (pre-registered 2026-12-16, before any code or run)

User request 2026-12-16: "Can just boosting attention to the question subject / the question itself produce a decrease
in error?" The only data so far are m11's subject arms, which boost the question subject on top of the clause outlier
suppression and only on wrong items (subject x3 18 fixed / 80 changed, still wrong, against suppress only 14 / 37). This
entry tests the boost with no other edit, on right and wrong items.

**Fixed.** All 254 dev items (126 right, 128 wrong). Same runner, prompt, decoding (64 tokens, first non-empty line),
margin and scoring as the MuSiQue runs. No reliance signal, no suppression. Script `m13_olmo_qboost.py`, output
`out_qboost/`, nlpgpu 2 x A6000 per job.

**Spans.**
- *Question subject*: m11's `question_subject` (the self-query SELFQ on the question alone, greedy 24 tokens, reply
  located in the question of the "# Question" section, exact then case-insensitive). Not located -> no edit (answer =
  draft) for the subject arms.
- *Whole question*: every token of the question text in the "# Question" section, question mark included.

**Edit.** Post-RoPE keys of the span x f, f = 1.5 or 3 (m11's subject boost, `C8.Comp("key")`), every query, in 64 heads:
the top 64 (layer, head) by |direct answer supply| of the span's tokens (`C8.head_sets` with the span as the one "up"
unit, from the plain pass's capture). Nothing else edited.

**Arms (4).** subject x1.5, subject x3, question x1.5, question x3. Primary: subject x3 (the boost that added fixes in
m11).

**Reported.** Per arm: wrong items fixed / changed, still wrong / unchanged (of 128); right items broken / changed but
still right / unchanged (of 126); net = fixed - broken; mean per-item net (+1 fixed, -1 broken, 0 otherwise) with a 95%
cluster bootstrap (2,000, seed 0, final-hop clusters); margin change on wrong items; by cause label; on wrong items, fixes
shared with m11's subject x3 (with suppression) and with suppress only. Subjects located, tokens per span.

**Prediction.** Subject located on >= 245 of 254. No arm has net > 0. Subject x3 changes 40-75% of answers on both right
and wrong items, fixes 8-18 and breaks 25-60. Subject x1.5 fixes 4-12 and breaks 10-35. Question x3 changes more answers
than subject x3.

**What counts as clear-cut, and what follows.**
- *Boosting alone reduces error* if the primary arm (or another arm) has net > 0 and the bootstrap CI of the mean
  per-item net lies above 0. Then the boost becomes a stand-alone candidate edit; the next step varies its head set (64 vs
  all) and factor on the same items.
- *Not clear-cut*: net > 0 with the CI including 0. No expansion until the judge-gated run below is read; the boost can
  be tried under that gate.
- *No*: net <= 0 for every arm. Boosting the question does not reduce error on its own; the boost is kept only as an
  add-on to suppression (m11) and is not taken further alone.

**Compute.** Per item: self-query, full pass, capture (2 passes), plain, 4 edited generations; 254 items in 4 parts,
about 25-35 min each; CPU report (afterany). CPU selftest first (tiny random OLMo-3): the subject arm with the span and
heads of m11's subject x3 minus suppression gives the same log p as building it by hand; the question span covers exactly
the question's characters; factor 1 = plain (|d| 0); 2 items end to end; report dry run.
- Code written after this entry: `m13_olmo_qboost.py`, `slurm/qboost_{selftest,run,report}.sbatch`. CPU selftest
  passed 2026-12-16 (job 188386): the question span is exactly the question's text and ends at the question's last
  token; boost() = m11's subject boost built by hand (same heads, |d| 0); factor 1 = plain (|d| 0); 2 items end to end;
  report dry run.
- Jobs (submitted 2026-12-16 on the user's request): run parts 188388 188390 188392 188394 -> report 188396 (afterany).

### Question-boost result (2026-12-16, nlpgpu; jobs 188386-188396; `out_qboost/report.md`)
Parts 33-34 min. 254/254 items; plain = baseline 244. Subject located on 250 (median 5 tokens); question median 20 tokens.
- Wrong fixed / changed, still wrong / unchanged; right broken / changed, still right; net (mean per-item net, 95% CI):
  subject x1.5 11 / 47 / 70; 26 / 22; -15 (-0.059, -0.104 to -0.015). Subject x3 14 / 69 / 45; 48 / 29; -34 (-0.134,
  -0.192 to -0.075). Question x1.5 5 / 44 / 79; 30 / 19; -25 (-0.098, -0.149 to -0.049). Question x3 16 / 56 / 56;
  43 / 28; -27 (-0.106, -0.171 to -0.041).
- Subject x3's 14 fixes are all among m11's subject x3 (with suppression, 18). Confirmed cases fixed: subject x3 3
  (fleur-de-lis, Mississippi, Toronto), question x3 3.
- Predictions: subject located >= 245 MET (250); no arm net > 0 MET; subject x3 changes 40-75% of answers on both MET
  (65% wrong, 61% right), fixes 8-18 MET (14), breaks 25-60 MET (48); subject x1.5 fixes 4-12 MET (11), breaks 10-35 MET
  (26); question x3 changes more answers than subject x3 NOT MET (72 vs 83 wrong, 71 vs 77 right).
- Clear-cut rule: net <= 0 for every arm, every CI below 0 -> *No*: boosting the question does not reduce error on its
  own; the boost is kept only as an add-on to suppression (m11) and is not taken further alone.

## Judge-gated paragraph outlier rule (pre-registered 2026-12-16, before any code or run)

User request 2026-12-16: gate the paragraph outlier rule with the model's own yes/no judgement of each candidate
paragraph, because the approach must be inference-time (no training, so no fitted probe). Basis: with gold labels as the
gate the rule went from 11 fixed / 26 broken to 9 / 1 (`posthoc/gates.md`, item-level skip); no gold-free signal tried so
far separates right from wrong items (AUC 0.42-0.55). In Agent Self-Editing the yes/no licence judge on OLMo-3.1-32B
reached AUROC 0.986 on single-hop prompts; MuSiQue is multi-hop, so a bridge paragraph supports the answer only through
an intermediate entity.

**Fixed.** All 254 dev items. Paragraph units and the stored stage-1 signal of the outlier run (`out_outlier/
records.part*.jsonl`: r, z, req per paragraph); selection = that run's *hard z3.5 unreq* arm (`m7.select`, z0 3.5,
r_min 0.3, unrequested check, O at most 2, E at most 1). Edit as that arm: attention logits - log 10 on O's tokens,
+ log 2 on E's tokens, every layer and head, every strictly later query (`M4.VecEdit`). Same runner, prompt, decoding,
margin and scoring. Script `m14_olmo_judge.py`, output `out_judge/`, nlpgpu 2 x A6000 per job.

**Judges (unedited model, all 20 paragraphs of every item).** Score s = P(yes) / (P(yes) + P(no)) at the first reply
position, P summed over the first token of "Yes", " Yes", "yes" (and "No", " No", "no"). Judged needed iff s >= 0.5.
- *In-context judge*: "# Documents\n\n{docs}\n\n# Question\n\n{question}\n\n# Task\n\nAnswering the question may take
  several steps, each using a fact from one document. Is Document {k} one of the documents needed to answer the
  question? Reply with Yes or No only." Documents in m0.build_prompt's format; one prefill of the shared prefix, then
  one short pass per paragraph from the cache.
- *Isolated judge* (the Self-Editing form, one paragraph at a time): "Here is a question: \"{question}\"\n\nHere is a
  document:\n\n{title}\n{text}\n\nAnswering the question may take several steps, each using a fact from one document.
  Does this document give a fact needed for one of those steps? Reply with Yes or No only."

**Arms (6).** O and E from the stored selection; a gate drops units from them, and an empty O and E means no edit.
- *ungated (rerun)*: O and E as selected (reproduction of the stored arm).
- *context judge, suppression gated*: O keeps only paragraphs judged not needed; E unchanged.
- *context judge, both gated* (primary): as above, and E keeps only paragraphs judged needed.
- *isolated judge, both gated*.
- *gold, suppression gated* (ceiling): O keeps only non-supporting paragraphs.
- *gold, both gated* (ceiling): and E keeps only supporting paragraphs.

**Reported.** Per arm: prompts edited (right / wrong); wrong fixed / changed, still wrong / unchanged; right broken; net;
mean per-item net with a 95% cluster bootstrap; by cause label; the 5 confirmed cases. Per judge, against is_supporting:
AUROC and accuracy over all 5,080 paragraphs; yes-rate on supporting paragraphs by hop position (first hop, middle hops,
final hop, from question_decomposition) and on non-supporting ones; the same on the candidate paragraphs (O and E) only,
right and wrong items apart. Recorded for later, not used as a gate: the plain draft log p.

**Prediction.** Ungated rerun = stored arm on >= 240 of 254, with about 11 fixed / 26 broken. In-context judge AUROC
0.85-0.97; isolated 0.70-0.90, with final-hop paragraphs judged needed less often than first-hop ones. Context judge,
both gated: 5-10 fixed, 3-10 broken, net between -5 and +5. Gold, both gated: 7-11 fixed, 0-3 broken.

**What counts as clear-cut, and what follows.** References: ungated net about -15; gold, both gated about +8.
- *The judge works as a gate* if the primary arm has net > 0 and at most 8 broken. Then the judge gate goes onto the
  clause outlier rule (64 heads, power), which first needs clause units and the stage-1 signal on the 126 right items,
  and a judge mask (suppress every paragraph judged not needed) is tested as a stand-alone edit.
- *Partial*: net <= 0 but at least 8 above the ungated rerun's. Next: where the judge errs on candidate paragraphs (by
  hop position, right vs wrong items) before building on it.
- *Fails*: less than 8 above the ungated rerun's net. The yes/no judge is not the gate for this rule on MuSiQue.

**Compute.** Per item: plain, one long + 20 short judge passes (context), 20 short prefills (isolated), up to 5
distinct edited generations on the ~87 items with an outlier; 254 items in 4 parts, about 15-25 min each; CPU report
(afterany). CPU selftest first (tiny random OLMo-3): ungated edit = m7's edit for the same O and E (|d| 0); the
cache-shared context judge equals a full prefill per paragraph; gates drop exactly the intended units; s from the
Yes/No sets; 2 items end to end; report dry run.
- Code written after this entry: `m14_olmo_judge.py`, `slurm/judge_{selftest,run,report}.sbatch`. CPU selftest passed
  2026-12-16 (job 188387): yes score from the Yes / No sets; gates drop exactly the intended units; ungated edit = m7's
  edit (|d| 0) with O and E = stored; shared-prefix context judge = full prefills (max |d| 4e-8 over 20 paragraphs);
  2 items end to end; report dry run.
- Jobs (submitted 2026-12-16 on the user's request): run parts 188389 188391 188393 188395 -> report 188397 (afterany).

### Judge-gate result (2026-12-16, nlpgpu; jobs 188387-188397; `out_judge/report.md`)
Parts 24-25 min. 254/254 items; plain = baseline 244. Reproduction: ungated (rerun) = stored arm on 250/254 (83 of the
87 edited prompts).
- Prompts edited right / wrong; wrong fixed / changed, still wrong; right broken; net: ungated 41/46; 11/28; 26; -15.
  Context judge, suppression gated 36/39; 9/22; 20; -11. Context judge, both gated (primary) 27/27; 9/15; 18; -9
  (mean -0.035, -0.076 to +0.004). Isolated judge, both gated 27/21; 5/17; 19; -14. Gold, suppression gated 35/38; 9/22;
  16; -7. Gold, both gated 12/26; 10/15; 5; +5 (+0.020, -0.011 to +0.050).
- Judges against is_supporting (5,077 paragraphs): context AUROC 0.854, judged needed on 62% of supporting / 9.5% of
  other paragraphs; supporting by hop: first 72%, middle 45%, final 61%. Isolated AUROC 0.791, 30% / 5.6%; first 30%,
  middle 21%, final 37%.
- Candidates: right items' O = 33 paragraphs, 28 supporting; the context judge protects 16 of the 28. Right items' E =
  34, 10 supporting; the judge passes 20, 12 of them not supporting. Wrong items' O = 28, 13 supporting; the judge drops
  11 from suppression (10 supporting). Recorded: plain draft log p, AUC 0.570 for wrong vs right.
- Predictions: rerun >= 240 MET (250); ungated about 11 / 26 MET; context AUROC 0.85-0.97 MET (0.854); isolated
  0.70-0.90 MET (0.791); isolated judges final-hop paragraphs needed less often than first-hop NOT MET (37% vs 30%; true for
  the context judge, 61% vs 72%); primary 5-10 fixed MET (9), 3-10 broken NOT MET (18), net -5 to +5 NOT MET (-9); gold,
  both gated 7-11 fixed MET (10), 0-3 broken NOT MET (5).
- Clear-cut rule: primary net -9 with 18 broken, 6 above the ungated rerun (works needs net > 0 and <= 8 broken; partial
  needs >= 8 above) -> *Fails*: the yes/no judge is not the gate for this rule on MuSiQue. Even the gold gate reaches only
  +5 here (paragraph-level; item-level skip was +8 in `posthoc/gates.md`).

## Clause outlier rule on the right items (pre-registered 2026-12-16, before any code or run)

User request 2026-12-16: "Check how many right answers the clause outlier, 64 heads, power approach breaks without a
judge." Every clause-level arm so far ran on the 128 wrong items only, so none has a break count. This is also the
standing next step of the two previous entries' rules (additive and suppress only to the 126 right items).

**Fixed.** The 126 right items that have clause units (`units_dev.jsonl`, `units_olmo_extra.jsonl`); items without units
are listed and dropped (the clause splitter needs spaCy, not installed on nlpgpu). Stage 1 exactly as the combo run
(`C8.signal_item`: two-way reliance of every clause, ± log 4 at layers 24-36, draft = the baseline answer, the
unrequested flag); selection `C8.outlier_sel` (z0 3.5, r_min 0.1, unrequested check, no cap); heads `C8.head_sets`, 64 per
direction; edits `C8.build_edit(..., "outlier")`. Same runner, prompt, decoding, margin and scoring. Script
`m15_olmo_right.py`, output `out_right/`, nlpgpu 2 x A6000 per job.

**Arms (3, all at 64 heads).**
- *power* (asked): keys x 0.1 on O clauses, keys x 3 on E clauses (the combo arm outlier | 64 heads | power).
- *additive*: bias log 0.1 on O, log 2 on E (outlier | 64 heads | additive).
- *suppress only*: power's O part alone (m11's suppress only).

**Reported.** Per arm on right items: prompts edited, broken / changed, still right / unchanged, margin change; with the
stored wrong-item results (out_combo for power and additive, out_amprules for suppress only), fixed, broken and net over
the items with both, and the mean per-item net with a 95% cluster bootstrap. On right items: number of O and E clauses,
and the share of O and E clauses in a supporting paragraph. Broken examples.

**Prediction.** 75-110 of the right prompts are edited (wrong: 96 of 128). Power breaks 25-55 right answers, more than
its 23 fixes (net < 0). Additive breaks fewer than power. Suppress only breaks 10-30.

**What counts as clear-cut, and what follows.**
- *The arm holds up* if power's net (23 fixed minus broken) is >= 0. Then it is the first clause-level arm with a
  non-negative net, and the next step is a confirmation on held-out MuSiQue items.
- *It breaks more than it fixes* (net < 0). Then the clause outlier rule needs a gate; since the yes/no judge failed at
  paragraph level, the next step is to look at where the breaks come from (O vs E, supporting vs not) before any new gate.
- Additive and suppress only are scored the same way.

**Compute.** Stage 1 is about 420 teacher-forced passes per item (a median 12 min per item on the wrong items): 124 items
in 8 parts, about 3-4 h each. Stage 2: full pass, capture, plain, 3 edited generations; 4 parts, about 15 min each; CPU
report (afterany). CPU selftest first (tiny random OLMo-3): stage 1 = `C8.signal_item`; power and additive = the combo
arms built by `C8.build_edit`; suppress only = m11's; 1 item end to end; report dry run.
- Code written after this entry: `m15_olmo_right.py`, `slurm/right_{selftest,signal,edit,report}.sbatch`. Right items
  without clause units: 2hop__734057_88628, 4hop3__387712_132409_223216_35031 (124 run). CPU selftest passed 2026-12-16
  (job 188401): stage 1 = C8.signal_item; power, additive = the combo arms and suppress only = m11's (|d| 0); 1 item end
  to end; report dry run. Report diagnostic added before any result: breaks counted only on items whose unedited rerun
  = baseline.
- Jobs (submitted 2026-12-16 on the user's request): signal 188402-188409 (8 parts) -> edit 188410-188413 (afterok)
  -> report 188414 (afterany).

### Right-item result (2026-12-16, nlpgpu; jobs 188401-188414; `out_right/report.md`)
124 right items (plain = baseline 120). Selection on right items: O clause on 59 prompts (118 clauses, 69% in a
supporting paragraph), E clause on 63 (225 clauses, 48% supporting).
- Broken / changed, still right / unchanged of 124: power 49 / 19 / 56; additive 35 / 16 / 73; suppress only 33 / 10 / 81
  (on the 120 with rerun = baseline: 45, 32, 31).
- With the stored wrong items: power 23 fixed, 49 broken, net -26 (-0.103, -0.167 to -0.039); additive 22 / 35, -13
  (-0.052, -0.113 to +0.008); suppress only 14 / 33, -19 (-0.075, -0.131 to -0.024).
- Power breaks: O only 5, E only 7, both 37; suppress only breaks 31 of the 49.
- Predictions: 75-110 right prompts edited NOT MET (70); power 25-55 broken and net < 0 MET (49, -26); additive breaks
  fewer than power MET (35); suppress only 10-30 NOT MET (33).
- Clear-cut rule: net < 0 -> *it breaks more than it fixes*; the rule needs a gate. Most breaks come with suppression of
  a supporting-paragraph clause (suppress only alone breaks 31). Gate tested next: "Improved judge gate on the clause
  outlier rule" below.


### Right-item result (2026-12-16, nlpgpu; jobs 188401-188414; `out_right/report.md`)
Stage 1 3.3-3.8 h per part (items 4-46 min); stage 2 about 8 min. 124 of 126 right items; plain = baseline 120.
- Selection on right items: 70 of 124 prompts edited (wrong: 96 of 128); O clauses 118, 69% in a supporting paragraph
  (wrong items 43%); E clauses 225, 48% supporting.
- Broken / changed, still right / unchanged (of 124): power 49 / 19 / 56; additive 35 / 16 / 73; suppress only 33 / 10 /
  81. Diagnostic: on the 120 items whose unedited rerun = baseline, 45 / 32 / 31.
- With the stored wrong-item fixes: power 23 fixed - 49 broken = -26 (mean per-item net -0.103, -0.167 to -0.039);
  additive 22 - 35 = -13 (-0.052, -0.113 to +0.008); suppress only 14 - 33 = -19 (-0.075, -0.131 to -0.024).
- Power's 49 broken prompts: O and E both 37, O only 5, E only 7; suppress only (the O part alone) breaks 31 of the 49.
  Some breaks are scorer artefacts (GDR -> DDR; a longer phrasing of the same answer); not re-graded.
- Predictions: 75-110 right prompts edited NOT MET (70); power breaks 25-55 and net < 0 MET (49, -26); additive breaks
  fewer than power MET (35); suppress only breaks 10-30 NOT MET (33).
- Clear-cut rule: power net -26 < 0 -> *it breaks more than it fixes*. Per the rule the next step is where the breaks
  come from before any new gate: here suppression of clauses in supporting paragraphs is the main source (69% of O
  clauses on right items; the O part alone breaks 31 of power's 49).
## Question coverage: does the draft depend on every condition of the question? (pre-registered 2026-12-16, before any code or run)

User request 2026-12-16, after the post-hoc check `posthoc/judge_gate_diag.md`: no label-free signal tried so far tells
wrong drafts from right ones (AUC 0.52-0.63), and every edit signal so far measures what the draft depends on in the
*documents*, which for a right answer is its evidence. Hypothesis: a right multi-hop answer depends on every condition of
the question; a wrong one often ignores one (stopped one hop short: "Francis Bacon" for "the father of the author of
Novum Organum" does not depend on "the father of"; overshadowed: the borrowed answer does not depend on the subject).
Measurement only, no edit is scored. Script `m16_olmo_qcover.py`, output `out_qcover/`, nlpgpu 2 x A6000 per job.

**Fixed.** All 254 dev items; prompt, runner and draft (= stored baseline answer) as in every MuSiQue OLMo run. Units =
the question units of `units_dev.jsonl` / `units_olmo_extra.jsonl` (spaCy phrases; their concatenation is the question;
median 5 per item); unit tokens = the prompt tokens inside the unit's characters in the question at the end of the user
message.

**Signal.** Per question unit u, the draft is teacher-forced with u's attention logits shifted by -log 4 and +log 4
(A.Edit, strictly later queries, every head), r_u = (l_up - l_down) / 2 and c_u = (l_up + l_down) / 2 - l0, in two layer
settings: *all layers* (primary) and *band* 24-36 of 64 (the clause signal's band). l0 = unedited draft log p.

**Features (wrong = positive class; AUC wrong vs right; 95% bootstrap over items, 2,000, seed 0).**
- *Primary*: q_min = min_u r_u, all layers (lower = wrong).
- Secondary: q_min in the band; q_min over units other than the first (the wh-frame); relative q_min = min_u r_u /
  max_u |r_u|; number of units with r_u < 0.1 nats; l0 for reference (stored: AUC 0.57).
- By cause label: AUC of q_min for each wrong-item group (stopped short, cannot use the evidence, other, the 11
  overshadowing items together) against all right items.
- Which unit is least relied on: on wrong items, whether it is the unit that names the subject entity of the first hop
  (the unit containing the first decomposition step's entity, from question_decomposition) - descriptive only.

**Also in this job (gold-amplification break count, never run on right items).** On the 126 right items: supporting
paragraphs' post-RoPE keys x 3, all layers and heads (`M5.Combo`, the out_amp "gold amp3" arm that fixed 39 of 128 wrong
answers). Reported: broken / changed, still right / unchanged, and net with the stored 39 fixed. This is a gold-label
ceiling, not a method.

**Prediction.** Primary AUC 0.60-0.72; stopped short has the highest group AUC and "cannot use the evidence" the lowest;
the band setting is weaker than all layers. Gold x3 breaks 10-30 of 126 right answers (net positive).

**What counts as clear-cut, and what follows.**
- *Coverage works* if primary AUC >= 0.75 with a CI above 0.65. Then a coverage gate (edit only items with a weakly
  relied-on question unit) and a targeted boost of that unit are the next tests.
- *Partial*: AUC 0.65-0.75, or >= 0.75 in one cause group only. Then coverage is used only as one input to a gate, and
  the group result says which errors it can address.
- *Fails*: AUC < 0.65. Question-side reliance does not tell right from wrong drafts on MuSiQue either.

**Compute.** Per item: one plain pass, 4 passes per question unit (about 20-24), plus one edited generation on right
items; 254 items in 4 parts, about 45-60 min each; CPU report (afterany). CPU selftest first (tiny random OLMo-3): unit
tokens reproduce the question text; the two-way signal equals `C8.signal_item`'s formula on the same tokens; gold amp = the
out_amp arm (|d| 0); 2 items end to end; report dry run.
- Code written after this entry: `m16_olmo_qcover.py`, `slurm/qcover_{selftest,run,report}.sbatch`. The 2 items with no
  unit file (2hop__734057_88628, 4hop3__387712_132409_223216_35031) have no question units either and are left out of
  the AUCs (252 items); the gold x3 arm still runs on them. CPU selftest passed 2026-12-16 (job 188432; first attempt
  188428 failed on those 2 items): units reproduce the question on 252/252; two-way band = C8's formula; gold amp
  deterministic and moves log p; 2 items end to end; report dry run.
- Jobs (submitted 2026-12-16 on the user's request): run parts 188444-188447 -> report 188448 (afterany).

### Question-coverage result (2026-12-16, nlpgpu; jobs 188432-188448; `out_qcover/report.md`)
252 items with question units (124 right, 128 wrong), median 6 units; gold x3 on all 126 right items.
- Signal: q_min (all layers) median right -0.45, wrong -1.03 nats. Almost every prompt has a question unit with r < 0.1
  (right 123/124, wrong 127/128), and 54% of all question units have r < 0 at all layers: turning a question phrase up
  at every layer usually lowers the draft, right or wrong. The "every condition is relied on" pattern of the hypothesis
  is not there for right drafts either.
- AUC wrong vs right: primary q_min all layers 0.650 (0.581 to 0.716; 0.6502 unrounded); band 0.580; after the first
  unit 0.627; relative 0.630; units with r < 0.1 0.449; draft log p 0.577. Groups (vs all right): confirmed overshadowing
  0.748 (n 5), K5-stands overshadowing 0.491 (6), stopped short 0.633 (34), cannot use the evidence 0.644 (38), other
  0.674 (44).
- Gold x3 on the right items: 57 broken, 53 changed but still right, 16 unchanged (rerun = baseline 121/126). With the
  stored 39 fixed: net -18. The "39 of 128" ceiling of out_amp is not a safe ceiling: the same edit breaks 45% of right
  answers.
- Predictions: primary 0.60-0.72 MET (0.650); stopped short highest group NOT MET (other 0.674 is highest); cannot use
  the evidence lowest NOT MET (K5 stands 0.491; among the large groups stopped short 0.633 is lowest); band weaker MET;
  gold x3 breaks 10-30 NOT MET (57).
- Clear-cut rule: AUC 0.6502 is inside "partial" (0.65-0.75) by 0.0002, with a CI from 0.58, and no group reaches 0.75
  with n >= 10. Reading: at the boundary between partial and fails; coverage is at most one weak input to a gate, as the
  rule says for partial, and is not a gate on its own. Its AUC is about that of the other label-free signals (0.52-0.63)
  plus a few points.

## Improved judge gate on the clause outlier rule (pre-registered 2026-12-16, before any code or run)

User request 2026-12-16: test the improved judge gate together with the clause outlier rule (64 heads, power) on all 254
items; the aim is to beat the previous judge gate. Basis (`posthoc/judge_gate_diag.md`): the yes/no paragraph judge
shares the draft's view on exactly the paragraphs reliance selects (supporting O on right items median 0.53, borrowed O
on wrong items 0.35); breaks come mostly from suppressing a supporting paragraph (23 of 26); and the earlier gate was
scored against the rerun answer, which added 2 noise breaks (previous primary net -9 as reported, -7 with no-edit
items kept at the draft). The improved gate gives the judge a view the draft did not have (the model's own step-by-step
decomposition) and makes "keep the draft" the null.

**Fixed.** All 254 dev items. Clause units, stage-1 signal and selection exactly as the combo run: wrong items
`out_combo/signal.part*.jsonl`, right items `out_right/signal.part*.jsonl` (124 of 126; the 2 without clause units get
no edit); `C8.outlier_sel` (z0 3.5, r_min 0.1, unrequested check, no cap); heads `C8.head_sets(..., 64)`; edit
`C8.build_edit(..., "power", ...)` (keys x 0.1 on O, x 3 on E, 64 heads per direction). Same runner, prompt, decoding.
Script `m17_olmo_judge2.py`, output `out_judge2/`.

**Stage J (unedited model, gold-free).**
- *Decomposition*: one greedy generation (at most 256 tokens) of "# Documents ... # Question ... # Task: Answer the
  question step by step. Break it into single-hop sub-questions, answer each one using the documents, and use each
  answer in the next sub-question. Write one line per step as "Step i: <sub-question> -> <answer>" and end with a line
  "Final answer: <answer>" giving only the answer." a_dec = the text after the last "Final answer:"; none if missing.
- *Agreement*: agree(x, y) iff norm(x) = norm(y) or either contains the other as whole words (m0.correct both ways).
  The item gate fires (edit allowed) iff a_dec exists and not agree(a_dec, draft).
- *Hop-resolved clause judge*: for every selected clause (O and E), with the documents, the question and the model's
  steps (its decomposition text without the final-answer line) in context: "Here is a passage from Document {k}:
  "{clause}" Is this passage the source of a fact used in one of the steps above? Reply with Yes or No only." Score =
  P(yes) / (P(yes) + P(no)) as in m14; needed iff >= 0.5. Shared prefix prefilled once.
- *Acceptance check*: an edited answer is kept only if agree(edited answer, a_dec); otherwise the draft stands.

**Arms (all on the same selection; clause gates drop units, an empty O and E means no edit).**
1. *ungated* (the combo / right-run power arm, rerun).
2. *paragraph judge (previous), both gated*: O keeps clauses whose paragraph's stored in-context judge score
   (`out_judge`) is < 0.5; E keeps clauses whose paragraph scored >= 0.5. The previous gate on this rule.
3. *hop judge, both gated*: as 2 with the hop-resolved clause judge.
4. *agreement gate*: edit only items where the item gate fires; clauses ungated.
5. *agreement gate + hop judge*.
6. *agreement gate + hop judge + acceptance check* (**primary**, "improved judge gate").
7. *agreement gate + acceptance check* (no clause gate).
8. *gold clause gate, both gated* (ceiling): O keeps clauses outside supporting paragraphs, E keeps clauses inside them.
Baselines without an edit: *decomposition answer*: final = a_dec wherever the item gate fires; and the previous judge
gate's primary on the paragraph rule (stored `out_judge`, re-scored the same way).

**Scoring.** An item with no edit, or whose edit is rejected, keeps the stored draft (status unchanged). This differs
from out_judge's report, which used the rerun answer; the previous gate is re-scored the same way for the comparison
(-7). An edited answer is right iff it equals the draft on a right item or m0.correct against the gold aliases. Reported
per arm: prompts edited (right / wrong), wrong fixed / changed, still wrong; right broken; net; mean per-item net with
the 95% cluster bootstrap (final-hop clusters); paired per-item difference against the previous judge gate and against
arm 1. Also: a_dec accuracy, AUC of the item gate for wrong vs right, hop-judge yes-rate on O and E clauses by
supporting / not and right / wrong items, by cause label, the 5 confirmed cases. Diagnostic: unedited rerun = draft.

**Prediction.** Ungated: about 23 fixed (stored), 25-55 broken. The item gate fires on 25-45% of right items and 45-70%
of wrong ones. Primary: 3-12 fixed, 0-5 broken, net between -2 and +10, above the previous judge gate's -7. The
decomposition answer alone beats the primary on net (it can fix items the edit never reaches), and the hop judge alone
(arm 3) breaks fewer than the paragraph judge (arm 2).

**What counts as clear-cut, and what follows.**
- *The improved gate works* if the primary has net > 0 with at most 8 broken. *Improved over the previous gate* if its
  net is above -7 and the paired per-item difference has a CI above 0.
- If the decomposition-answer baseline beats every edit arm on net, the gain comes from decomposition, not from the
  attention edit, and the report says so; the edit is then worth keeping only where it adds fixes the baseline lacks.
- If the primary is not above -7: the agreement null and the hop judge are dropped as gates for this rule.

**Compute.** Stage J needs no signal: per item one decomposition generation (about 25-40 s) on all 254 items in 4
parts, run now. Stage E (after the right-item signal jobs 188402-188409, afterok): full pass and capture (for the head
sets), plain rerun, hop judge on the selected clauses (1 prefill + a short pass per clause), up to 6 distinct edited
generations; 4 parts; CPU report (afterany). CPU selftest first (tiny random OLMo-3): ungated edit = C8.build_edit's
power arm for the same selection (|d| 0); the shared-prefix clause judge = full prefills; agreement and gates on
hand-made cases; acceptance keeps / rejects as stated; the stored paragraph-judge gate maps clauses to their paragraphs;
2 items end to end; report dry run.
- Code written after this entry: `m17_olmo_judge2.py`, `slurm/judge2_{selftest,dec,edit,report}.sbatch`. Detail fixed
  in code, not stated above: when a clause gate drops clauses, the 64 heads per direction are re-ranked from the clauses
  that remain (the power arm applied to the gated selection). CPU selftest passed 2026-12-16 (job 188429): parser and
  agreement on hand-made cases; clause gates and the paragraph / gold maps; ungated edit = C8's power arm (|d| 0);
  shared-prefix hop judge = full prefills (max |d| 1.6e-8); acceptance keeps an edit only if it agrees with a_dec; 2
  items end to end; report dry run.
- Jobs (submitted 2026-12-16 on the user's request): decomposition 188433-188436 -> edit 188437-188440 (afterok on the
  decomposition parts and the right-item signal jobs 188402-188409) -> report 188441 (afterany).

### Improved-judge-gate result (2026-12-16, nlpgpu; jobs 188429-188441; `out_judge2/report.md`)
254 items (2 without clause units get no edit). Decomposition: 87 of 254 hit the 256-token limit and 77 have no final
answer (34 right, 43 wrong items), so the item gate holds there. No edit or a rejected edit keeps the stored draft.
- Fixed / broken / net (mean per-item net, 95% CI): ungated 23 / 49 / -26 (-0.102, -0.166 to -0.038); paragraph judge
  (previous) both gated 18 / 40 / -22; hop judge both gated 21 / 29 / -8 (-0.031, -0.089 to +0.025); agreement gate
  12 / 14 / -2; agreement + hop judge 10 / 11 / -1; **primary (agreement + hop judge + acceptance) 5 / 3 / +2 (+0.008,
  -0.019 to +0.032)**; agreement + acceptance 6 / 3 / +3 (+0.012, -0.016 to +0.037); gold clause gate 26 / 30 / -4.
  Baselines: decomposition answer where the item gate fires 25 / 21 / +4 (+0.016, -0.040 to +0.071); previous judge gate
  (paragraph rule), draft-kept scoring 9 / 16 / -7.
- Paired per-item net vs the previous gate: primary +0.035 (0.000 to 0.072); agreement + acceptance +0.039 (+0.004 to
  +0.076); hop judge alone -0.004 (-0.054 to +0.046). Vs ungated: hop judge alone +0.071 (+0.032 to +0.112); primary
  +0.110 (+0.051 to +0.167). Decomposition baseline minus primary +0.008 (-0.042 to +0.057).
- Item gate fires on 29/126 right and 66/128 wrong items (AUC 0.643); a_dec right on 71/126 right and 31/128 wrong items.
  The primary ran 55 edits and the acceptance check rejected 44 (11 right, 33 wrong).
- Primary fixes (5): Cadore 33, Elizabeth Berg, Princeps Pastorum, Novum Organum (Nicholas Bacon), Kenny G (George
  Benson); a_dec is right on all 5, so the decomposition baseline fixes them too. Breaks (3): two "1981" -> "Early
  1980s" (near misses), one "the continental treble" -> "the sextuple".
- Hop judge on the selected clauses (needed / n): O in supporting paragraphs, right items 56/81, wrong 28/58; O outside
  them, right 12/37, wrong 12/77; E in supporting paragraphs 72/109 and 54/98; E outside them 20/116 and 11/137.
- Predictions: ungated about 23 fixed MET (23), 25-55 broken MET (49); item gate fires on 25-45% of right items NOT MET
  (23%), 45-70% of wrong MET (52%); primary 3-12 fixed MET (5), 0-5 broken MET (3), net -2 to +10 MET (+2), above -7 MET;
  decomposition baseline beats the primary on net MET (+4 vs +2; paired CI spans 0); hop judge breaks fewer than the
  paragraph judge MET (29 vs 40).
- Clear-cut rule: *the improved gate works* by the letter (net +2 > 0, 3 broken <= 8), though the per-item CI spans 0.
  *Improved over the previous gate*: net above -7 met; paired CI above 0 not met strictly (lower bound 0.000); the
  variant without the hop judge (agreement + acceptance) meets both (+3; +0.004 to +0.076). The decomposition baseline
  beats every edit arm on net, so by the rule the gain comes from decomposition, not from the attention edit: every
  primary fix is also a decomposition fix, and the edit's role is a second route that must agree before the draft is
  replaced (25 / 21 for the decomposition alone, 5 / 3 when the edit must agree). The hop judge is the better clause gate
  (-26 -> -8, near the gold clause gate's -4) but adds nothing on top of agreement + acceptance.

## Backward question likelihood as an arbiter between candidate answers (pre-registered 2026-12-16, before any code or run)

User request 2026-12-16: pre-register the question-likelihood measurement and run it on all 254 items, scoring stored
candidate answers only, with no edits. Basis (post hoc, `posthoc/arbiter_ceiling{,2,3}.md`): the stored runs already
hold a right candidate for 69 of the 128 wrong items (decomposition answer 31, ungated power edit 23), so the
bottleneck is arbitration between a draft and an alternative, not the edit; no stored draft-only signal separates right
from wrong drafts above AUC 0.65, and plurality agreement among the 47 stored edit arms nets -8 to -15. Hypothesis: a
right answer explains the whole question; a wrong one (overshadowing, stopping short) leaves some condition of the
question unexplained. The score is therefore the backward likelihood of the question given the documents and a
candidate answer, compared between candidates for the same question (same target tokens, so no length or yes-bias).
Related: generative QA (Lewis & Fan 2019), question-likelihood reranking (Sachan et al. 2022), InterrogateLLM (2024),
condition-mask self-verification (Weng et al. 2023).

**Fixed.** All 254 dev items; unedited OLMo-3.1-32B-Instruct, same runner. No generation. Script `m18_olmo_qlik.py`,
output `out_qlik/`. Prompt (one user turn, chat template, then the question as the assistant reply):
"# Documents\n\n{docs}\n\n# Answer\n\n{a}\n\n# Task\n\nWrite the question about the documents that has the answer
above. Reply with the question only." with docs as in m14/m17 (J14.docs_of). The assistant reply is the dataset
question, tokenised on its own and appended after the generation prompt.
- *Score* s(a) = sum over question tokens of log p(token | documents, a, earlier question tokens), teacher-forced.
  The document prefix is prefilled once per item and shared by all candidates.
- *Candidates per item* (deduplicated by exact string): draft (stored baseline answer); gold (r["answer"]); a_dec
  (stored decomposition answer, `out_judge2/dec`, if present); power (stored ungated power-edit answer,
  `out_judge2/edit` arm "ungated", if present); null = "N/A" (content-free reference, ICR-style). Per-token log p are
  stored for every candidate.
- *Refusal*: a candidate matching the refusal regex of `posthoc/arbiter_ceiling.py` (REF: "not specified / mentioned /
  provided ...", "cannot", "no information", "unknown", "unable", "insufficient", "does not", "do not", "doesn't") is
  not an answer and never replaces the draft.
- *Right*: a candidate is right iff it equals the draft (normalised) on a right item, or m0.correct against the gold
  aliases (the convention of m17 and the post hoc analysis).

**Measures.**
1. *Pairwise accuracy on decisive pairs* (**primary**): pairs (draft, alternative) where the alternative is a_dec or
   power, does not agree with the draft (m17 agree), is not a refusal, and exactly one of the two is right. Accuracy =
   share of pairs where the right one has the higher s (ties 0.5); pooled over both alternatives (an item can give two
   pairs), 95% cluster bootstrap over items; also per alternative, by alternative length (<= 8 words / longer), by cause
   label, and with refusals included (to measure the restating artefact).
2. *Gold vs wrong draft* (128 wrong items): share with s(gold) > s(draft). A ceiling check of the score itself.
3. *Switch rules* (the consequence for net performance; final = draft unless stated, scored against the stored draft):
   (a) take a_dec if s(a_dec) > s(draft); (b) take power if s(power) > s(draft); (c) **arbiter rule**: take the argmax
   of s over {draft, a_dec, power} (non-refusal, present), the draft winning ties. Reported: fixed, broken, net, mean
   per-item net with 95% bootstrap, and the paired per-item difference against the m17 primary arm (+2) and against
   "always take a_dec when it differs" (+4). Reference, chosen post hoc so not a fair baseline: "take a_dec when it is a
   short non-refusal answer that differs" (+11).
4. *Draft-only signal*: AUC (wrong vs right drafts) of the draft's lift over the null, s(null) - s(draft).
5. *Localisation*, descriptive: on decisive pairs, the question tokens with the largest per-token log p difference
   between the right and the wrong candidate; a few examples per pool.

**Prediction.** Gold vs wrong draft 0.70-0.85. Primary pairwise accuracy 0.60-0.75 (partial); higher for a_dec
(0.65-0.80) than for power (0.55-0.70). Including refusals lowers accuracy (refusals restate the question). Arbiter rule
(c) net between -5 and +12. Draft-only lift over the null AUC 0.55-0.65.

**What counts as clear-cut, and what follows.**
- *Pass*: primary accuracy >= 0.80 with the bootstrap lower bound >= 0.65. Then the score is the arbiter: next, widen
  the candidate pool (decomposition with a longer budget, more edit routes) under rule (c) and confirm on held-out test
  items.
- *Partial*: 0.65-0.80. Report where it fails (length, cause, pool); one fix may be pre-registered next.
- *Fail*: < 0.65. Backward likelihood does not tell right from wrong answers here; the idea is dropped for this model.
- Independently of the primary: rule (c) is reported against the m17 primary (+2); if (c) is above it with a paired CI
  above 0 it is the better single-criterion method on these items, but dev items have been used by ~20 arms, so any
  gain needs test confirmation.

**Compute.** Per item one prefill of the shared prefix (about 2.5K tokens) and at most 5 short suffix passes; 254 items
in 2 parts (~20-30 min each with model loading); CPU report (afterany). CPU selftest first (tiny random OLMo-3):
shared-prefix scores = full prefills; per-token log p match a full forward without cache; question tokens decode to the
question; deduplication and refusal regex on hand-made cases; 2 items end to end; report dry run.
- Code written after this entry: `m18_olmo_qlik.py`, `slurm/qlik_{selftest,run,report}.sbatch`. CPU selftest passed
  2026-12-16 (job 191547): refusal regex and deduplication on hand-made cases; question tokens decode to the question
  and end every sequence; shared prefix = full prefills (max |d| 1.9e-6) = a manual full forward (9.5e-7); 2 items end
  to end; report dry run.
- Jobs (submitted 2026-12-16 on the user's request): run 191548-191549 (2 parts) -> report 191550 (afterany).
