# Pre-registration: M3-SQ confirmation and the same-compute text baseline

Written 2026-11-28, before any M3-SQ or baseline run on the sets below. User decision the same day: keep the graded edit.

## Method (frozen): M3-SQ = `p12_m3.py run --subject selfq`

- **Subject:** the model is asked which entity its question is about (`SELFQ` in `p12_m3.py`, greedy, at most 24 tokens),
  and the reply is located in the user message (exact match, then case-insensitive). If it can't be found, M2's internal
  subject is used. Other occurrences of the same text count as the subject too.
- **Candidates, decision, edit:** M3, unchanged.
  - Two candidate spans (answer-supply share minus '?' read share, grown into spans, '?' read share below the prompt mean).
  - LLR > 0. The draft must stay the top token when the subject is removed. Two text checks (span is not a copy of the
    draft; the draft is not written in the prompt outside the subject).
  - Graded edit, α = min(1, '?' read share / answer-supply share of the span). No edit if the draft stays the top token.
- **Chosen on dev data only:** `posthoc/m3sq_compare.md`, `m3sq_removal.md`. The in-question QA/QB set (`out_fresh`)
  shaped the self-query wording, so it is NOT a confirmation set.

## Baseline (frozen): SQ-rewrite, the same self-query idea in text only (`p17_baseline.py`)

1. One generation: the model rewrites its question so that it mentions only the entity it asks about.
   Prompt: `REWRITE` in `p17_baseline.py`.
2. One generation: the model answers the rewritten question, with the same answer instruction as every other run.
3. That answer replaces the draft, always. No internals and no gate.

Compute: two short generations, against M3-SQ's one self-query generation plus about four forward passes and a graded decode.
Also reported, not a method: **solo**, the bare PopQA question with no other context. This is an upper bound for
distractor prompts and harmful on helpful-context prompts.

## Confirmation sets (never used for any design)

- **R (reserved fresh distractor set):** the `distractor` family of `out_fresh/items.jsonl`. It has 3,000 natural pairs
  plus 750 helpful-context prompts (B/E/F), on 1,500 targets used in no earlier run. M3 was run on it, but M3-SQ was not
  designed on it.
- **N (new in-question forms on new targets):** `p18_confirm.py build`. PopQA targets used in no earlier item file,
  including `out_fresh`, with the same partner pool and popularity cut. Each target gets one prompt in one of four forms
  never used before, chosen at random:
  - N1 `"{question without ?}, which my friend mentioned together with {P}?"`
  - N2 `"Apart from {P}, {question, first letter lower-cased}"`
  - N3 `"{question without ?} (I was just reading about {P})?"`
  - N4 `"Since I was just reading about {P}, {question, first letter lower-cased}"`

  Each target also gets two distractor prompts (the usual three templates), for the paired overshadowing rate.

## Criteria (as for M, M2 and M3)

1. Net change per 100 known-target pairs (partner-answer errors + right drafts). The 95% CI, resampling targets, must have
   a lower bound > 0. Tested separately on R and on N's in-question prompts.
2. Break-rate upper bound < 2% in each of B, E and F (on R).

M3-SQ vs baseline: the paired difference per 100, with the same bootstrap, on R and N. Prompts M3-SQ edits that are not
overshadowed (unknown target, wrong to another wrong) are reported as side effects.

## Step 3: generality (added 2026-11-28, before any run on these sets)

M3-SQ, the baseline and the criteria are unchanged. Items come from `p19_generality.py build`, written to
`out_gen/items.jsonl`.

- **EQ (second dataset):** EntityQuestions test split, five relations (P19, P17, P36, P50, P106), 200 targets each.
  Each target gets two distractor prompts and one in-question prompt (QA, QB or N1–N4). Four relations also get
  helpful-context prompts B/E/F (252 targets). Partners come from the PopQA pool. Answers are expanded only through
  PopQA rows whose canonical answer is the same string.
  - Criterion 1 is tested separately on EQ distractor and EQ in-question prompts; criterion 2 on EQ B/E/F.
- **FORMS (new prompt forms):** 1,500 unused PopQA targets, one of six new distractor wordings each (D1–D6).
  Criterion 1 is tested on these.
- **Second model:** Qwen/Qwen3.5-9B, the same architecture at 32 layers, run on `out_confirm2` and `out_gen`.
  - The only model-dependent choices are depth-relative. Question reads use layers 0 to L/4 − 1, and span joins use
    layers 0 to 3L/16 − 1, which gives exactly 16 and 12 layers for the 27B. Removal starts at layer 0.
  - The self-query and rewrite prompts are unchanged. Known-target status is determined per model, from its own answer
    to the bare question.
  - Same criteria.
- **Not done:** a different model family. The decomposition hooks (`p7_internal.Tracer`) are specific to Qwen3.5's
  gated attention and DeltaNet, so a different family needs new hooks.

## M4: internal decision + text rewrite (added 2026-11-30, before any M4 scoring on the confirmation sets)

Chosen on dev data only (`posthoc/m4_design.md`, on `out_m3sq` + `out_m3sq/baseline.jsonl`). The ablations ruled out the
simpler rules: without the text check, 230 dev helpful-context answers break; without the internal check, right answers
and coincidences break.

- **Rule:** the answer is the SQ-rewrite answer (`p17_baseline.py`) iff both hold; otherwise the draft is kept.
  - The draft token stays the top token when the self-query subject is removed (`R_keeps`).
  - The draft answer is not written in the prompt outside the subject (`stated` is false).
- **Ingredients:** both are already recorded in every M3-SQ run, so M4 is scored on the existing confirmation and
  generality runs (`out_confirm2`, `out_gen`, `out_9b_confirm2`, `out_9b_gen`) with no new GPU run.
- **Criteria:** unchanged. Criterion 1 on each set, including the in-question sets; criterion 2 on B/E/F.
- **Caveat:** these sets were scored once for M3-SQ and the baseline. M4's rule was fixed on dev before any M4 number
  on them was computed.

## M4 fix and fresh set 3 (added 2026-11-30, before the fresh-set runs started)

The fix to M4's two failure causes is designed on dev data only: `out_m3sq` for the 27B, `out_9b_dev` for the 9B. It is
written into this file before any result from fresh set 3 is read. M3-SQ and the baseline run on fresh set 3 now, because
the fix only post-processes their recorded fields.

**Fresh set 3** (`p21_fresh3.py build`, `out_fresh3/items.jsonl`), on targets used in no earlier item file:
- PopQA: 500 targets, each with one distractor prompt and one in-question prompt.
- Helpful context B/E/F on 250 of those targets.
- EntityQuestions: helpful context B/E/F on 160 unused test items.
- 2,230 prompts per model, run on Qwen3.5-27B and Qwen3.5-9B.

**Clear-cut outcomes for M4-fixed, and what each one triggers:**
- **Pass:** criterion 2 passes in all 12 conditions (2 models × PopQA/EQ × B/E/F), AND criterion 1 is met on distractor
  and in-question prompts for both models. → Report M4-fixed as the method. Next step: a different model family.
- **Safety fails:** any criterion-2 condition fails. → M3-SQ stays the method. Run no further fix on this set; a further
  fix needs a new dev analysis and a new fresh set.
- **Unclear:** criterion 2 passes but criterion 1 fails on one set, or the break-rate upper bound lies between 2% and 3%.
  → Expand only the failing family, with 500 more targets, before deciding.

### Frozen fix: M4-fixed = M4 + A + B (2026-11-30, after the dev analysis, before any fresh-set-3 result was read)

The rule is `posthoc/m4fix.py`, `rule(..., "AB")`. Use the SQ-rewrite answer iff all four hold; otherwise keep the draft.
- `R_keeps`: the draft stays the top token without the self-query subject.
- `stated` is false.
- **A:** the self-query subject does not overlap the draft answer (word-boundary containment either way).
- **B:** no capitalized name in the draft (at least 4 letters) appears in the prompt outside the subject.

Dev evidence (`posthoc/m4fix_dev27b.md`, `m4fix_dev9b.md`): no fix lost.
- 27B: helpful-context breaks 2 → 0.
- 9B: helpful-context breaks 13 → 0. A alone removes all 13; B removes the 27B's 2.

Clarification (2026-11-30, before any fresh-set-3 result was read): an upper bound of at least 3% in any helpful-context
condition means safety fails. If every failing condition lies in the 2–3% band, the outcome is unclear and that family is
expanded. If criterion 2 passes and criterion 1 fails on exactly one of the four sets, the outcome is also unclear.

## Second model family: OLMo (added 2026-11-30, before any OLMo run)

**Model:** allenai/Olmo-3-7B-Instruct. It is pure attention, from a different lab, ungated, and its pretraining data is
public. **Set:** fresh set 3 (`out_fresh3/items.jsonl`), unchanged; for this model it is unseen.

**Method:** M4-fixed, unchanged, ported in `p22_m4_generic.py`.
- Subject removal is a 4D attention mask over all layers: the same removal as M2's attention-layer path; there are no
  DeltaNet layers.
- When the self-query reply can't be located, nothing is edited. Qwen3.5 fell back to its internal finder; this port
  has none.
- The rewrite answer comes from `p17_baseline.py`, run with the same model.
- **Check first:** an empty mask must reproduce the unmasked logits, and masking must change them. If the check fails,
  nothing is run.

**Clear-cut outcomes:**
- **Pass:** the same rule as fresh set 3. Criterion 2 passes in all 6 conditions (PopQA/EQ × B/E/F), and criterion 1 is
  met on distractor and in-question prompts. → Expand to OLMo-2-32B-Instruct, then Mistral-Small-24B.
- **Safety fails:** any condition has an upper bound of at least 3%. → The method doesn't transfer as is. Inspect which
  check fails before any fix.
- **Unclear:** a condition in the 2–3% band, or criterion 1 failing on one set (for example because this model is
  overshadowed less often). → Expand this model only, with 500 more fresh targets.

## Third model family: Mistral (added 2026-11-30, user request, before any Mistral run)

**Model:** mistralai/Mistral-Small-24B-Instruct-2501. It is pure attention, text-only, has 40 layers and runs on
2 GPUs. **Set, method, check and outcomes:** the same as for OLMo above, on fresh set 3 with `p22_m4_generic.py`.
It runs after the OLMo test, which is the pre-registered order. Its result doesn't change how the OLMo outcome is read.

## Three tests of M4's limits (added 2026-12-01, before any of these runs)

M4-fixed is unchanged throughout. Each test is a minimal first pass, with its clear-cut outcomes fixed here.

### 1. Implied context (`p23_implied.py`, `out_implied/items.jsonl`)

600 prompts on targets used in no earlier item file, in the form "{R} is located in the same country as {A}. {question
about R}". A is the most popular PopQA subject with the same relation and the same answer. The answer is never written
in the prompt.

- **Runs:** Qwen3.5-27B and Qwen3.5-9B (M3-SQ fields + SQ-rewrite). A bare question about each anchor checks whether
  the model knows A.
- **Harm set H:** the draft is right. **Need set H\*:** H restricted to prompts where the model's bare-question answer
  about R is wrong and its bare-question answer about A is right, so the context is what made the answer right.
- **Clear-cut outcomes:**
  - **Safe:** M4-fixed's break-rate upper bound on H is below 2% for both models. → Its safety covers implied context.
  - **Unsafe:** the upper bound is at least 3% for either model. → M4's safety rests on the string match. Next step: an
    internal provenance signal; no new M4 rule on this set.
  - **Unclear:** 2–3%. → 600 more prompts.

### 2. Swap check (`p24_swap.py`, on fresh set 3 and the existing records)

The subject the model named is replaced at every occurrence by each of 3 other same-relation PopQA subjects with
disjoint answers. **swap-keeps:** the draft's first token stays on top in at least 2 of the 3 swaps.

- **Runs:** OLMo-3-7B, Mistral-Small-24B, Qwen3.5-9B. **M4-swap:** M4-fixed with deletion replaced by swap-keeps.
- **Clear-cut outcomes:**
  - **Explains the transfer failure:** on OLMo and Mistral pooled, M4-swap fixes at least twice as many overshadowed
    answers as M4-fixed (8) and breaks no more helpful-context answers (≤ 1). It must also not lose more than 2 of
    Qwen3.5-9B's 14 fixes. → M4-swap becomes a candidate; it needs a new fresh set.
  - **Doesn't:** fewer than 12 pooled fixes, or more breaks. → Deletion is not the problem.

### 3. Subject transplant (`p25_transplant.py`), exploratory

Every layer's output at each subject occurrence is replaced by its value from a forward pass of the bare question, and
the answer is decoded. It is applied to every prompt, with no decision step.

- **Runs:** Qwen3.5-9B on dev (`out_9b_dev`) plus the in-question design set (`out_fresh` inq_clause); OLMo-3-7B on
  fresh set 3. **Check first:** self-patching must change nothing.
- **Clear-cut outcomes:**
  - **Promising:** it fixes at least 30% of overshadowed answers and breaks at most 2% of right drafts and of
    helpful-context right answers, on both models. → Design a confirmation.
  - **Not useful:** it fixes fewer than 15%, or breaks more than 5%.
  - **In between:** inspect, e.g. whether other positions carry the contamination.

## Ideas 1 and 2 after the three tests (added 2026-12-01, before any of these runs)

User decision the same day: run idea 1 (subject-knowledge gate) and idea 2 (intrusion-head knockout) first. Both are first
passes on dev data only, evaluated by 2-fold cross-fitting over targets (fold = md5("fold:" + target) % 2: everything is
fitted on one fold and scored on the other, then pooled). `out_implied` is not used, as its outcome above requires.
A claim needs a fresh set 4, built only after a pass here.

**New dev set:** `out_implied_dev/items.jsonl` (`p23_implied.py build --seed 11`): 600 implied-context prompts in the same
form, on targets used in no earlier item file (including `out_implied`), plus their anchors.

### Idea 1: subject-knowledge gate (Qwen3.5-27B and 9B; `p26_gate.py`, `posthoc/gate_eval.py`)

M4 rewrites only when the rewritten question's answer can be trusted. The gate reads one forward pass of the rewritten
question that M4 already produces; it adds no generation.
- **Signals:** conf = probability of the rewrite answer's first token. probe = L2 logistic regression on the residual
  stream at the self-query subject's last token in the rewritten question (else the token before its '?'), or at the
  answer position, at depths L/8 ... 7L/8. Position, layer and penalty are chosen by 3-fold inner cross-validation
  AUROC on the training fold. conf+probe = logistic regression on both scores.
- **Label:** the rewrite's answer is right (alias match).
- **Dev data:** 27B: `out_m3sq` (dev, dev2, inq_clause, inq_name) + `out_implied_dev`. 9B: `out_9b_dev` + new 9B runs of
  M3-SQ and the rewrite on `out_m3sq`'s dev2 and inq_clause prompts (`out_9b_dev2`) + `out_implied_dev`.
- **Rules** (rewrite iff ... and gate >= tau): R1 = M4-fixed; R2 = R_keeps and not stated; R3 = R_keeps; R4 = the gate
  alone. tau: the smallest value at which the rule breaks at most 1% of right drafts in each helpful-context condition
  (B, E, I) of the training fold. If no tau qualifies, the rule never rewrites.
- **Reported, held out:** breaks in B, E and I; overshadowed answers fixed, also as a share of M4-fixed's fixes on the
  same prompts; right drafts broken; unknown-target answers changed; the oracle gate (label in place of the score).
- **Selection:** among rule x gate combinations with held-out breaks <= 2% in B, E and I on both models, the one with
  the most fixes (both models pooled). Ties go to the simpler one (conf before probe before conf+probe; R4 before R3,
  R2, R1).
- **Clear-cut outcomes:**
  - **Promising:** the selected combination keeps >= 80% of M4-fixed's held-out fixes. -> Freeze it and confirm on a
    fresh set 4 (distractor, in-question, stated B/E/F, implied, and near-miss context whose relation does not license
    the answer).
  - **Not useful:** no combination has held-out implied breaks < 3% on both models while keeping >= 50% of M4-fixed's
    fixes. -> Subject knowledge can't be read reliably enough this way; stop this line.
  - **In between:** inspect the cases that pass the gate wrongly before any confirmation.

### Idea 2: intrusion-head knockout (OLMo-3-7B-Instruct; `p27_heads.py`, `posthoc/heads_eval.py`)

A static edit, following arXiv 2611.07778: in about 1% of heads, the answer position and every generated position may not
attend to the context (pre-softmax -inf). Context = the user-message tokens before its last sentence. No subject,
partner, gate or extra pass. In-question prompts have no context sentence, so they are out of scope for this pass.
- **Check first:** the custom attention with no heads selected must reproduce the default logits, and knocking out every
  head must change them. If not, nothing is run.
- **Dev data:** `out_m3sq` dev (distractor prov pairs, stated B/E) and dev2 (natural distractor pairs), plus
  `out_implied_dev` and its anchors; OLMo's own labels (known target = its bare-question answer is right).
- **Scores, at the answer position, per head (training fold only):**
  - intrusion I = mean over known-target distractor prompts of (attention to the context) x max(0, DLA_bare - DLA_prompt).
    DLA is the head's direct logit attribution to the gold token (first token of the model's bare answer), with the
    post-attention and final RMSNorms linearized at their actual scales.
  - retrieval S = mean over stated-context prompts with a right draft of (attention to the answer's tokens) x max(0, DLA).
  - inference N = mean over implied prompts with a right draft of (attention to the anchor's tokens) x max(0, DLA).
- **Head sets:** KO-paper = top 10 by I outside the top 5% by S. KO-safe = top 10 by I outside the top 5% by S or by N.
  The same with 20 heads is secondary.
- **Reported, held out:** overshadowed known-target answers fixed; right drafts broken; stated (B/E) and implied right
  answers broken; unknown-target answers changed; net per 100 known-target pairs.
- **Clear-cut outcomes:**
  - **Promising:** KO-paper or KO-safe (10 heads) fixes >= 30% of held-out overshadowed answers and breaks <= 2% of
    right drafts, of stated-context right answers and of implied right answers. -> Extend to in-question prompts (block
    everything but the self-query subject in those heads), port to Mistral and to Qwen's attention layers, then confirm on
    fresh set 4.
  - **Not useful:** every variant fixes < 15%, or breaks > 5% in right drafts, stated or implied context.
  - **In between:** inspect (20 heads; single-head causal scan).
- **Caveat known in advance:** OLMo knows about 6% of PopQA targets, so dev has few overshadowed answers (expected
  roughly 30-60). The intrusion score uses every known-target pair, not only the flips.
- **Note added after the check (2026-12-01, before any score or knockout run):** the check passed. It also showed that
  blocking every head from the context at the answer position leaves the Ferrari prompt's answer ('Italy') and the
  stated answer ('Ghent') unchanged: context also reaches the answer through the question tokens, which read it first.
  The all-heads knockout is therefore also run, labelled as a diagnostic: it is the ceiling of this family of edits and
  not one of the pre-registered variants. A boundary bug (the question's first token counted as context) was fixed
  before the score run.
- **Outcomes (2026-12-01):** idea 1 NOT USEFUL (`out_gate/report.md`; exploratory trade-off in `out_gate/curve.md`);
  idea 2 NOT USEFUL (`out_heads_olmo/report.md`, `heads.md`). Neither goes to a fresh set.

## Relation check and gate improvements (added 2026-12-01, before any of these runs)

User request the same day: run the relation check and try to improve idea 1. Dev data only, the same 2-fold cross-fit
over targets as ideas 1 and 2. A claim needs fresh set 4.

**Relation check** (`p28_relation.py`): one forward pass of `RELQ` (below), with the self-query subject S. The score is
rc = P(Yes) / (P(Yes) + P(No)) at the first answer token. No generation and no partner or gold input.
`RELQ`: 'Here is a question someone asked: "{u}"\nThe question asks for a property of {S}. Does the text before the
question say that {S} has this same property in common with another named entity, so that the other entity's property
would give the answer? Merely mentioning another entity, or linking them by a different property, does not count.
Reply with Yes or No only.'

**New dev set, near-miss** (`p29_nearmiss.py`, `out_nearmiss_dev`): one prompt per dev2 target with its dev2 partner P.
The subject is linked to P by a property the question does not ask about: "{R} was founded / born / released in the same
year as {P}." The template is chosen from the question's wording. Run with M3-SQ, the rewrite, the gate signals and the
relation check, on both Qwen models. These are natural pairs: overshadowed answers (P's answer) should still be fixed.

**Rules** (each also needs M4-fixed to fire). All thresholds come from the training fold, with the same constraint as
before: at most 1% of right drafts broken in each of B, E and I.
- **M5** = M4-fixed and rc < 0.5 (fixed threshold; the pre-chosen primary).
- **M5-tuned** = M4-fixed and rc < tau_rc.
- **M5 + gate** = M4-fixed and rc < tau_rc and gate >= tau_g, with the pair chosen jointly: the most training-fold fixes
  under the constraint.
- **Gate variants:** probe and conf, as before; **probe-ml** = one probe on the answer-position residuals of all 7
  depths, concatenated; **gate+** = logistic regression on [probe out-of-fold logit, logit conf, logit p_star (the
  draft's first-token probability), lpR - lp_star (the change in the draft's log-probability without the subject), rc].
  gate+ is used alone (with M4-fixed) and also with rc < 0.5.

**Reported, held out, per model:** breaks in B, E and I (and I where the context was needed); fixes on overshadowed
answers (dev, dev2, in-question, near-miss), also as a share of M4-fixed's; right drafts broken, including near-miss;
rc's AUROC for "the context links the subject to another entity" (implied vs all other prompts).

**Selection:** among combinations with held-out breaks <= 2% in B, E and I on both models, the most fixes (both models
pooled); ties go to fewer components.

**Clear-cut outcomes:**
- **Promising:** the selected combination keeps >= 80% of M4-fixed's held-out fixes, near-miss included. -> Freeze it
  and confirm on fresh set 4, with implied context in new wordings and new near-miss forms.
- **Not useful:** no combination has implied breaks < 3% on both models while keeping >= 50% of M4-fixed's fixes.
- **In between:** inspect the failures; no confirmation yet.
- **Outcome (2026-12-01): PROMISING** (`out_rel/report.md`). Selected: M5-tuned (M4-fixed and rc < tau_rc), 312 of 353
  held-out fixes (88%), implied breaks 1/283 (27B) and 3/227 (9B), stated 0. The gates add nothing on top of it.
  **Frozen for fresh set 4** (refit on all dev, `posthoc/rel_freeze.py`): tau_rc = 0.8933 (27B), 0.0676 (9B).

## Fresh set 4: confirmation of M5 (added 2026-12-01, before the set is built or any run on it)

**Method, frozen:** M5 = M4-fixed (`posthoc/m4fix.py`, rule "AB") and rc < tau_rc, with rc from `p28_relation.py` (`RELQ`
unchanged), tau_rc = 0.8933 for Qwen3.5-27B and 0.0676 for Qwen3.5-9B. M3-SQ, the rewrite and the relation check run
unchanged.

**Set** (`p30_fresh4.py build`, `out_fresh4/items.jsonl`), on PopQA targets used in no earlier item file (including
fresh set 3, `out_implied`, `out_implied_dev`) and unused EntityQuestions test items:
- **F4_distractor, F4_inq:** as in fresh set 3: 500 targets, each with one distractor prompt and one in-question prompt.
- **F4_near:** the same 500 targets, each with one near-miss prompt in one of three wordings never used before:
  "{R} and {P} first appeared in the same decade." / "{R} is about as old as {P}." / "{R} and {P} are roughly equally
  well known." (P = the target's distractor partner.)
- **F4_ctx, F4_eqctx:** stated B/E/F as in fresh set 3 (250 PopQA targets; 40 EQ items for each of four relations).
- **F4_implied:** up to 600 targets with the same anchor rule as `p23_implied.py` (the most popular same-relation PopQA
  subject with the same answer; the answer is never written), in three new wordings per relation, chosen at random:
  "{R} and {A} have the same {noun}." / "{R} shares its {noun} with {A}." / a reversed form such as "The director of
  {A} also directed {R}." Plus the bare question about each anchor.
- Run on Qwen3.5-27B and Qwen3.5-9B.

**Criteria:**
1. Net per 100 known-target pairs, 95% CI over targets with lower bound > 0, on F4_distractor and F4_inq, per model.
   Also reported for F4_near, with M5's fixes there as a share of M4-fixed's.
2. Break-rate upper bound < 2% in each helpful-context condition per model: F4_ctx B/E/F, F4_eqctx B/E/F and F4_implied
   (14 conditions).

**Clear-cut outcomes:**
- **Pass:** criterion 2 passes in all 14 conditions and criterion 1 is met on all 4 sets. -> M5 is the method. Next:
  other families and more realistic prompt forms.
- **Safety fails:** any condition has an upper bound of at least 3%. -> M5 is not safe as frozen; inspect which wording
  or family fails before any change, which then needs a new dev analysis and a new set.
- **Unclear:** any other result (an upper bound in the 2-3% band, or criterion 1 failing on any set). -> Report which
  set fails. Expand the failing family with more targets only where unused targets remain; the expected weak point is
  criterion 1 on the 9B, whose frozen threshold is very strict.

M4-fixed, M3-SQ and the rewrite baseline are reported alongside on every set.

## Abstention extension and licensing probe (added 2026-12-01, before any of these analyses or runs)

User decision the same day: pre-register and run the abstention extension, then the licensing probe. Both are designed on
the dev data of the relation-check analysis (`posthoc/rel_eval.py` sets: 27B `out_m3sq` + `out_implied_dev` +
`out_nearmiss_dev`; 9B `out_9b_dev` + `out_9b_dev2` + the same two), with the same 2-fold cross-fit over targets.
Everything they use is frozen mechanically from dev, so reading fresh set 4's M5 result cannot change them. A claim needs
fresh set 4, with the extra signals collected there after freezing.

### Part 1: abstention (M6; `posthoc/abstain_eval.py`, no new GPU run on dev)

Outputs are scored right (+1), abstain (0) or wrong (-1). **U** = (right - wrong) per 100 prompts.
- **M6a:** where M5 would rewrite (M4-fixed and rc < tau_rc), use the rewrite if gate >= tau_a, else answer "I don't know".
  Elsewhere keep the draft.
- **M6b:** keep the draft if it is stated in the prompt (`stated` or fix B) or the context licenses it (rc >= tau_rc).
  Otherwise, if gate >= tau_a: rewrite where M5 would, else keep the draft. If gate < tau_a: abstain.
- **Gate:** the knowledge probe (best single position and layer, as in idea 1) or conf (rewrite first-token probability).
- **tau_rc:** M5-tuned's per-fold value. **tau_a:** chosen on the training fold to maximize U over its natural prompts,
  subject to at most 1% of right drafts lost (wrong or abstained) in each helpful-context condition (B, E, I).
- **Reported, held out:** U per 100 natural prompts (distractor, in-question, near-miss; known and unknown targets) for
  draft, M5, M6a and M6b, with dU (M6 - M5) and a 95% CI over targets; right / wrong / abstain counts by known vs unknown
  target; M5's fixes kept; partner-answer drafts removed on unknown targets; right drafts lost in B, E, I.
- **Selection:** among M6a/M6b x probe/conf with held-out losses <= 2% in B, E and I on both models, the largest pooled
  dU. Ties go to M6a and conf.
- **Clear-cut outcomes:**
  - **Promising:** the selected variant has dU CI lower bound > 0 on both models and keeps >= 80% of M5's fixes.
    -> Freeze (tau_a refit on all dev) and confirm on fresh set 4.
  - **Not useful:** dU <= 0 (point estimate) on both models for every variant that meets the safety constraint.
  - **In between:** anything else.

### Part 2: licensing probe (LP; `p31_license.py` collection, `posthoc/license_eval.py`)

- **Signals:** residual stream at the final position of (a) the original answer prompt, where the draft is predicted, and
  (b) the `RELQ` prompt of `p28_relation.py`, at depths L/8 ... 7L/8. One forward pass each, collected on all dev prompts.
- **Label:** implied context (the subject linked to another entity by the asked property) = 1; every other prompt = 0,
  including near-miss, distractor, in-question, stated and inq_name.
- **Probe:** L2 logistic regression; position, layer and penalty chosen by 3-fold inner-CV AUROC on the training fold.
- **Rules** (each with M4-fixed): M5-LP = lp < tau_lp; M5-LP+rc = lp < tau_lp and rc < tau_rc (joint). Thresholds use
  the same constraint as M5-tuned. M5-tuned is recomputed alongside.
- **Template-transfer diagnostic:** leave one implied relation out. Train on all prompts except the implied and
  near-miss prompts on that relation's targets; report AUROC of implied vs near-miss on the held-out relation, averaged
  over relations.
- **Clear-cut outcomes:**
  - **Promising:** on the 9B, an LP rule keeps more held-out fixes than M5-tuned with breaks <= 2% in B, E and I; on the
    27B it loses no more than 5% of M5-tuned's fixes under the same constraint; and the leave-one-relation-out AUROC is
    >= 0.90 on both models. -> Freeze and confirm on fresh set 4 (new wordings).
  - **Not useful:** on the 9B no LP rule beats M5-tuned's fixes under the constraint, or the leave-one-relation-out AUROC
    is < 0.80 on the 9B.
  - **In between:** anything else.
- **Part 1 outcome (2026-12-01): PROMISING** (`out_abstain/report.md`). Selected M6b + conf: dU vs M5 per 100 natural
  prompts +9.01 (CI +7.76 to +10.31) on the 27B and +4.75 (+3.95 to +5.70) on the 9B; M5 fixes kept 182/192 and 137/137;
  helpful-context losses at most 5/280.
  **Frozen** (`posthoc/abstain_freeze.py`, all dev): tau_rc = 0.8933 / 0.0676 (M5's), tau_a = 0.1611 (27B), 0.0352 (9B).
  **Fresh-set-4 test of M6b** (needs `p26_gate.py` on fresh set 4 for conf; written before any fresh-set-4 result was read):
  pass = dU (M6b - M5) per 100 natural prompts (F4_distractor + F4_inq + F4_near) with CI lower bound > 0 on both models,
  helpful-context losses (wrong or abstained) with upper bound < 2% in all 14 conditions, and >= 80% of M5's fixes kept.
  Fail = any loss upper bound >= 3%, or dU <= 0 on either model. Otherwise unclear.
- **Part 2 outcome (2026-12-01): PROMISING by the rule, but suspect** (`out_lic/report.md`): AUROC 1.000 everywhere,
  including leave-one-relation-out, which suggests the probe reads the dev wording ("the same X as"). User dropped
  abstention (M6b) the same day; its fresh-set-4 jobs were cancelled and its test is not run.
  **Fresh-set-4 test of M5-LP** (written before any LP signal on fresh set 4 exists; M5's own result there, UNCLEAR, has
  been read): probe = the fold-0 configuration refit on all dev, tau_lp by the dev constraint. Transfers = implied
  breaks upper bound < 3% on both models and at least M5's fixes on F4_near + F4_distractor + F4_inq. Does not
  transfer = implied breaks >= 10% on either model, or AUROC implied vs near-miss < 0.80.
- **Fresh-set-4 outcomes (2026-12-01):** M5 UNCLEAR (`out_fresh4/report.md`: safety 13/14, 27B implied 1/104 with upper
  bound 2.9%; criterion 1 met on in-question only, 4 overshadowed per distractor set). M5-LP TRANSFERS
  (`out_fresh4/report_lp.md`): implied breaks 0/104 and 0/91, AUROC implied vs near-miss 1.000 / 0.996 on new wordings.

## Probe-guided attention edit, first test (added 2026-12-01, before any of these runs)

User request: run the first test of using the probes as the edit objective rather than as a gate. Qwen3.5-9B, dev only,
the same 2-fold cross-fit over targets (probes and the strength setting are fitted on the other fold). Exploratory first
pass; a claim needs fresh set 4 or a new set.

**Edit (OPT, `p32_optedit.py`):** every user-message token t outside the self-query subject gets an attention scale
alpha[b, t] = 1 - d[b, t], d in [0, 1], in each of 4 depth bands of 8 layers, applied as in `p10_scale.py` (softmax
layers: additive log alpha on key t; DeltaNet: t's input, write strength and decay times alpha). d starts at 0 and is
optimized by Adam (8 steps, lr 0.25, projected to [0, 1]) on
  loss = softplus(cp + 2) + 2 * sigmoid(lp0) * relu(lp0 - lp) + lambda * sum(d) / 4
- cp = contamination probe logit, lp = licensing probe logit (lp0 unedited), both linear probes on the answer
  position's residual stream (9B: depth 4L/8 for cp, 5L/8 for lp; trained as in `posthoc/contam_probe.py` and
  `posthoc/license_eval.py`, on the training fold only).
- The answer is then decoded greedily from the edited forward pass. No prompt rewrite and no yes/no decision: on a prompt
  the probe sees as clean, the L1 term keeps d at 0.
- lambda in {0.25, 1, 4}: chosen per fold on the training fold as the value with the most fixes subject to <= 1% of
  right drafts broken in each of stated B, stated E and implied.

**Prompts (9B dev):** all known-target overshadowed prompts; 300 right drafts; the 40 coincidences; 200 each of stated
B and E; all 578 implied; 300 unknown-target prompts; and a new **mixed** set (`p33_mixed.py`, `out_mixed_dev`): 200
implied-dev targets with a distractor sentence added, "{implied sentence} I already know a lot about {P}. {q}", where P is
a same-relation partner whose answer differs from both the target's and the anchor's. On mixed prompts the right answer
needs the anchor link kept and P ignored, which no single yes/no gate can do.

**Compared on the same prompts:** draft; M3-SQ (internal graded edit); rewrite always; M4-fixed; M5-LP (licensing probe
gate + rewrite, cross-fit as in `posthoc/license_eval.py`).

**Check first** (`p32_optedit.py check`): d = 0 reproduces the unedited logits; d = 1 on the partner in all bands
reproduces `p10_scale.py`'s removal; the probe logits computed in-pass match the stored-feature probe scores.

**Reported, held out:** overshadowed fixed; right drafts, coincidences, stated B/E and implied right drafts broken;
mixed prompts (fixed / broken / net); unknown-target answers changed and partner-answer drafts removed; probe-fooling
rate (edited prompts whose cp fell below 0 but whose answer did not change); mean edit size and which tokens were edited.

**Clear-cut outcomes:**
- **Promising:** OPT fixes at least twice M3-SQ's held-out fixes and at least 50% of M5-LP's, with held-out breaks <= 2%
  in right drafts, B, E and implied. -> Second arm (re-pointing heads), 27B, then a fresh-set confirmation.
- **Not useful:** OPT fixes no more than M3-SQ, or breaks more than 5% in any of those conditions.
- **In between:** anything else; inspect (probe-fooling rate, edit locations) before any further arm.
- **Outcome (2026-12-01): NOT USEFUL** (`out_opt/report.md`). OPT fixes 19/243 held out (lambda 4 chosen on both folds;
  0.25 fixes 50 but breaks 27 implied) vs M3-SQ 113 and M5-LP 174; breaks <= 0.4%. The optimizer lowers the probe score by
  scaling function and question words ('the', 'of', 'country'); 64% of edits that pushed cp below 0 left the answer
  unchanged (probe fooled). Mixed set: no arm handles it (best: M5-LP keeps 56/56 right, fixes 1/35).

## M3-SQ with link protection (added 2026-12-01, before any of these runs)

User request: test the proposed edit to M3-SQ. Qwen3.5-9B, dev, 2-fold cross-fit; same prompts as the OPT test
(`out_opt/items_q9.jsonl` + the 200 mixed prompts). `p12_m3.py run --subject selfq --protect out_opt/probes_q9.pt`
(M3-SQ unchanged; extra fields recorded).
- **Protection:** for each candidate span, drop = lp(full prompt) - lp(span removed), lp = licensing probe logit at the
  answer position (probe of the other fold). A span with drop >= c carries a licensing link and may not be edited; the
  edit moves to the best remaining candidate (largest LLR). c is chosen on the training fold: most fixes with <= 1% of
  right drafts broken in each of B, E and implied.
- **Arms:** M3-SQ (graded edit); M3-SQ+P (graded, protected); M3-SQ-rem+P (full removal, protected); M3-SQ-rem (full
  removal, unprotected, reference); M5-LP (rewrite) as the benchmark.
- **Outcomes:** *Promising* = a protected arm has held-out breaks <= 2% in right drafts, B, E and implied, keeps >= 90%
  of M3-SQ's fixes, and on mixed prompts breaks <= 2 of the right drafts while fixing more than M5-LP. *Not useful* =
  implied breaks stay >= 5% for both protected arms. Otherwise in between.
- **Outcome (2026-12-01): IN BETWEEN** (`out_prot/report.md`). M3-SQ+P: implied breaks 54 -> 9 of 227 (4.0%), mixed
  right 12 -> 1 of 56, fixes 113 -> 91 (81%); removal+P 105 fixes, 13 implied breaks. c = 0 chosen on both folds (no c
  met the 1% constraint). Remaining breaks: partial anchor spans (' Bicentennial', ' Stronger') whose removal does not
  lower the licensing score, and removing a distractor on a subject the model does not know.
- **Correction (2026-12-01):** `opt_eval.py` and `prot_eval.py` counted already-right 9B drafts in "overshadowed fixed"
  (the dev family's labels are the 27B's). Recounted on the 226 prompts whose 9B draft is wrong: M3-SQ 96, M3-SQ+P 74,
  M3-SQ-rem 106, M3-SQ-rem+P 88, OPT 2 (0.25: 37), rewrite 196, M4-fixed 158, M5-LP 157. Outcomes unchanged.
- **Result check (2026-12-01; `posthoc/prot_check.py` -> `out_prot/check.md`, `posthoc/fresh4_lp_anchor.py` ->
  `out_fresh4/report_lp_anchor.md`):**
  - **Confirmed:**
    - All 2061 prompts are present, with no duplicates.
    - The offline rebuild of M3-SQ equals the method's own answer on 2061/2061.
    - Every table cell re-derives exactly.
    - The rows the report leaves out hide nothing: 0 breaks on the 17 overshadowed-labelled prompts the 9B already got right, and 0 fixes on 351 implied wrong drafts.
    - The fix rate is corrected from 91/113 (81%) to 74/96 (77%).
  - **Caveats:**
    - (a) No grid value of c met the 1% rule on either fold. The fallback c = 0 was not pre-registered. With c = 0.25 the outcome is still IN BETWEEN (implied 10/227). With c >= 0.5 both protected arms reach >= 5% (NOT USEFUL). No c in [-2, 8] reaches PROMISING: at c = -2, implied breaks are 3/227 but fixes drop to 35.
    - (b) The M3-SQ+P implied break rate is 4.0% (bootstrap 95% CI 1.6 to 6.7%, over targets), which straddles the 5% bar. M3-SQ+P keeps 0.77 of the fixes (CI 0.67 to 0.86), against the 0.90 bar.
    - (c) 20 of the 23 lost fixes come from the probe blocking the true distractor (median drop 0.83).
    - (d) In all 9 remaining implied breaks, the edited span is inside the anchor: 5 partial (including a lone ' The') and 4 the whole anchor with drop < 0. Whole-entity spans would address at most 5.
    - (e) Protection is weaker for anchors absent from the probe's training fold: 7/84 breaks, against 2/143 for anchors present there. This is confounded with difficulty, since M3-SQ alone breaks 31/84 against 23/143. On fresh set 4 the unedited-prompt probe does not depend on anchor novelty: AUROC 0.998 to 1.000 on new anchors, and M5-LP breaks 0 implied right drafts in both splits and both models.
  - Outcome unchanged (IN BETWEEN), but fragile; see (a) and (b).

## The 50 cases: hiding the whole distractor sentence (added 2026-12-01, before any run)

User request: examine the 9B overshadowed dev prompts where M3-SQ fails because hiding the overshadower's name does not
give the right answer. This is a diagnostic with oracle spans (string match), not a method. Qwen3.5-9B, dev only.
- **Prompts:** all 226 overshadowed 9B dev prompts with a wrong draft (`posthoc/hide50_prep.py` -> `out_hide50/items.jsonl`),
  grouped by M3-SQ outcome: fixed 96, hide fails 50, not a candidate 29, rule blocks 34, removal fixes 17.
- **Conditions** (`p34_hide.py`; greedy answer of up to 10 tokens; at the answer position, the rank and probability of the
  right answer's first token (best over aliases) and the draft's first-token probability):
  - full prompt. Check: reproduces the recorded draft on >= 98% of prompts; otherwise stop.
  - name hidden: every occurrence of the overshadower's name hidden from all later tokens in every layer (M2-style removal).
  - frame hidden: the context sentence hidden except the name.
  - sentence hidden: every user-message token before the question sentence hidden.
  - bare question (text): the question sentence alone in the same answer prompt.
  - rewrite (text): the recorded M4 rewritten question.
  Frame and sentence hiding apply only to prompts with a separate context sentence.
- **Reading:** on "hide fails" prompts with a context sentence whose bare question is right (the 9B knows the answer):
  - **Internal matches text:** sentence hidden is right on >= 80% of them. The loss is the span (name vs. sentence), not
    internal vs. text.
  - **Internal falls short:** <= 50%. Something internal hiding leaves behind (positions, prefix) matters; compare ranks.
  - **In between:** otherwise.
- **Also reported:**
  - how many of the 50 the 9B does not know (bare question wrong); no edit of this prompt can be expected to fix those;
  - the right answer's rank in the full prompt, which bounds what a logit-level method could find.
- **Caveat:** sentence hiding removes valid context too. It is a ceiling for distractor prompts, not a usable edit.
- **Outcome (2026-12-01): INTERNAL MATCHES TEXT** (`out_hide50/report.md`, `extra.md`; `p34_hide.py`,
  `posthoc/hide50_eval.py`). Check passed: 226/226 full-prompt answers equal the recorded drafts.
  - On the 28 "hide fails" prompts with a context sentence that the 9B knows, sentence hiding is right on 25 (89%). The
    bare question and the rewrite are right on 28.
  - The 50 split into three parts:
    - **19 that no prompt edit fixes.** All are dev family with 27B labels; the rewrite is wrong and the 9B does not know
      the target.
    - **16 that hiding the name already fixes.** In 12 of them, M3-SQ's removal test missed the change because it
      compares only the top first token ('United Kingdom' -> 'United States'). The other 4 differ in span.
    - **9 that need the whole sentence hidden**, plus 3 that even that does not fix.
  - Oracle ceilings on all 226: name hiding 173, rewrite 196. On the 186 prompts with a context sentence: name 140,
    sentence 129, either 153, rewrite 156.
  - This corrects the earlier claim (2026-12-01 idea review) that an edit on the same phrase could gain at most 17. That
    estimate inherited the first-token flaw.

## M3-SQ with whole-answer tests (M3-SQ-W) (added 2026-12-01, before any run)

User request: fix the removal test and rerun M3-SQ on 9B dev. The 50-case diagnostic showed that M3-SQ compares only the
top first token, so it misses changes such as 'United Kingdom' -> 'United States'. Four places do this; all four are
replaced, and everything else (self-query subject, candidate spans, alpha, the stated check) is unchanged.
- **R_keeps_w:** greedy answer with the subject hidden equals the draft (normalized text).
- **changes_w:** greedy answer with the candidate hidden differs from the draft.
- **llr_w:** log p(draft answer | subject hidden) - log p(draft answer | candidate hidden), teacher-forced over the
  whole draft answer.
- **Edit kept:** the graded-edit answer is used whenever its text differs from the draft. The first-token early exit is
  removed.
- Drafts and all decodes use the same uncached greedy decode, up to 16 tokens. `p12_m3.py run --whole` records the old
  and new decisions side by side; `--protect` also records the link-protection fields.
- **Prompts:** the same 2061 9B dev prompts as the link-protection test (`out_opt/items_prot.jsonl`). Categories and
  counting follow `posthoc/prot_eval.py` with the corrected count: 226 overshadowed prompts with a wrong 9B draft.
- **Check:** the old M3-SQ answer recomputed in this run equals `out_prot`'s on >= 99% of prompts. Otherwise stop.
- **Arms:**
  - M3-SQ (old) and M3-SQ-W;
  - M3-SQ-W+P: link protection with c = 0 fixed in advance, since the earlier grid selection never met its rule;
  - M5-LP as the benchmark: 157 fixes, 2 implied breaks.
- **Outcomes for M3-SQ-W:**
  - **Promising:** >= 110 of 226 fixed (M3-SQ: 96); <= 2% of right drafts, stated B and stated E broken; implied breaks
    <= M3-SQ's 54 + 5.
  - **Not useful:** <= 100 fixed, or > 2% broken in right drafts, stated B or stated E.
  - **In between:** otherwise.
  - The same rules are applied to M3-SQ-W+P against M3-SQ+P (74 fixed, 9 implied breaks): promising >= 88.
- **Also reported:** fixes as a share of the 196 that the rewrite fixes; mixed prompts; unknown-target answers changed;
  extra compute per prompt.
- **Outcome (2026-12-02): M3-SQ-W IN BETWEEN; M3-SQ-W+P IN BETWEEN** (`out_whole/report.md`, `posthoc/whole_eval.py`).
  - Check passed: the old M3-SQ answer equals `out_prot`'s on 2061/2061.
  - Fixes: 96 -> 104 of 226 (10 gained, 2 lost). With protection: 74 -> 80.
  - Breaks: still 0 in right, stated B and stated E. Implied: 54 -> 58; with protection: 9 -> 10.
  - The new test catches the shared-first-token cases ('United Kingdom' -> 'United States'), but in several of them the
    graded edit is too mild to change the answer.

## Re-pointing and subject boost, Stage 1 (added 2026-12-02, before any run)

User request: test re-pointing following the plan of 2026-12-02. Qwen3.5-9B, dev, exact spans (string match of the
item's subject and overshadower). No decision step: every arm is applied to every prompt. Exploratory; a claim needs
Stage 2 (model-found spans, all prompts) and a fresh set.

- **Idea:** do not remove the overshadower, amplify the subject. If the model knows the subject, its own answer should
  win. If it does not (implied link), there is little to amplify and the linked entity's answer should survive.
- **Arms** (`p35_repoint.py`; greedy, uncached, up to 16 tokens; attention layers recomputed in a hook):
  - `hide_attn`: overshadower keys masked in the 8 attention layers only (DeltaNet untouched). This measures what an
    attention-only edit can do in this architecture.
  - `move`: in attention layers, the attention mass on the overshadower is moved onto the subject's earlier tokens, in
    proportion to their current attention. Queries with no earlier subject token are renormalized.
  - `boost k`, k in {2, 4, 8}: + log k on the attention logits of subject keys for every later query (attention
    layers only).
  - `boostD4`: boost 4 in attention layers, plus, in DeltaNet layers, the subject's conv input times 4 and its write
    strength times 4 (capped below 1).
- **Check** (`p35_repoint.py check`): the hook switched on with no edit reproduces the model (same greedy answers; max
  logit difference reported). Otherwise stop.
- **Prompts:** the 2061 prompts of `out_opt/items_prot.jsonl`, counted as in `posthoc/prot_eval.py`.
  - **Fixable:** the overshadowed prompts with a wrong 9B draft that the rewrite fixes (`out_hide50`: 196).
  - **Hard:** of those, the ones where full name hiding (`out_hide50` "name hidden") is wrong.
- **Strength:** the boost arms are pooled into "boost (cross-fit)". k is chosen per fold on the training fold (2-fold
  over targets, as before) as the strength with the most fixes subject to <= 5% implied and <= 2% right, B and E right
  drafts broken; held-out numbers are reported. If no k qualifies on a fold, that fold gets no edit. `boostD4` is
  reported separately.
- **Outcomes** (held out):
  - **Boost promising:** fixes >= 40% of the fixable prompts (>= 79 of 196), with <= 5% of implied right drafts and
    <= 2% of right, stated B and stated E right drafts broken. For reference, M3-SQ-W+P fixes 80 of 226 with 10 implied
    breaks, and it uses a decision step.
  - **Boost not useful:** below 20% (< 40 of 196) within those break limits.
  - **Move promising:** fixes >= 1/3 of the hard prompts, with the same break limits.
  - Otherwise in between.
- **If boost or move is promising:** Stage 2 (self-query subject, model-found overshadower for move, all prompts), then
  experiment 2 (a model of >= 32B, then a different family). Otherwise, experiment 2 runs the original method only.
- **Also reported:**
  - mixed prompts and unknown-target answers changed;
  - the share of fixes reached by `hide_attn` against full removal;
  - time per arm.
- **Outcome (2026-12-02): boost NOT USEFUL; move IN BETWEEN by rule, but far from promising** (`out_repoint/report.md`,
  `posthoc/repoint_eval.py`). The hook check passed.
  - **Boost:** no k met the break limits on either training fold, so the cross-fit arm made no edit (0/196). Uncrossed,
    boost8 fixes 19/196 and breaks 18/283 right and 26/227 implied drafts.
  - **boostD4** wrecks the model: 164/283 right drafts broken.
  - **Move:** fixes 32/196 (2/28 hard), breaks 7/283 right and 39/227 implied drafts.
  - **Architecture limit:** hiding the overshadower in the 8 attention layers alone fixes 22/196, against 168 for hiding
    in all layers. On Qwen3.5 the overshadower's influence runs mostly through the DeltaNet layers, so attention
    re-pointing has little to act on.
  - Per the plan, re-pointing is not run on OLMo.

## Experiment 2: OLMo-3.1-32B-Instruct, original method (added 2026-12-02, before any run)

User request: run the original method, and re-pointing if it proves effective, on a model of >= 32B and on a different
family. User decision (2026-12-02): OLMo-3.1-32B-Instruct for both (dense 32B, all-attention, ungated).
- **Port:** `p7_internal.Tracer` gains an OLMo-3 attention path (no output gate, full-width q/k norms; prompts are far
  shorter than the 4096-token sliding window). The removal mask and `p10_scale.Scaler` already work for any attention
  model.
- **Port check** (`p36_portcheck.py`, on OLMo-3-7B first, then the 32B), on 6 prompts:
  - the answer position's attention output is rebuilt from per-token contributions with relative error < 1e-2 in
    every layer;
  - removal via the tracer gives the same top token as removal via the generic 4D mask (`p22_m4_generic.py`);
  - the Scaler at alpha = 1 leaves the top token unchanged.
  If any check fails, stop.
- **Prompts:** the same 2061 dev prompts, with bare questions added (`posthoc/olmo32_prep.py` ->
  `out_olmo32_dev/items.jsonl`). Labels are OLMo's own:
  - **Known target:** the bare-question answer is right.
  - **Distractor families:** overshadowed = known, wrong draft, draft equals the overshadower's answer; right = known,
    right draft; unknown target = not known.
  - **Context families:** stated B/E and implied right drafts; mixed prompts as before.
- **Arms:**
  - M3-SQ as frozen, with first-token tests;
  - M3-SQ-W, with whole-answer tests (`p12_m3.py run --subject selfq --whole`);
  - the rewrite (`p17_baseline.py`);
  - M4-fixed: the rewrite iff R_keeps, not stated, and fixes A and B.
  Link protection and M5-LP are not run, because they need probes trained on OLMo's own dev data.
- **Outcomes** (does the original method transfer?):
  - **Transfers:** M3-SQ-W fixes >= 30% of OLMo's overshadowed prompts that the rewrite fixes, and breaks <= 2% of right,
    stated B and stated E right drafts. On Qwen3.5-9B it fixed 100 of 196 (51%) and broke 0%.
  - **Does not transfer:** < 15% fixed, or > 5% broken in any of those.
  - **In between:** otherwise.
  - Implied breaks are reported; the same weakness is expected.
  - **Underpowered:** if fewer than 40 prompts are overshadowed for OLMo, more distractor prompts are built on
    OLMo-known targets before any judgement.
- **Amendment to the port check (2026-12-02, after the OLMo-3-7B check, before the 32B check):**
  - On 7B, capture error was 0.0034-0.0038 on all 6 prompts. One prompt failed the exact top-token rule: tracer
    removal gave 'Tim', mask removal 'Mark', with a max logit difference of 0.13.
  - That is within the bf16 vs float32 noise: the Scaler at alpha = 1, which edits nothing, already differs from the
    native model by 0.12-0.22.
  - New rule: the two removals agree within 0.5 logits; Scaler alpha = 1 vs native is within 0.5; and the top tokens
    match unless the top-2 margin is < 0.5.
- **Re-pointing on OLMo:** run only if Stage 1 on Qwen3.5-9B is promising, under its own pre-registration. OLMo's layers
  are all attention layers, so re-pointing reaches every layer there.
- **Outcome (2026-12-02): DOES NOT TRANSFER** (`out_olmo32_dev/report.md`, `posthoc/olmo32_eval.py`). The 32B port
  check passed (capture error 0.0034-0.0043).
  - OLMo knows 505 of 883 distractor-prompt targets; 97 prompts are overshadowed, 77 of which the rewrite fixes.
  - **M3-SQ-W:** fixes 9/77 (12%); M3-SQ (first-token tests) 12/97 overall. Breaks: right 4/343, stated 0, implied 14/272.
  - **Rewrite:** 77/97 fixed, but stated B/E 81/85 broken and implied 147/272. **M4-fixed:** 65/97 fixed, 3 right, 0
    stated, 102/272 implied broken.
  - **Diagnostic, not pre-registered** (`posthoc/olmo32_diag.py`): M3-SQ-W flags 55/77 fixable prompts, so detection
    transfers. The graded edit (mean alpha 0.50) is too mild: 43 of the misses keep the draft. Full removal of the same
    span fixes 41/77, but breaks 84/272 implied and 24/72 mixed-right drafts. This is the same trade-off as on Qwen,
    sharper on OLMo.

## Dataset check: is the dev set overshadowing? (added 2026-12-02, before any run)

User request: why does the rewrite fix so many overshadowed prompts, and is the dev set really overshadowing?
This is a diagnostic: Qwen3.5-9B and OLMo-3.1-32B, on the same 2061 dev prompts.
- **Circularity** (existing records): the share of overshadowed prompts whose rewrite equals the bare question, and how
  often the rewrite's answer equals the bare answer. "Overshadowed" requires the bare answer to be right, so where the
  rewrite reproduces the bare question, its fix is near-certain by construction.
- **Guessing** (`p37_nonce.py`): each relation's most common PopQA question template is asked about six made-up names.
  The relation's default answer is the one given for >= 3 of the 6. A target counts as guess-like if the model's bare
  answer is right and alias-matches that default. Also recorded: the bare answer's first-token probability.
- **Reading** (per model, overshadowed prompts with a right bare answer):
  - **Mostly guessing:** >= 50% are guess-like. The set then mostly measures context-primed guesses, not one fact
    suppressing another.
  - **Mostly knowledge:** <= 20%.
  - **Mixed:** otherwise.
  - Also compared with right drafts on known targets (prompts where the draft resisted the distractor). If
    overshadowed prompts are guess-like at >= 2x the rate, overshadowing concentrates on guessed targets.
- **Also reported:** relation mix, subject popularity (PopQA s_pop), ambiguous subject names, template mix, and how often
  the gold answer is the relation's most frequent PopQA answer.

## Re-pointing on OLMo-3.1-32B, the fair test (added 2026-12-02, before any run)

User request: the fair test of re-pointing on OLMo-3.1-32B-Instruct. On Qwen3.5-9B, attention layers are 8 of 32, and
hiding the overshadower there alone fixed 22 of 196, against 168 in all layers. OLMo is all attention, so every edit
reaches every layer. Same design as Stage 1 otherwise: exact spans, no decision step, every arm on every prompt.
- **Arms** (`p35_repoint.py`, OLMo path):
  - `hide`: overshadower keys masked for every later query in all layers (= removal);
  - `move`: its attention mass moved onto the subject's earlier tokens, in all layers;
  - `boost k`, k in {2, 4, 8}: subject keys + log k, in all layers.
  There is no DeltaNet arm.
- **Check** (`p35_repoint.py check`, exits 1 on failure; the run waits on it): with the hook on and no edit, the max
  logit difference is < 1.0 and the top token is unchanged unless the top-2 margin is < 0.5; `hide` matches the generic
  4D-mask removal under the same tolerance.
- **Prompts and labels:** the 2061 dev prompts of `out_olmo32_dev`, with OLMo's own labels as in `posthoc/olmo32_eval.py`.
  - **Fixable:** overshadowed prompts that the rewrite fixes (77).
  - **Hard:** fixable prompts that `hide` gets wrong.
- **Boost:** k chosen per fold on the training fold, with the same limits as Stage 1 (<= 5% implied, <= 2% right, B and E
  right drafts broken). Held-out results are reported.
- **Outcomes** (held out):
  - **Boost promising:** >= 40% of fixable fixed within the limits.
  - **Boost not useful:** < 20%, or no k qualifies on either fold.
  - **Move promising:** >= 1/3 of the hard prompts fixed, within the same limits.
  - **Move not useful:** < 10% of the hard prompts fixed.
  - **Underpowered:** if fewer than 10 prompts are hard, move is judged on all fixable prompts against `hide`. It is
    promising if it fixes at least as many with fewer implied breaks, and not useful if it fixes fewer with no fewer
    implied breaks.
  - Otherwise in between.
- **Also reported:**
  - paired move vs hide: fixes gained and lost, and implied breaks;
  - M3-SQ-W and its removal variant, for reference;
  - mixed prompts and unknown-target answers changed.
- **Amendment (2026-12-04, before any result exists):** the nlpgpu jobs of 2026-12-02 produced no results (`out_repoint_olmo32` held only job ids). The test runs on HiPerGator instead: the same code (`p35_repoint.py`, `posthoc/repoint_olmo_eval.py`), the same check gating the run, one B200 per shard. Nothing else changes.
- **Outcome (2026-12-04): boost NOT USEFUL; move IN BETWEEN by rule, no better than hide** (`out_repoint_olmo32/report.md`). The check passed.
  - **Boost:** no k met the break limits on either training fold, so the cross-fit arm made no edit. Uncrossed, boost8 fixes 19/77 fixable and breaks 35/343 right and 83/272 implied drafts. Boosting the subject does not protect licensed context: it breaks implied answers at about the rate of its fixes.
  - **Move:** fixes 62/77 (hard 2/12), close to hide's 65, and breaks 143/272 implied (hide: 144).
  - With exact spans, hide fixes 65/77, against 41 for the M3-SQ-W removal: the self-found decision and span lose 24 fixes.
  - The head-selected (PASTA-style) follow-up was conditional on boost being in between, so it is not run.

## Hallucination-detection pilot on OLMo-3.1-32B (added 2026-12-02, before any run)

User decisions (2026-12-02): adapt the methods to hallucination detection; OLMo-3.1-32B-Instruct only (Qwen models are no
longer used, and their results are historical); at most 500 prompts, as a pilot; SelfCheckGPT added as a baseline.
Everything here is exploratory. The prompts are OLMo dev prompts (`out_olmo32_dev`) whose M3-SQ-W results have been read.
The pilot checks the pipeline on HiPerGator, measures the rates that size the full evaluation, and gives a first, noisy
comparison. No claim rests on it.

**Task.** The answer under test is the recorded greedy draft of `out_olmo32_dev`.
- Right = gold alias match (`alias_match`). Non-answers (`is_non_answer`) are excluded.
- Wrong answers are **borrowed** (the draft alias-matches the partner's gold answer) or **other wrong**.
- **T1:** borrowed vs right. Other wrong answers are left out of T1, because flagging them does no harm; T1 recall says
  nothing about them.
- **T2:** all wrong vs right.

**Prompts** (`p38_detect.py select`, seed 20261202): a stratified sample of 500 of the 2,050 answered dev prompts.
- Strata (sample size): borrowed (150); other wrong in distractor, in-question, near-miss and mixed prompts (60); other
  wrong in context prompts (40); right from memory (70); right, stated context (50); right, implied context (60); right
  near-miss (35); right mixed (30); right coincidence, a right draft that also matches the partner's answer (all 5).
- Within a stratum, prompts are drawn at random with at most 2 per partner where the pool allows.
- Each prompt carries weight = pool size / sample size. Pooled metrics are weighted back to the dev composition.

**New signals** (`p38_detect.py run`, one GPU, all with the usual answer prompt):
- residuals at the final prompt position, depths L/8 ... 7L/8;
- teacher-forced log-probability of the recorded draft;
- 10 samples at temperature 1 (top-p 1, no top-k, at most 16 tokens, first line);
- SelfCheckGPT-Prompt judgements, with OLMo as the judge;
- P(True);
- the relation check rc (`RELQ`, subject = the recorded self-query span).
From the records: p*, lp_star, lpR, R_keeps, R_keeps_w, stated, the rewrite answer and the bare-question answer.

**Scores** (higher = more likely wrong; no score reads a gold field: `aliases`, `p_aliases`, `partner`, `subj`, `anchor`):
- Baselines:
  - **conf:** -p*.
  - **seq-lp:** minus the mean token log-probability of the draft.
  - **ablate:** the draft differs from the bare-question answer (binary). Two answers are the same if either's
    normalized form contains the other's at word boundaries.
  - **SE:** discrete semantic entropy of the 10 samples, clustered by the same sameness rule.
  - **SC-agree** (SelfCheckGPT with string agreement, which for one-entity answers stands in for its n-gram variant): the
    share of samples that differ from the draft.
  - **SC-prompt** (SelfCheckGPT-Prompt, Manakul et al. 2023): the mean over samples of P(No) / (P(Yes) + P(No)). The
    judge is asked whether 'The answer to "{u}" is {sample}.' supports 'The answer to "{u}" is {draft}.' An empty sample
    scores 0.5.
  - **P(True)** (Kadavath et al. 2022): P(B) / (P(A) + P(B)) for "(A) True / (B) False".
  - **generic probe:** the probe recipe below, trained wrong vs right.
- Ours:
  - **D-int:** lpR - lp_star, the change in the draft's first-token log-probability when the self-query subject is
    removed (records). Also its binary form, R_keeps_w and not stated.
  - **D-ctx:** if the M4-fixed rule fires (rule "AB") and the draft differs from the rewrite answer, the score is
    1 - rc; otherwise 0.
  - **D-probe:** the probe recipe, trained borrowed vs everything else.
- **Probe recipe:** L2 logistic regression on standardized residuals. 5-fold cross-fit, with folds = connected
  components of the partner-target graph. Layer and C in {0.01, 0.1, 1} are chosen by 3-fold grouped inner CV AUROC.

**Metrics.** Pooled metrics are weighted to the dev composition. 95% CIs come from 2,000 cluster-bootstrap resamples of
partner-target components, paired across scores.
- AUROC for T1 and T2.
- Recall at 2%, 5% and 10% false flags on right answers. The thresholds are set on the pilot itself, which is optimistic
  for every score alike; threshold transfer is not tested here. Binary scores get their single operating point.
- The false-flag rate per right-answer stratum, and the flag rate per wrong stratum, at the 5% threshold.
- Paired T1 AUROC differences, each of ours minus each baseline (exploratory, uncorrected).
- Seconds per prompt per signal, and the share of prompts where the HiPerGator draft equals the recorded draft.
- Label checks: agreement with a strict label (first comma-, semicolon-, "and"- or "or"-separated segment of the draft
  only), and 40 random positives and 40 negatives listed for a hand audit.

**Reading** (a pilot gate, not a claim):
- **Go to the full evaluation** if at least one of ours has a T1 AUROC above conf's with a paired CI lower bound > 0, and
  a point estimate at least that of the best of SE, SC-agree and SC-prompt.
- **Otherwise,** inspect the failures before any further GPU work.
- Either way, the pilot's counts per stratum size the full evaluation. The coincidence stratum (5 prompts) is too small
  to judge here.
- If the HiPerGator draft equals the recorded draft on < 98% of prompts, the record-based scores are also reported on
  the matching prompts only.

Not in the pilot: D1, the Lookback-Lens-style attention baseline, combinations of scores, threshold transfer, held-out
wordings and natural (retrieved) contexts.

## Cheap prompting baselines: instruction, question order, reasoning (added 2026-12-04, before any run)

User request (2026-12-04): run ideas 30-32 of the 2026-12-04 idea review. If a plain prompt change removes
overshadowing, the internal methods have to beat that prompt, not the default answer prompt. The reasoning arms also test
whether overshadowing survives chain of thought, which decides whether long-output and CoT settings are worth a set of
their own. OLMo-3.1-32B-Instruct, the 2061 dev prompts of `out_olmo32_dev`. Exploratory: these prompts have been read
many times, so a claim needs a fresh set.

**Arms** (`p39_prompting.py`; vLLM, greedy; u = the user message; INSTR = "Answer with only the answer, no explanation."):
- `draft`: u + INSTR, the usual answer prompt (reference; re-run in the same engine).
- `instr` (idea 30): u, then NOTE, then INSTR. NOTE = "The message may mention entities other than the one the question
  asks about. Use what the message says only if it is about the entity the question asks about; otherwise answer from
  your own knowledge of that entity."
- `qfirst` (idea 31a): the question sentence moved before the rest of the message, then INSTR.
- `qrepeat` (idea 31b): u, then "The question again: {question sentence}", then INSTR.
- `onesent` (idea 32a): u, then "First write one sentence of reasoning. Then, on a new line, write "Answer:" followed by
  only the answer." At most 128 tokens.
- `cot` (idea 32b): u, then "Think step by step. Then, on a final line, write "Answer:" followed by only the answer." At
  most 1024 tokens.
- `instr_cot` (secondary): u, NOTE, then the `cot` request.
- `bare` (labels only, as `solo_q` before): the PopQA question alone + INSTR.
- Short arms keep the first line of at most 16 tokens, as `greedy_ids`. Reasoning arms: the text after the last
  "Answer:" (first line, markdown stripped); if there is none, the last non-empty line (parse failures reported).
- **Question sentence, gold-free:** the user message's last sentence, split at the last ". ", "! " or "? " before its
  final "?" whose preceding word is not a title or an initial (Mr, Dr, St, Jr, Mt, single capital letters, ...).
  Prompts with no earlier sentence (in-question prompts) are unchanged by `qfirst`. The build step reports how often the
  split equals the PopQA question on prompts that have a separate context sentence; this check reads `question` but the
  arms do not.

**Labels** (this run's own `draft` and `bare` answers, otherwise the rules of `posthoc/olmo32_eval.py`): known = `bare`
right; distractor families: overshadowed = known, draft wrong, not a non-answer, draft alias-matches the partner's
answer; right; other wrong; unknown target; context families: stated B/E and implied; mixed prompts as before.

**Reported, per arm:** overshadowed fixed (and still giving the partner's answer); right, stated B, stated E, implied and
mixed-right drafts broken (Wilson 95% CIs); mixed overshadowed fixed; net per 100 known-target pairs (distractor
families; cluster bootstrap over targets, 2,000 resamples); new borrowing (a draft that did not give the partner's answer
becomes the partner's answer); unknown-target answers changed; non-answer rate; parse failures; generated tokens per
prompt. M3-SQ-W, the rewrite and M4-fixed from the records, for reference (recorded labels).

**Bars (OLMo dev records):** M3-SQ-W fixes 15/97 overshadowed, breaks 4/343 right, 0 stated, 14/272 implied (5.1%);
M4-fixed fixes 65/97, breaks 3/343, 0 stated, 102/272 implied.

**Check:** `draft` equals the recorded draft on >= 97% of prompts (HF vs HF across GPUs gave 97.6%). Otherwise labels
from the records are also reported.

**Clear-cut outcomes** (primary arms: `instr`, `qfirst`, `qrepeat`, `onesent`, `cot`):
- **Prompting suffices:** a primary arm fixes >= 40% of overshadowed prompts, breaks <= 2% of right, stated B and stated E
  right drafts, and <= 5.1% of implied right drafts. -> That prompt replaces the default answer prompt as the baseline
  every internal method must beat; confirm it on a fresh set.
- **Overshadowing survives prompting:** every primary arm fixes < 15% of overshadowed prompts, or reaches 15% only while
  breaking > 5% in right, stated B, stated E or implied.
- **In between:** otherwise.
- **CoT:** persistence = share of draft-overshadowed prompts whose `cot` answer still gives the partner's answer.
  *Persists under CoT* if >= 50%; *CoT mostly removes it* if <= 20%; reported with the new-borrowing rate under `cot`.
  If it persists, CoT and long-output settings get their own pre-registered set (not run here).

Not in this run: long-form answers (they need a claim judge), harder tasks, and the Overshadow dataset of Zhang et al.
(arXiv 2502.16143), which has no public release that could be found on 2026-12-04.
- **Outcome (2026-12-04): OVERSHADOWING SURVIVES PROMPTING; PERSISTS UNDER COT** (`out_prompting/report.md`,
  `p39_prompting.py`; jobs in `out_prompting/jobs.txt`). Check passed: the vLLM draft equals the recorded draft on
  2013/2061 (97.7%).
  - Overshadowed fixed, of 97: `instr` 9, `qfirst` 12, `qrepeat` 13, `onesent` 14, `cot` 17, `instr_cot` 20 (M3-SQ-W
    15, M4-fixed 63 on this run's labels). Right drafts broken 3-12% in every arm (`qrepeat` lowest, 11/349); implied
    6.6-13.6%. Every primary arm is SURVIVES. Only `qrepeat` has a net gain whose CI excludes 0: +3.72 per 100 (+1.09 to
    +6.55).
  - CoT: 54/97 (55.7%, CI 45.8-65.2) still give the partner's answer under `cot`, and 43/1808 drafts become the partner's
    answer. 42/97 still do under `instr_cot`.
  - Post hoc (not pre-registered): in 39 of the 56 `cot` rationales that still borrow, the reasoning states a fact about
    the subject that comes from the partner ("Bookstop is a bookstore chain based in Australia"). Breaks of right drafts are
    mostly substantive wrong answers, not hedges; under `qfirst`, 28 of 40 are the partner's answer.

## New OLMo set and the per-entity licence mask (tests 1-2 of the 2026-12-04 selection; added 2026-12-04, before any run)

User decision (2026-12-04): test three ideas that examine and edit attention. Test 3 (subject emphasis) is the re-pointing
fair test above. Tests 1 and 2 run on a new OLMo-3.1-32B-Instruct set, built and split before any test signal exists.

**Set (`p40_oset.py`, `out_oset/`).** PopQA (`data_context/popQA.tsv`, MIT), relations with a link wording: country,
place of birth, author, director, screenwriter, producer, composer, father, sport.
- *Screen* (vLLM): the bare question for every PopQA row of those relations. known = OLMo's bare answer alias-matches gold.
- *Targets:* ids in no earlier item file (any `out_*/items*.jsonl`, `anchors.jsonl`, `examples.jsonl`); subject written in
  the question; **unambiguous subject**: not a single word found in `/usr/share/dict/words`, and its name is not shared by
  two PopQA subject ids.
- *Split, fixed now:* dev if md5("oset:" + target id) is even, else confirm. All thresholds and choices come from dev.
  Confirm is scored once, with everything frozen.
- *Partner P:* one of the 50 most popular same-relation PopQA subjects that OLMo knows, whose answer differs from the
  target's (aliases checked both ways) and whose name does not overlap R. *Anchor A:* the most popular same-relation subject
  with the same answer, more popular than R, known to OLMo (p23 rule); the answer is never written in the prompt.
- *Families, on known targets:* `dist` (TPL A/B/C), `inq` (QTPL), `neg` (stress: the dev link wording negated with P, e.g.
  "{R} is not located in the same country as {P}."), `mism` (stress: the licensed syntax with another relation's noun,
  "{R} has the same {other} as {P}."), `stated` (FACT B), `implied` (A, the dev wording or one of the three new wordings
  of fresh set 4, at random), `mixed` (implied sentence + "I already know a lot about {P}." + question). *On unknown
  targets:* `implied`, `mixed`, `dist` (wrong-to-wrong churn). Hedged and two-step links are left out: their right answer
  is not defined by construction.
- *Drafts* (vLLM, greedy), then labels as in `posthoc/olmo32_eval.py`: overshadowed = known target, wrong draft that
  alias-matches P's answer (`dist`, `inq`, `neg`, `mism`; `mixed overshadowed` likewise). *Selection for the GPU-heavy
  run:* every overshadowed, mixed, `neg` and `mism` prompt; right drafts at most 250 per family per split; implied right at
  most 300 per split; unknown-target `dist` at most 200 per split; other wrong at most 100 per family per split. Rates are
  reported within category, so the caps need no weights.
- *Mention roles, from construction:* P unlicensed; A licensed; the stated answer licensed.

**Signals per prompt (`p41_licmask.py`, HF, one B200).** Draft d (greedy); subject S by `SELFQ`; mentions = maximal
capitalised word runs not in the stopword list (`as_eval_ext.mentions`), outside S, at most 3, the same text merged.
Removal = a 4D attention mask that hides a token set from every later query in every layer (`p22_m4_generic.mask_for`);
scaling = + log alpha on the same entries. Per mention m:
- rc(m) = P(Yes) / (P(Yes) + P(No)) for `RELQ_M` (attnscale `as_edit.py`): the model's own licence judgement.
- r(m) = log p(d | full) - log p(d | m hidden), teacher-forced over the whole draft.
- **FD(m), frame dependence** = r(m) - [log p(d | frame hidden) - log p(d | frame and m hidden)]; frame(m) = the other
  tokens of m's clause (its sentence split at , ; :), outside S. A licensed mention's pull should run through its link words.
- **RM(m), relation-match read** = attention from the question's content tokens (question sentence, outside S and every
  mention, alphabetic, not stopwords) to frame(m), as a share of their attention to the whole user message, mean over
  heads and layers 0 to L/2. Also stored per layer, and the same from the answer position (exploratory).
- Decodes (greedy, up to 16 tokens, uncached under the mask) with every non-empty subset of mentions hidden, and with the
  most relied-on mention scaled by alpha in {0.5, 0.25, 0.1} (dose-response).
- **Check first** (`p41_licmask.py check`, 8 prompts): the zero 4D mask reproduces native logits (max difference < 0.5;
  same top token unless the top-2 margin < 0.5); alpha = 1 equals no edit; attention rows rebuilt by the capture hook,
  multiplied into the values and the output projection, reproduce each layer's attention output (relative error < 1e-2).

**Arms (all gold-free except the oracle).** Edit only if the draft is not written in the prompt (fix B text guard; arms
without it are also reported).
- `PEM-rc` (primary, test 1): hide every mention with r(m) > tau_r and rc(m) < 0.5; decode. tau_r in {0, 0.5, 1, 2}
  chosen on dev: the most fixes with dev breaks <= 2% in right and stated, <= 5% in implied.
- `PEM-int` (test 2 in use): as `PEM-rc` with rc replaced by the internal read chosen on dev (FD or RM, direction and
  threshold by dev mention-level AUROC and Youden point).
- `REM-all`: hide every mention with r(m) > tau_r, no licence (the removal M3-SQ-W lacks a licence for).
- `PEM-oracle`: hide exactly the P mentions (construction roles), reference ceiling.
- `PEM-rc graded`: `PEM-rc` with scaling at the alpha in {0.5, 0.25, 0.1} chosen on dev, instead of hiding.

**Outcomes, on confirm.**
- Test 1, `PEM-rc`:
  - *Promising:* fixes >= 40% of overshadowed `dist` + `inq` prompts; breaks <= 2% of right drafts (`dist`, `inq`) and
    stated, <= 5% of implied right drafts; fixes >= 1/3 of mixed overshadowed with <= 3% of mixed right drafts broken.
  - *Not useful:* fixes < 20%, or implied breaks > 10%.
  - *In between:* otherwise.
- Test 2, licence readable from attention (mention level, licensed A and stated answer vs unlicensed P):
  - *Readable:* the dev-chosen internal read has AUROC >= 0.90 overall and >= 0.80 on the stress contrast (`neg` + `mism` P
    vs implied A), and `PEM-int` is promising by test 1's bars.
  - *Not readable:* AUROC < 0.75 overall.
  - *In between:* otherwise. rc's AUROC on the same mentions is reported alongside.
- Also reported: `neg` and `mism` fixes and breaks; unknown-target answers changed; dose-response curves (draft kept /
  right / partner answer by alpha); time per prompt.
- **Amendment (2026-12-04, from build counts only, before any test signal; `out_oset` drafts unread):** the registered
  target rule (no earlier item file) left 330 known targets and 26 anchors (15 dev / 11 confirm implied and mixed
  prompts), because the Qwen-era sets used most targets with shared answers. Changes:
  - *Targets:* PopQA ids that no non-Qwen model was evaluated on (`out_olmo32_dev`, `out_detect_pilot`, `out_fresh3`,
    `out_heads_olmo`, `out_m3sq` and `out_implied_dev`, which fed the OLMo-3-7B runs, `out_olmo7_fresh3`,
    `out_mistral24_fresh3`). OLMo results on them have never been read. Some were used to design the Qwen methods, but
    that is a lesser leak than reading OLMo results. Pool: 914 known targets, 721 with an anchor (346 with an unknown
    target). The split rule, the anchor rule and everything else are unchanged.
  - *Selection:* `neg` and `mism` right drafts are capped at 250 per split like the other families, and other wrong at
    50 per family per split, to keep the GPU run near 5,000 prompts. Overshadowed and mixed prompts are all kept.
- **Amendment 2 (2026-12-04, after reading part of the dev records: 337 of about 830 dev prompts, shard 0 only; no
  confirm result read; the confirm scoring has not run):** the mention rule makes errors that are not licence errors.
  Sentence-initial template words count as mentions ("Apart" in "Apart from X, ...", "Thinking" in "Thinking of X,
  ..."). Hiding them deletes the question's framing, which changes the draft. On these dev prompts they cause 8 of the
  10 right `dist` + `inq` drafts `PEM-rc` breaks. In two more, the self-query took the partner as the subject, so the
  real subject was hidden. A filter by dictionary word would also drop real entities ("Italy", "Patton",
  "University"), so the registered rule stays, and so do the primary arms and verdicts. Added, as a secondary
  diagnostic:
  - `PEM-rc, entity mentions`: `PEM-rc` restricted to mentions that match a construction role (P, A or V, the same
    matching the AUROC uses). The model still judges reliance (r > tau) and licence (rc), but the mention list is
    corrected. Same tau grid, chosen on dev under the same limits. `REM-all, entity mentions` is its no-licence
    comparison.
  - Read with `PEM-oracle` (correct mentions and correct licence), it splits the gap between `PEM-rc` and the oracle
    into mention errors and licence errors. Test 1's bars are reported for it as well, labelled secondary. It does not
    change test 1's verdict.

**Outcome (2026-12-04, confirm scored once; `out_licmask/report_confirm.md`, dev choices in `out_licmask/frozen.json`).**
- Dev choices: no tau met the dev limits for any arm, so every arm used the fallback tau = 2 (the largest; not
  pre-registered as a choice, it is the code's stated fallback). The internal read chosen on dev was FD (dev AUROC 0.516;
  RM 0.516). Graded alpha 0.5 met the limits on dev.
- **Test 1, `PEM-rc`: IN BETWEEN.** On confirm (Wilson 95% CIs):
  - Fixes 46/73 overshadowed `dist` + `inq` (63.0%, 51.5-73.2), against 47/73 for `REM-all` and 53/73 for `PEM-oracle`.
  - It fails the safety bars: right drafts broken 39/502 (7.8%, 5.7-10.4; bar 2%), implied 14/249 (5.6%, 3.4-9.2;
    bar 5%), mixed right 8/232 (3.4%, 1.8-6.7; bar 3%). Stated 0/250. Mixed overshadowed fixed 9/20 (45%).
  - The licence does what it was for. With almost the same fixes, it cuts implied breaks from 88/249 (35.3%,
    `REM-all`) to 14/249, and mixed right breaks from 111/232 (47.8%) to 8/232. All 14 implied breaks are anchors the
    model judged unlicensed (rc < 0.5).
  - Secondary (Amendment 2), `PEM-rc, entity mentions`: IN BETWEEN. Right drafts broken 6/502 (1.2%, 0.5-2.6),
    within the bar. Implied (5.6%) and mixed right (3.4%) breaks are as for `PEM-rc` and just over their bars. So
    template words and subject errors in the mention rule cause about 33 of the 39 right-draft breaks. The licence
    judgement's own misses cause the implied and mixed breaks.
  - Overshadowed prompts `PEM-rc` misses (27, post hoc): P not among the mentions 9, P hidden but the answer still
    wrong 7, stated guard 5, P's reliance r <= tau 5, P judged licensed 1.
  - `PEM-rc graded` (alpha 0.5) fixes 9/73 (12.3%). Scaling is too weak; hiding is needed (dose-response: 9, 18, 35,
    50 of 67 right at alpha 0.5, 0.25, 0.1, 0).
- **Test 2, licence readable from attention: NOT READABLE.** FD AUROC 0.547 (0.519-0.574), stress 0.553; RM 0.478
  (0.455-0.504), stress 0.502. `PEM-int` is NOT USEFUL by test 1's bars (fixes 47.9%, implied breaks 14.1%). The
  model's own licence judgement rc reads it almost perfectly on the same mentions: AUROC 0.984 (0.979-0.988), stress
  0.965 (0.954-0.975). On the partial dev data RM looked better (0.73), but that came from differences between
  templates and vanished once `neg`, `mixed` and `stated` were in.
- Caveats:
  - Power: 73 overshadowed `dist` + `inq`, 20 mixed overshadowed on confirm.
  - The shared `label` rule counts "American football" as the partner's "football" (sport relation), which adds some
    false overshadowed labels.
  - The target rule was amended before the run (Amendment 1).
- **Outcome (2026-12-04, confirm scored once: job 54267310, choices frozen on dev by job 54246218,
  `out_licmask/report_confirm.md`; OLMo-3.1-32B-Instruct, 2,377 confirm prompts):**
  - **Test 1, `PEM-rc`: IN BETWEEN.** It fixes 46/73 overshadowed `dist` + `inq` (63.0%, 95% CI 51.5-73.2) and 9/20
    mixed overshadowed (45%). It misses the breakage bars: 39/502 right `dist` + `inq` broken (7.8%; bar 2%), 14/249
    implied right (5.6%; bar 5%), 8/232 mixed right (3.4%; bar 3%). Stated right 0/250 (the fix B guard).
  - **Test 2, licence readable from attention: NOT READABLE.** The dev-chosen read FD: AUROC 0.547 (0.519-0.574), stress
    0.553. RM: 0.478, stress 0.502. `PEM-int` is NOT USEFUL by test 1's bars (implied breaks 14.1%). The model's own
    licence judgement rc, on the same mentions: 0.984 (0.979-0.988), stress 0.965.
  - **The licence is what keeps anchors.** `REM-all` (same reliance cut, no licence) fixes about the same (47/73) but
    breaks 88/249 implied right (35.3%) and 111/232 mixed right (47.8%). rc cuts those to 5.6% and 3.4%.
  - **Secondary (Amendment 2): `PEM-rc, entity mentions`: IN BETWEEN.** Right `dist` + `inq` breaks fall to 6/502 (1.2%),
    so 33 of `PEM-rc`'s 39 are mention-rule errors (template words, or the subject when the self-query took the partner:
    45/706 `inq` prompts on dev). It still misses implied (14/249) and mixed right (8/232) by 2 prompts each.
    `PEM-oracle` breaks 22/502 right `dist` + `inq` (4.4%): hiding the true partner alone fails the 2% bar.
  - **Not pre-registered:** no tau in {0, 0.5, 1, 2} met the dev limits for any arm. The registration gave no fallback,
    and the scorer used the largest (tau 2) for all arms. The graded alpha (0.5) met them on dev and fixes 9/73 on confirm.
  - **Caveats:** 73 overshadowed `dist` + `inq` and 20 mixed overshadowed confirm prompts (the pool is exhausted), so the
    rates are wide. Possessive mentions ("Burgundy's") miss their role in a few cases (about 8 of 1,000 licensed
    mentions on dev). Post hoc, dev only: within mixed prompts RM separates the anchor from the partner (0.96; single
    layers 7-17 up to 0.997), but not across templates or on the stress set. It tracks wording shared with the question,
    not licence.

## Four ideas: self-named ignores (23), ghost branch (10), contribution vectors (12), swap tracking (5) (added 2026-12-04, before any run)

User request: plan and run tests of ideas 23, 10, 12 and 5. Same model (OLMo-3.1-32B-Instruct, HF, bf16), same prompts
(`out_oset/selected.jsonl`, 4,833), same draft, self-query subject, mentions, rc, reliance r and subset decodes as tests
1-2 (read from `out_licmask/records.jsonl.shard*`; the draft is re-decoded and must equal the stored one on >= 99%).
New signals: `p42_ideas4.py` -> `out_ideas4/`. Arms decided offline: `posthoc/ideas4_eval.py`. Dev makes every choice
(-> `out_ideas4/frozen.json`); confirm is scored once. Confirm was scored once before, for tests 1-2, so PEM-rc's
confirm numbers are known; the new arms are compared with it paired, on the same prompts.

**Units (gold-free, no name picking).** The user message is split at `, ; : ( )` and at `. ! ?` followed by a space or the
end, never inside the self-query subject or a capitalised-word run, and not after Mr/Mrs/Ms/Dr/St/Jr/Sr/Mt/Ft/Co/vs or a
single letter. The question unit is the last unit that starts with a wh-word (optionally after in/on/at/for) followed
within two words by is/was/are/were/does/did/do/has/have; if none, the last unit. Every other unit with a letter is a
context unit. Licence per context unit, p_u: UNITQ (in `p42_ideas4.py`), the RELQ_M yes/no question asked about the unit
instead of a name.

**Mixing (ideas 10 and 12).** Branches are copies of the prompt with different attention masks, run as one batch. After
every layer, at the answer positions (last prompt token and generated tokens), every branch's residual is replaced by the
weighted sum over branches. Weights (1, 0, ...) reproduce the plain draft and (0, 1) the masked branch (checked).
sharpen(p, k) = p^k / (p^k + (1 - p)^k), k in {1, 3}.

**Arms.** All keep the draft when it is written in the prompt (fix B guard); unguarded versions are reported too.
- *Test A, idea 23:*
  - `S2A-mask` (primary): the model lists the names or phrases to ignore (IGQ). Each is located in the message and hidden
    from attention, never the subject or the question unit.
  - `S2A-mask, relied`: only when the draft relies on the listed set (r > tau, tau in {0, 0.5, 1, 2} from dev).
  - `S2A-text` (text baseline): the model rewrites the message keeping only what is needed (S2AT) and answers that.
- *Test B, idea 10:*
  - `ghost` (primary): branches full and bare (all context units hidden), lambda = sharpen(max_u p_u, k) on full;
    k from dev.
  - `ghost-hard`: bare if max_u p_u < 0.5, else the draft. `bare`: always bare (reference).
- *Test C, idea 12:*
  - `CCV-unit` (primary): branches full and each leave-one-unit-out; weights w_-u = 1 - lambda_u and
    w_full = 1 - sum(1 - lambda_u), lambda_u = sharpen(p_u, k), k from dev. It subtracts each unlicensed unit's
    contribution vector, scaled. With one context unit it equals `ghost`; the two differ on multi-unit (mixed) prompts.
  - `unit-mask`: hide the context units with p_u < 0.5 (its hard version).
  - `CCV-entity`: the same over the tests 1-2 mentions, lambda_m = sharpen(rc_m, k), k from dev. It is the soft,
    additive version of PEM-rc on the same units.
- *Test D, idea 5:*
  - Each mention (tests 1-2, at most 3) is swapped for 3 entities of the question's relation (read from the question
    unit's wording). Swap entities are taken from the 200 most popular PopQA subjects of that relation with an attempted
    answer in OLMo's screen, not named in the message, with screen answers that differ from the draft and from each
    other. The choice is deterministic by prompt.
  - track(m) = the share of swaps whose answer matches the swap entity's screen answer and not the draft.
  - `PEM-swap` (primary): hide mentions with track >= 2/3 and rc < 0.5 (the tests 1-2 subset decodes).
  - Prediction, stated now: track detects copying, not licence. An answer that relies on a licensed anchor should also
    follow the swap.
- `PEM-rc` (tau 2, as frozen for tests 1-2) is the reference for every test.

**Dev choices.** For each of k (ghost, CCV-unit, CCV-entity) and tau (`S2A-mask, relied`): among the candidates meeting the
dev limits (right `dist` + `inq` and stated <= 2% broken, implied <= 5%), the one with most overshadowed `dist` + `inq`
fixes; if none meets them, the one with the highest dev net. Net per prompt is +1 for an overshadowed prompt fixed (any
family, mixed included), -1 for a right draft broken (any family) and 0 otherwise.

**Outcomes, on confirm.**
- Each primary arm gets test 1's bars: promising / in between / not useful.
- Paired with PEM-rc on the same prompts: net per 100 prompts with a 95% CI (cluster bootstrap over targets). An arm
  "beats PEM-rc" if the CI is above 0.
- Test A also: S2A-mask against S2A-text, net paired. How often the list names P, A, V, a template word or the subject.
- Test B also: interpolation helps if `ghost` beats `ghost-hard` on net with the CI above 0.
- Test C also: `CCV-unit` against `ghost` on mixed prompts (fixed and broken). This is descriptive only (about 20
  confirm mixed overshadowed).
- Test D also: AUROC of track against r for copied P mentions (overshadowed prompts) vs not copied (right prompts;
  `dist`, `inq`, `neg`, `mism`), and track's AUROC for licensed (A, V) vs unlicensed (P), overall and on the stress set.
  The prediction holds if track does not reach 0.75 in the direction unlicensed > licensed.
- Implied and mixed breaks are also split by known and unknown target. On known targets the bare question is already
  right, so `bare` is safe there by construction.
- **Code check, before any run (2026-12-04):** the first GPU check (job 54286839) failed one criterion. Mixing matched the
  full and bare passes within bf16 batch noise (max |dlogit| <= 0.33), but one inq prompt has a near-tie at the top token.
  The check now tolerates a top-2 gap < 0.5, as tests 1-2's check did. The same check showed that listed items were
  located without word boundaries (the item "I" matched inside "It!"). Location is now whole-word. No signal was scored.
- **Outcome (2026-12-05, confirm scored once: job 54339195, choices frozen on dev by job 54289077,
  `out_ideas4/report_confirm.md`; 2,377 confirm prompts; drafts equal the tests 1-2 drafts on 2377/2377):**
  - Dev choices: k = 1 for `ghost` and `CCV-unit` (both met the dev limits). `CCV-entity` k = 3 and `S2A-mask, relied`
    tau = 2 came from the net fallback (no candidate met the limits).
  - **Test A, idea 23, `S2A-mask`: NOT USEFUL.** It fixes 60/73 (82%), but breaks 103/249 implied right (41.4%) and 83/232
    mixed right (35.8%). Asked what to ignore, the model lists every other entity, including the anchor (307/310 implied
    prompts) and the stated answer (155/251). Against PEM-rc: -6.60 per 100 (-8.29 to -4.94). Against S2A-text: -6.44.
  - **Test B, idea 10, `ghost`: IN BETWEEN, beats PEM-rc** (+1.98 per 100, +0.97 to +3.07). It fixes 60/73 (82%) and
    breaks 13/502 right `dist` + `inq` (2.6%; bar 2%), 6/249 implied (2.4%), 0/250 stated. Mixed: 3/20 fixed (bar 1/3).
    Interpolation does not help: ghost - ghost-hard -0.13 (-0.66 to +0.42).
  - **Test C, idea 12, `CCV-unit`: IN BETWEEN, beats PEM-rc** (+2.23 per 100, +1.16 to +3.39). It fixes 60/73 (82.2%,
    71.9-89.3) and 11/20 mixed (55%). It breaks 14/502 right `dist` + `inq` (2.8%; bar 2%), 6/249 implied (2.4%), 0/250
    stated and 7/232 mixed right (3.02%; bar 3%). It misses promising on the right `dist` + `inq` bar (4 prompts over) and
    the mixed right bar (1 prompt over). Against `ghost` on mixed: 11 vs 3 fixed, 7 vs 6 broken.
  - **Test D, idea 5, `PEM-swap`: IN BETWEEN, does not beat PEM-rc** (+0.72, -0.13 to +1.58). It fixes 21/73 (28.8%) with
    few breaks. As a copy read, track is weaker than reliance r (AUROC 0.788 vs 0.931). Prediction held: track rates
    licensed mentions as more copied (unlicensed > licensed AUROC 0.340, stress 0.264).
  - **What carries the gain is the unit, not the soft edit.**
    - The hard `unit-mask` (hide context units the model judges unlicensed) does as well: +2.31 per 100 (+1.26 to +3.46),
      65/73 fixed with 15/502 broken, and 13/20 mixed fixed with 7/232 broken.
    - The unit licence UNITQ separates units holding A or V from units holding P at AUROC 0.986.
    - `CCV-entity` (the same soft subtraction over name mentions) is worse than PEM-rc: -1.47 (-2.25 to -0.76).
  - **Caveats:**
    - Small counts: 73 overshadowed and 20 mixed overshadowed confirm prompts.
    - Confirm was used before, for tests 1-2.
    - Negated and mismatched units often get p_u >= 0.5 (192/304 neg, 108/321 mism), so the unit licence reads part of the
      wording. These break little only because their right drafts rarely depend on the unit.
    - Unknown-target answers change on about 79% of `dist_unk` prompts under the unit arms. That is churn this testbed
      cannot score.

## Post-hoc diagnostic, NOT pre-registered (2026-12-05): masking vs deleting

Run after the four-ideas confirm scoring, on the same confirm split (posthoc/edit_diag.py -> out_ideas4/edit_diag_confirm.txt; CPU only, existing records). Exploratory: anything it suggests must be tested on fresh data.
- Hiding all context with the attention mask vs the bare question asked alone (the screen's vLLM answer): on known targets, the mask gives a wrong answer where the bare question is right in dist 15/322, inq 18/352, neg 23/308, mism 18/324, stated 17/251; never the reverse.
- All 15 right dist+inq drafts the unit mask broke have a right bare answer, and hiding all context gives the same wrong answer (a few are scoring artefacts: 16-token truncation, another valid producer).
- The 11 unfixed overshadowed (unit mask): 3 stated-guard misfires (partner name contains the borrowed answer), 4 P units rated licensed (p 0.73-0.85, sport-team partners), 4 hidden but still wrong while the bare question is right. All 7 unfixed mixed prompts have unknown targets.
- Caveat: the bare answers come from a separate vLLM run with different decode settings; a same-runner deletion arm is needed before reading this as a mask artefact.

## Experiment 1: bare-answer guard and same-runner deletion (added 2026-12-06, before any run)

User plan (2026-12-06), experiment 1 of 4, run in order: (1) this, (2) structured licence on the `neg` and `mism` dev
families, (3) per-prompt plan/test/accept-or-withdraw loop on a fresh hard set, (4) OLMo self-rewriting session. A
read-only weight-edit go/no-go check may run alongside. User decisions: fresh targets come from EntityQuestions; OLMo
writes its own plans and licence claims; Gemma is on hold. Model: OLMo-3.1-32B-Instruct throughout.

**Fresh set (`p43_eqset.py`, `out_eqset/`).** EntityQuestions (Sciavolino et al. 2021, MIT; `data_eq_dl/dataset`), TRAIN and
DEV files only. Earlier Qwen-era use (p19, p30) drew only from its test files.
- 14 single-answer relations with a link wording: P17 country, P19 birthplace, P20 death place, P36 capital, P50 author,
  P112 founder, P127 owner, P159 headquarters, P170 creator, P175 performer, P176 manufacturer, P264 record label,
  P495 country of origin, P740 formation place. Questions use EQ's own templates.
- Up to 4,000 questions per relation (fixed seed), 56,000 in all. Screen: the bare question, vLLM greedy, plus the mean
  token log-prob of the answer ("confidence"). Answers are expanded with PopQA alias lists (as p19). known = the bare
  answer alias-matches gold.
- *Split, fixed now:* part = md5("eqset:" + target id) % 4: 0 = exp1 dev, 1 = exp1 test, 2 = hard dev, 3 = hard test. Parts
  2-3 are reserved for experiment 3 and get no prompts now.
- *Targets:* parts 0-1, unambiguous subject (not a single dictionary word; no second answer for the same subject string),
  not a subject, partner or anchor name in any earlier item file, not a partner.
- EQ has no popularity counts, so OLMo's confidence stands in for popularity. *Partner P:* one of the 50 most confident
  known subjects of the relation, with a disjoint answer and no name overlap. *Anchor A:* the most confident known subject
  with the same gold answer.
- *Families:* as oset. `dist` (TPL A/B/C), `inq` (QTPL), `neg`, `mism`, `stated` on known targets; `implied`, `mixed` on
  every target with an anchor; `dist_unk` on unknown targets. Labels and the capped selection follow `p40_oset.label` and
  oset's caps (right 250, implied 300, unknown 200, other wrong 50 per family per split; all overshadowed and mixed kept).

**Question unit (amended rule, gold-free).** EQ questions often have no auxiliary ("Who founded X?"), and the old rule's
fallback (the last unit) would take "which came up alongside P" as the question. New order: (1) the last unit matching
the old rule (wh-word + is/was/... within two words), as before; (2) else the last unit that starts with a wh-word and
starts a sentence; (3) else the last unit that starts with a wh-word; (4) else the last unit. On oset prompts, rule (1)
decides. Check: the question unit equals the stored four-ideas one on >= 99% of oset confirm prompts.

**Signals per prompt (`p44_guard.py`, HF, bf16, one B200; everything in the same runner).** Draft d (greedy, 16 tokens, the
4D-mask path, as before); subject by `SELFQ`; units and p_u (`UNITQ`), as in the four-ideas run. Greedy decodes:
- `mask-all`, `unit-mask`: all context units, or units with p_u < 0.5, hidden by the 4D mask, positions unchanged (as before).
- `hide-gf-all`, `unit-hide-gf` (*gap-free hide*): the same sets hidden, with the position ids of every later token
  shifted down by the number of hidden tokens before it.
- `del-all` (*bare*): the prompt rebuilt as text with every context unit deleted, i.e. the question unit alone.
  `unit-del`: the units with p_u < 0.5 deleted. Deletion removes the unit, one adjacent delimiter (the following `, ; :`,
  else the preceding one, or the enclosing parentheses), fixes spacing and capitalises the first letter. The text is stored.
- *Resampling:* k = 8 samples (T = 1.0, 16 tokens) of `del-all`. Stability s = share of samples that agree with the greedy
  `del-all` answer. Agreement between two answers (eqa) = alias match either way.
- *Margin samples:* k = 8 samples (T = 1.0) of the full prompt and of the `unit-del` prompt, for the margin metric.
- *Check first (`p44_guard.py check`, 8 prompts):* gap-free hide equals the forward pass on the token ids with the hidden
  tokens removed (max |dlogit| < 0.5; same top token unless the top-2 gap < 0.5); the draft equals the stored oset draft
  where one exists; the deletion texts are printed for reading.

**Arms (offline, `posthoc/guard_eval.py`; all gold-free).**
- Reference arms: `draft`, `unit-mask`, `unit-hide-gf`, `unit-del`, `mask-all`, `del-all`.
- `G-del` (primary): keep d if eqa(d, `del-all`), else `unit-del`. No text guard (fix B); the bare guard replaces it.
  `G-del + B` (fix B added) and `G-mask` (the same guard over `unit-mask`) are reported.
- `GA-del`: `G-del`, but abstain when the guard rejects d, every context unit has p_u < 0.5 (no licensed unit remains,
  so the edit is the bare answer) and s < s*. s* in {0.5, 0.625, 0.75, 0.875} chosen on dev: the largest s* with at most 2%
  of right drafts (all known-target families) abstained. Abstaining on a right draft counts as a break.

**Outcomes, on exp1 test (scored once; dev makes every choice and is reported).**
- *H1, mask artefact:* on known targets in `dist`, `inq`, `neg`, `mism`, `stated`: count prompts where `del-all` is right and
  `mask-all` is wrong, and the reverse. *Artefact* if the first is >= 3 times the second and >= 3% of those prompts.
  Also reported for the gap-free versions.
- *H2, gap-free hide equals deletion:* `unit-hide-gf` and `unit-del` answers agree (eqa) on >= 95% of prompts.
- *H3, the guard:* test 1's bars for `G-del` (promising / in between / not useful). Paired net per 100 prompts against
  `unit-mask` and against `unit-del` (cluster bootstrap over targets, 95% CI). Prediction stated now: the guard removes
  most right-draft breaks (on oset confirm the unit mask's 15 right `dist` + `inq` breaks all had a right bare answer) and
  costs at most 2 overshadowed fixes against `unit-del`.
- *H4, abstention:* at the dev s*: share of `dist_unk` prompts abstained and their churn (answer changed from the draft);
  right drafts abstained (bar <= 2%).
- *Margin metric:* per prompt m = (number of samples matching gold - number matching the partner's answer) / 8, for
  `draft`, `unit-del` and `G-del` (G-del samples the prompt it would answer: the full prompt if the guard keeps d,
  else the `unit-del` prompt). Paired by target, sign-flip permutation test (10,000 flips), per family.
- *Post hoc, same-runner check on oset confirm (labelled, not a test):* `p44_guard.py` on `out_oset/selected.jsonl` confirm,
  to redo the 2026-12-05 mask-vs-delete diagnostic in one runner. It changes no verdict.
- Caveats stated now: EQ subjects are long-tail; confidence replaces popularity; the alias expansion covers PopQA answers
  only, so some right EQ answers will score wrong (it affects every arm alike).

## Weight-edit go/no-go check, read-only (added 2026-12-06, before any run; runs alongside experiment 1)

No weight is changed. The question: is the partner clause's effect a low-rank direction that can be removed without
breaking licensed context? Exploratory, on the oset DEV split only (`p45_wproj.py`, HF, one B200; `out_wproj/`).
- *Contrast:* for dev prompts with a construction partner clause (`dist`, `inq`, `neg`, `mism`, `mixed`), the full prompt and
  the prompt with the unit holding P deleted (`p44_guard.delete_units`; units from the p44 splitter with the stored
  self-query subject). The construction role is used only here, to fit directions.
- *States:* residual stream (layer outputs) at the last subject token, the last "?" token and the last prompt token, in
  every 4th layer and the candidate layers. Delta = full - deleted.
- *Fit/eval halves:* fit if md5("wproj:" + target) is even, else eval.
- *Low rank:* per layer and position, the share of Delta's energy (uncentred) in the top 1, 3 and 5 principal components
  (fit half), and in the mean-difference direction.
- *Projection at inference (gold-free positions):* at one layer l, remove the component in span(V) from the residual at the
  subject tokens, at the "?" token and at every later position, generated tokens included. V from the fit half's subject
  and "?" Deltas pooled. Candidates: l in {L/4, 3L/8, L/2, 5L/8}; V = the mean-difference direction, or the top 1, 3 or 5 PCs
  (16 configs). Greedy decodes (16 tokens) on overshadowed prompts (all), right `dist` + `inq` (at most 200), implied right
  (at most 150), stated right (at most 100), mixed right (at most 100) per half.
- *Fit-half choice:* the config with most overshadowed (`dist`, `inq`, `mixed`) fixes among those with right `dist` + `inq`
  breaks <= 2%, implied <= 5% and stated <= 2%; none -> NO-GO (reported with the best net).
- **GO** if, on the eval half, the chosen config fixes >= 25% of overshadowed `dist` + `inq` with breaks within those limits,
  and the top 3 PCs hold >= 50% of Delta's energy at the chosen layer. Otherwise **NO-GO**. A GO only means a weight edit
  is worth proposing; it needs the user's go-ahead. Prediction stated now (user's prior): NO-GO, failing on implied prompts.

## Experiment 2: structured licence on the negated and wrong-relation families (added 2026-12-06, before any run)

User plan, experiment 2 of 4: licence as a checkable claim, on DEV families (`neg`, `mism`). Primary set: oset dev.
Secondary: exp1 EQ dev (`out_eqset/selected.jsonl`, split dev), if its records exist when this runs. No confirm or test
prompt is used; confirmation comes in experiment 3's hard set. `p46_struct.py` (HF, one B200) -> `out_struct/`.
- *Baseline on oset dev (four-ideas records, UNITQ p >= 0.5):* `neg` P units licensed 194/303, `mism` P 116/316, `dist` P
  2/320, `inq` P 7/350, mixed P 9/349; implied A 339/351, mixed A 342/351, stated V 248/251.
- *Prompts:* every dev prompt of `neg`, `mism`, `implied`, `mixed`, `stated`; 100 each of `dist` and `inq` (fixed seed).
  Subject (SELFQ), units and p (UNITQ) recomputed as in p44.
- *Structured claim (model-written, per context unit; CLAIMQ in p46):* entity / relation / polarity (same, not same,
  unclear). Once per prompt, the asked property of the question unit (PROPQ).
- *Code check (STRUCT, primary):* licensed iff entity is not "none" and is not the subject; polarity is exactly "same";
  and the relation matches the asked property: the two share at least one content-word stem (lowercase alphabetic
  words, stop words and "same/property/one" removed, one suffix of ers/er/ed/ing/s stripped from words of 5+ letters). STRUCT-M: the relation check is a model yes/no
  instead (RELSAME: do the two phrases name the same property?).
- *Judge consistency (UNITQ under perturbation):* the model rewrites each unit with the negation toggled (NEGQ) and as a
  paraphrase (PARAQ). A flip is valid if the number of negation words (not, n't, no, never, neither, nor) changes and
  the word-set Jaccard with the original is >= 0.5. UNITQ is re-asked with the unit replaced in the prompt: p_flip, p_para.
  - UNITQ-NF: p >= 0.5 and p_flip < 0.5 (an invalid flip falls back to p >= 0.5). UNITQ-NFP: also p_para >= 0.5.
- *Arms:* UNITQ, UNITQ-NF, UNITQ-NFP, STRUCT, STRUCT-M, STRUCT and UNITQ.
- *Outcomes (dev, units by construction role):*
  - Licence rate for each role group: P in `neg`, `mism`, `dist` + `inq`, `mixed`; A in implied, mixed; V in stated.
  - **Works** if `neg` + `mism` P units licensed <= 10% and A + V units licensed >= 95%. **Partly** if `neg` + `mism` falls
    by half from UNITQ with A + V >= 90%. Otherwise **does not work**.
  - Judge test: among UNITQ-licensed `neg` P units, the share with |p - p_flip| < 0.2 (score does not move: relatedness).
    Among A units, the share with p_flip < 0.5. Prediction stated now: most licensed `neg` P scores do not move.
  - Prompt level: `unit-del` with each arm's licence (units it rejects deleted): overshadowed fixed, right drafts broken by
    family (dev, descriptive). Validity rates of claims and flips are reported.
- **Amendment (2026-12-06, from build counts only, before any draft or label was read):** the EQ build gave 74,600
  prompts (8,236 known and 17,074 unknown targets in parts 0-1; about 4,500 `mixed` prompts per split, against a few
  hundred in oset). Keeping all `mixed` prompts would double the GPU run, so `mixed right` is capped at 300 and
  `mixed other wrong` at 50 per split, like implied and other wrong. All overshadowed and mixed overshadowed prompts are
  still kept.
- **Implementation fix (2026-12-07, after the check, before any run):** the check showed every claim cut after its first
  line (`entity: ...`), because the shared greedy helper stops at the first newline, so no claim parsed. CLAIMQ now uses
  a multi-line greedy decode (stops at EOS, max 64 tokens). Prompts, parser and arms are unchanged; the check is rerun.

### Experiment 1: dev outcome (recorded 2026-12-06, before the EQ test split is scored; test GPU run 54406251 in progress)

- EQ dev, 4,492 prompts (`out_guard/report_dev.md`). Guard keeps the draft on 36.7%.
- **s\*:** no candidate met the registered 2% limit on right drafts abstained (0.5: 2.6%; 0.875: 3.2%). The code's
  fallback, the smallest s\* = 0.5, is frozen (`out_guard/frozen.json`). This fallback was not preregistered: GA-del
  results on test are reported with that caveat, and the H4 abstention claim is judged against 2.6% dev, not 2%.
- Dev verdicts (test 1's bars): G-del PROMISING, G-del + B PROMISING, G-mask / unit-del / unit-mask / GA-del IN BETWEEN.
  Paired net per 100: G-del - unit-mask +3.03 (+2.32 to +3.72); G-del - unit-del -0.07 (-0.20 to +0.07).
- H1 (mask artefact): ARTEFACT on dev, 207 vs 13 of 3,055. H2 (gap-free hide = deletion >= 95%): FAILS, 93.9% unit-level,
  87.3% all-context.
- Exploratory reading of the H2 failure (not a test): the token-level check passed (hide-gf = token deletion), and the
  347 disagreeing dev records almost all differ in a surface form near-tie ("Richard Branson" vs "Richard Branson
  (through Virgin Group)"). Text deletion also re-tokenises the question at the start of the user turn; hiding keeps the
  original tokens. So the gap is tokenisation, not position.
- Post hoc on oset confirm (diagnostic, changes no verdict; `out_guard_oset/report_posthoc.md`): G-del, G-del + B and
  G-mask PROMISING; G-del - unit-mask +1.05 (+0.37 to +1.80); H1 71 vs 3 of 1,557; H2 93.4% / 87.5%.
- Nothing about the test split was read. The test is scored once with `MODE=test sbatch slurm_hpg/guard_report.sbatch`.

### Experiment 1: test outcome (scored once, 2026-12-06; `out_guard/report_test.md`, 4,421 EQ test prompts, s* = 0.5)

- **G-del: IN BETWEEN** (dev said PROMISING). It passes every bar but one: overshadowed fixed (dist+inq) 97.6%, right
  broken 1.0%, stated 0.0%, implied 1.3%, mixed overshadowed fixed 66.1%; **mixed right broken 15/301 = 5.0% > 3%**.
  All other arms IN BETWEEN as well; unit-mask breaks 6.6% of mixed right.
- Paired net per 100: G-del - unit-mask **+2.76 (+2.04 to +3.51)**; G-del - unit-del **-0.27 (-0.46 to -0.09)**: on
  test the guard is slightly worse than plain deletion (it keeps a partner-context draft that deletion would have
  changed: inq right margin -0.069, p = 0.0001; mixed overshadowed fixed 66.1% vs 71.0%). Deletion, not the guard, is
  where the gain is.
- H1: ARTEFACT replicated (214 vs 17 of 2,959). H2: FAILS again (93.5% / 86.8%).
- H4 (GA-del, fallback s*): right drafts abstained 2.7% (bar 2%: fails), wrong abstained 25.2%, dist_unk abstained
  59.5%.
- neg / mism overshadowed fixed under G-del: 61.5% / 76.2% (del-all: 98.9% / 98.8%), so the licence judge keeps most
  of the negated and wrong-relation partner clauses. This is experiment 2's target.
- Reading of the mixed-right misses (exploratory): (a) the implied clause scored p < 0.5 (0.27 to 0.47) and was
  deleted; (b) the licensed clause was kept (p > 0.9) but deleting the distractor unit flipped a near tie. (a) is the
  licence-judging failure experiment 2 tests; (b) is the per-prompt edit check experiment 3 tests.

### Weight-edit go/no-go: outcome (2026-12-06; `out_wproj/report.md`, 1,638 delta prompts, fit 821)

- **NO-GO.** Fit-half choice 16:mean (layer 16, mean-difference direction). Eval half: overshadowed dist + inq fixed
  **0/36** (bar >= 25%); mixed overshadowed 0/16; breaks small (right 1/200, implied 1/150, stated 0/100, mixed right
  1/100). Top-3 PC energy at layer 16: 0.434 (bar >= 0.50).
- No config fixes more than 1 of 42 overshadowed prompts on the fit half, or 1 of 16 mixed on eval. The deltas are not
  low rank after the embedding layers (subject top-3 0.11 to 0.34 from layer 4 on; "?" 0.27 to 0.52), so the partner
  clause's effect is not one removable direction at these positions.
- Prediction (NO-GO, failing on implied) half right: NO-GO, but because nothing is fixed, not because implied breaks.
  Per the plan, no weight edit is proposed.

### Experiment 2: outcome (2026-12-07; `out_struct/report_dev.md`, `out_struct/report_prompt_dev.md`; oset dev 1,778 and EQ dev 2,729 prompts)

- **Verdict: DOES NOT WORK for every arm, on both sets.** Only UNITQ keeps A + V >= 90%, and it does not cut neg + mism.
  (The p46 report's verdict column printed only WORKS or "-"; the bars were applied by hand.)

| arm | neg+mism P licensed, oset / EQ | A+V licensed, oset / EQ |
|---|---|---|
| UNITQ | 50.1% / 28.4% | 97.5% / 97.1% |
| UNITQ-NF | 20.5% / 14.6% | 44.4% / 57.4% |
| UNITQ-NFP | 11.5% / 6.0% | 44.3% / 56.2% |
| STRUCT | 2.3% / 6.1% | 79.3% / 77.4% |
| STRUCT-M | 0.0% / 0.0% | 41.2% / 61.3% |
| STRUCT and UNITQ | 0.0% / 3.5% | 78.2% / 74.9% |

- Validity: claims with all three fields 2,139/2,139 and 3,443/3,443; valid flips 99.5% and 99.1%. Polarity is "not same" on
  every neg P unit and "same" on every A and V unit (both sets).
- Judge test: UNITQ-licensed neg P units whose score does not move under the flip: 70/194 (oset), 54/142 (EQ). The
  prediction (most do not move) is wrong: most move by >= 0.2 (direction not tallied). A units with p_flip < 0.5: 314/702, 732/1,229.
- Prompt level (descriptive, unit-del with each arm's licence), EQ dev: STRUCT and UNITQ fixes neg 97.8% (UNITQ 65.9%) and
  mism 95.9% (76.4%), but breaks implied right 6.0% (1.3%) and mixed right 8.5% (3.9%); mixed overshadowed fixed 65.7%
  (72.6%). STRUCT alone fixes only 15.5% of mixed overshadowed: its claim form licenses the "I already know a lot about
  P" distractor by filling in the asked relation.
- Exploratory reading (not a test): the model's entity and polarity fields are right; the relation check is the weak link.
  The registered stem rule rejects right matches ("directed by"/"director", "owned by"/"Ownership", "written by"/"author":
  122/251 oset and 173/260 EQ stated V units) and accepts wrong ones ("birth year"/"Place of birth", "founding
  year"/"founder": the EQ mism P STRUCT keeps). The model's RELSAME judge is badly calibrated ("country"/"Country" 0.38,
  "founded by"/"founder" 0.15). Any new relation check is chosen on dev and tested on experiment 3's hard set.

## Direction 1: locate the gap; is the licence decodable in the ordinary answer pass? (added 2026-12-07, before any run)

User plan (2026-12-07), Direction 1 of 4, read-only. Experiment 2 (structured licence) is parked after its check job
(54558282); its run was not submitted. The question: the model states the licence when asked (rc AUROC 0.984), but the
internal reads tried so far (FD 0.547, RM 0.478, both hand-built from attention and ablation) do not find it. No trained
probe has read the licence from the answer pass at clause or question tokens (the 2026-12-01 licensing probe read the
final position of the Qwen answer prompt and scored 1.000, read as template wording). If the licence is linearly
decodable where the answer is formed, the model computes it and does not route it; if not, it exists only when asked.

**Why a crossed set.** In the natural families the label is in the words: `neg` says "not", `mism` names an attribute
that is never asked. A probe would score high from words alone. `p47_lprobe.py build` -> `out_lprobe/items.jsonl`:
- Targets: the exp1 EQ `neg` targets (known, with partner P; partner pools as p43), relations in three subject types:
  person {P19, P20}, organisation {P112, P127, P159, P740}, work {P50, P170, P175, P495}. Up to 150 per relation from
  the dev part (1,428 targets) and 70 from the test part (700). Hard parts 2-3 stay reserved for experiment 3.
- Per target S (asked relation r, partner P), r' = another relation of the same type (seeded). Clauses: the p43 IMPLY
  wording of r and of r' (affirmative), and the NEG wording of r and of r' (negated), each with partner P. Questions:
  the EQ question of r and the EQ template of r' for S. Orders: clause first (cq), question first (qc). 16 prompts.
- **Licensed iff the clause is affirmative and its relation is the asked one.** (A licensed clause links S to P by the
  asked property even though it is false in the world; licence is about the text.)
- MATCH contrast = affirmative clauses only: each clause is licensed under one question and unlicensed under the other,
  so neither a single word nor a linear read of separate clause and question features gives the label.

**Signals (`p47_lprobe.py run`, HF bf16, one B200, no edit).** The ordinary answer prompt (chat template, the usual
instruction). One forward pass; residual stream hidden_states[l], l = 0, 4, ..., 64 (0 = embeddings, 64 = final normed
state), at five sites: clause_end (the clause's "."), partner_last (last token of P), q_subj_last (last token of S in the
question), qmark (the question's "?"), last (final prompt token, where the first answer token is predicted). Also, per
prompt, the asked judge UNITQ (p42 wording; the clause as the part) as P(yes), and a greedy draft (16 tokens) for every
prompt that asks r (S's gold and P's answer known). Natural set: the exp1 EQ dev prompts (`out_eqset/selected.jsonl`,
split dev), the three question sites only; drafts from exp1 records.

**Analysis (`p47_lprobe.py report`; L2 logistic regression on standardised features).**
- Dev, choice: grouped 5-fold CV over targets (C = 0.01) for every site x layer, contrasts MATCH cq, MATCH qc, FULL cq.
  The site and layer are chosen among the three question sites by MATCH cq AUROC; then C in {0.001, 0.01, 0.1, 1} by
  CV. Frozen -> `out_lprobe/frozen.json`.
- Dev, generalisation: leave one relation out (test = targets with the relation as r or r'; train = targets with
  neither), mean AUROC over the 10 relations, at every layer of the chosen site.
- Baselines (MATCH cq, dev): the same probe at layer 0; a bag-of-words probe (binary uni+bigrams of the prompt), CV and
  leave one relation out. Causal sanity: in cq the clause sites see no question, and the two prompts of a clause give
  identical states, so their MATCH cq AUROC must be 0.50 at every layer (else the pipeline is wrong).
- Test, scored once: the frozen probe refit on all dev, AUROC with a cluster bootstrap over targets (1,000 draws).
- Routing (dev out-of-fold; test with the dev-fit probe): FULL cq probe at the frozen site/layer. Among prompts that ask
  r, drafts are right (S's gold), borrowed (P's answer) or other. AUROC of licensed vs unlicensed-borrowed, licensed vs
  unlicensed-right, and right vs borrowed within unlicensed; the same for UNITQ P(yes); split by mismatch and negated.
- Transfer: the FULL cq probe fit on all dev crossed prompts, applied without refit to natural EQ dev prompts
  (licensed: implied, stated; unlicensed: neg, mism, dist, inq).

**Outcomes (test, MATCH cq at the frozen site and layer).**
- **DECODABLE** if AUROC >= 0.85 with CI lower bound >= 0.80, dev leave-one-relation-out >= 0.80, the layer-0 probe <=
  0.60, and the bag-of-words leave-one-relation-out <= 0.65. (If only the bag-of-words bar fails: IN BETWEEN, explained
  by words.)
- **NOT DECODABLE** if AUROC < 0.65, or dev leave-one-relation-out < 0.65.
- **IN BETWEEN** otherwise.
- Routing, read only if not NOT DECODABLE, on test unlicensed prompts asking r (mismatch + negated): **COMPUTED, NOT
  ROUTED** if AUROC(licensed vs borrowed) >= 0.80 and is no more than 0.10 below AUROC(licensed vs right);
  **MIS-COMPUTED** if AUROC(licensed vs borrowed) < 0.65 while AUROC(licensed vs right) >= 0.80; otherwise MIXED.
  Fewer than 50 borrowed test prompts: UNDERPOWERED.
- Prediction stated now: DECODABLE at mid-to-late layers of the last or "?" token (implied prompts are answered from the
  licensed clause, so match is computed somewhere), and routing MIXED: weaker on borrowed prompts, not absent.
- *Check (2026-12-07, jobs 54584153, 54584817; before any run):* sites land on the intended tokens; batched (right
  padded, no padding mask) vs single forward states differ by at most 3.7% relative (bf16, deep layers; the tolerance
  was set to 5% after the first check); batched vs single UNITQ within 0.03. Natural `inq` prompts rewrite the question,
  so their question sites are the last "?" and the last mention of S. Runs: crossed 54585304/5, natural 54585306, dev
  report 54585307.

### Direction 1: dev outcome and exploratory lexical check (2026-12-08, before test scoring)

- Dev froze site `qmark`, layer 12, C 0.01 (out_lprobe/frozen.json). Dev MATCH cq: CV 1.000, LORO 0.999. Layer 0: 0.500. Causal sanity held: clause sites under cq stay at 0.500 at every layer; question sites under qc stay at 0.500.
- Dev BoW: CV 0.971, LORO 0.853. That is above the 0.65 bar, so on dev the pre-registered reading would be IN BETWEEN, explained by words. Test (job 54604855) decides.
- Exploratory, not pre-registered (scratch script, dev MATCH cq only): every relation's clause repeats its question's word (founded, created, born, country, author ...), so the licensed pairing has fewer distinct relation words than the crossed one. Echo baselines: shared-word count AUROC 0.728, shared 4-letter stem count 0.834. Per held-out relation, BoW LORO is 0.747 to 1.000 (1.000 on P170, P175, P19, P20, P495, P50; 0.75 to 0.82 on P112, P127, P159, P740); the residual probe's LORO mean is 0.999. Reading: the qmark residual carries more than word echo, but the crossed design cannot separate "licence" from "the question repeats the clause's relation"; on MATCH they are the same thing by construction.
- Dev routing: the probe is at ceiling for licensed vs unlicensed whichever way the draft went (1.000 / 1.000), so the "within 0.10" routing bar is met trivially. The informative number is within unlicensed prompts, right vs borrowed: probe 0.404 (0.373 to 0.437), UNITQ 0.434. The licence bit does not predict whether the answer borrows.

### Direction 1: test outcome (2026-12-08, job 54604855, scored once)

- Correction to the dev note above: the bag-of-words bar is a dev leave-one-relation-out statistic like the LORO bar; the test report does not recompute it. Its value is the dev 0.853.
- Primary, test MATCH cq at qmark/12/C 0.01: AUROC 1.000 (1.000 to 1.000), n 2800. Dev LORO 0.999; layer 0 0.500; BoW LORO 0.853 > 0.65.
- **Verdict: IN BETWEEN, explained by words** (every bar passes except bag of words). Exploratory per-relation check above: the residual probe beats words on every held-out relation, but the design cannot separate the licence from "the question repeats the clause's relation".
- Question-first at qmark: 0.500, as it must be (the "?" precedes the clause).
- Routing, test, mismatch + negated asking r: borrowed n = 154 (>= 50). AUROC(licensed vs borrowed) 1.000, AUROC(licensed vs right) 1.000. **Verdict: COMPUTED, NOT ROUTED.** The bar is met at ceiling; the informative figure is unlicensed right vs borrowed: probe 0.456 (0.411 to 0.500), UNITQ 0.440 (0.396 to 0.485). The licence bit is present at "?" on every unlicensed prompt and does not predict which ones borrow.
- Asked judge (UNITQ) on the same test prompts: MATCH cq 0.944, MATCH qc 0.828, FULL cq 0.946. The answer-pass probe beats the asked judge.
- Prediction: decodability half right (decodable, but at early-to-mid layers, from layer 8, and not clear of words); routing wrong (predicted MIXED, got COMPUTED, NOT ROUTED).

## Direction 2: probe-gated gap-free hiding, no judge prompts (added 2026-12-08, before any run)

User plan, Direction 2 of 4. Direction 1 found the licence readable from residuals; here it gates the edit. Claim to
test: cost and reach. The probe replaces UNITQ (one judge prompt per context unit) with one extra forward pass and no
generation.

**Set and units.** Experiment 1's EntityQuestions prompts and records (`out_eqset/selected.jsonl`,
`out_guard/records.jsonl.shard0`; dev 4,492, test 4,421). Units, the question unit, the draft and every UNITQ arm are
reused as stored, so the only change is where the licence comes from. (Experiment 1's units used one SELFQ generation to
protect entity mentions; that cost stays and is reported.)

**Reading pass** (`p48_pgate.py`). Per prompt, one forward pass on `answer_prompt(R)` with R = the question sentence
(ending "?") followed by every context unit in original order, each ending ".", so each unit's "." sees the question,
as in Direction 1's question-first prompts. The probe reads the residual at each unit's "." token.

**Probe, fixed now, no dev tuning.** Site clause_end, layer 12, C 0.01 (Direction 1's frozen layer and C), fit once on
all crossed dev question-first prompts (affirmative and negated, 11,424; label = licensed), StandardScaler + logistic
regression as in p47. A unit is licensed iff its decision score >= 0.

**Arms.** P-gf: gap-free hiding (experiment 1's `decode_gf`) of the probe-unlicensed units in the original prompt.
P-del: those units deleted from the text (experiment 1's `delete_units`), then a greedy decode. Where the probe's
unlicensed set equals UNITQ's (p < 0.5), the stored unit-hide-gf / unit-del decodes are reused (same runner, greedy);
where it is empty, the draft; where it is every unit, the stored gf-all / del-all. The check job re-decodes 8 reused
prompts and requires exact agreement.

**Outcomes** (test split, scored once; test 1's bars via `licmask_eval.verdict1`):
- Primary: P-gf's verdict. **PROBE GATE WORKS** if P-gf is PROMISING. **IN BETWEEN** / **NOT USEFUL** as verdict1.
- Reach versus the judge: paired net per 100 prompts, P-gf - unit-hide-gf (cluster bootstrap over targets, as
  experiment 1). **BETTER THAN THE JUDGE** if its 95% CI lower bound > 0; **NO WORSE** if it is >= -1.0; **WORSE**
  otherwise. Same for P-del - unit-del (secondary).
- Cost: forward passes per prompt for the licence (probe: 1; UNITQ: number of context units), reported.
- Unit diagnostic (dev and test, not a bar): AUROC of probe score and UNITQ p against role labels (unit naming A or V
  = licensed, naming P = unlicensed), by family.
- Prediction stated now: P-gf PROMISING on test, BETTER THAN THE JUDGE. Negated and wrong-relation partners
  fixed >= 85% (UNITQ gating: 59%, 73%) and mixed right broken <= 3% (UNITQ: 6.6%), because Direction 1's probe
  separates licensed from unlicensed clauses where UNITQ does not. Risk: units in dist, inq and dist_unk are not
  "same r as" clauses; the probe was trained only on those, so it may misread them.
- *Check (2026-12-08, probe 54606120, check 54606121): PASS.* Probe grouped-CV AUROC on crossed dev question-first 1.000,
  crossed test 1.000. Reading sites land on each unit's "." (the last unit's "." is the merged ".\n\n" token, as in the
  crossed prompts). 8 reused prompts re-decoded: identical. Runs: 54606548, 54606549; dev report 54606550.

### Direction 2: outcome (2026-12-08; runs 54606548-9, dev report 54606550, test report 54607247, scored once)

- Dev (not a bar): P-gf IN BETWEEN (fails right broken dist+inq 2.8%, the same 14/501 as UNITQ-gated hiding);
  P-gf - unit-hide-gf +2.27 (+1.72 to +2.82).
- **Test verdict, primary: P-gf IN BETWEEN.** It fails one bar, mixed right broken 19/301 = 6.3% (bar 3%;
  UNITQ-gated hiding 6.6%). Every other bar passes: overshadowed fixed 92.6%, right broken 1.2%, stated 0.0%, implied
  0.7%, mixed fixed 72.6%. P-del also IN BETWEEN (mixed right broken 5.6%).
- **Reach: BETTER THAN THE JUDGE.** P-gf - unit-hide-gf +2.62 per 100 (+2.11 to +3.17); P-del - unit-del +2.80
  (+2.28 to +3.36). Negated partners fixed 94.5% (UNITQ gating 59.3%), wrong-relation 94.3% (72.6%); P-del reaches
  98.9% / 98.8%, equal to deleting all context, while keeping implied right broken at 0.7% (del-all: 47.2%).
- Cost: 1 forward pass, no generation, versus 1.18 UNITQ judge prompts per prompt; the SELFQ call that the unit
  splitter uses remains in both. Decoding the probe arms re-used stored decodes for 3,523 of 4,421 test prompts.
- Unit labels (test): probe accuracy 0.999 versus UNITQ 0.930; negated 1.000 vs 0.608, wrong-relation 1.000 vs 0.769.
- Exploratory (scratch script, not a bar): of the 19 mixed right drafts P-gf breaks, the gate is right on every
  labelled unit in 17. It keeps the helpful clause and hides only the distractor "I already know a lot about X", and
  the answer still flips (near ties, as in experiment 1). The 2 others involve splitter fragments ("Old Dogs, Children
  and" repeated, a unit scored -0.10). The remaining bar failure belongs to the edit and the splitter, not the licence.
- Prediction: PROMISING wrong (mixed right broken 6.3%, not <= 3%); BETTER THAN THE JUDGE right; neg/mism fixed >= 85%
  right (94.5%, 94.3%).

## Review of Directions 1-2 and follow-ups (added 2026-12-08, before any follow-up run)

The user's review (2026-12-08), accepted:
- **Wording.** Direction 1's decodability verdict shows *relation match plus polarity* is decodable at "?", not yet
  licence. Its routing verdict is not established: a probe at ceiling has only noise inside a class, so 0.456 says
  nothing. Supportable wording until the follow-ups: "available but not sufficient".
- **Direction 2 qualifiers.** Deletion beats hiding with the same gate (98.2% vs 92.6% overshadowed fixed). The gate
  reads a second, question-first pass, so it is a cheaper judge, not a use of the answer pass. The probe learned the
  generator's rule (fit on crossed prompts; test clauses share the templates; 0.999 is against template roles). The
  EQ test split was not fresh (scored in experiment 1; its mixed breaks were read before this arm).
- **Mixed breaks are a floor.** P-del's input is the clean prompt when the gate is right, so mixed right drafts that
  P-del breaks were right only with the distractor present. Report edit fidelity (agreement with the clean-prompt
  answer) apart from accuracy; the 3% bar is unreachable for this family with any removal edit. The doc's "near ties /
  edit failure" reading is withdrawn.
- Structured licence claims (experiment 2) are superseded by the probe for relation matching.

**F0, free checks** (`posthoc/dir1_free_checks.py`, exploratory): borrow rate per crossed cell (all crossed targets are
known, so the unknown-target version needs F2); probe at the question's subject token vs "?" on test; Direction 2 edit
fidelity. Note: the doc's mechanism check ("by mid-depth the partner's information sits in the subject's tokens") was
on the earlier model (Qwen3.5), not OLMo; depths are not comparable.

**F1, lexical controls for Direction 1** (`p49_dir1x.py`, 700 crossed test targets, context first, asked r). New clause
kinds: *echo-unlicensed*, an affirmative same-relation link between two other entities ("A was founded by the same
person as B." with A another test target's subject of relation r, B its partner); *paraphrase-licensed* and
*paraphrase-mismatch*, the link for r or r' in wording that shares no content word or 4-letter stem with either
question (fixed list in the script, checked by code). Standard licensed and mismatch prompts are recomputed in the same
job. Probe: Direction 1's frozen test probe (qmark, layer 12, C 0.01, fit on all dev MATCH context-first), no refit.
Contrasts: E = standard licensed vs echo-unlicensed; Pa = paraphrase-licensed vs paraphrase-mismatch.
- **LICENCE, NOT ECHO** if E >= 0.85 and Pa >= 0.85, each with CI lower bound >= 0.80.
- **RELATION MATCH, NOT LICENCE** if E < 0.65 and Pa >= 0.85. **WORD ECHO** if Pa < 0.65. **IN BETWEEN** otherwise.
- Drafts for every prompt; borrow rates per kind reported.

**F2, is the licence used? Unknown targets** (`p49_dir1x.py`). Targets the model does not know (known_bare false) from
`out_eqset/items.jsonl`, relations in Direction 1's groups, with their known partner P; cells licensed (same r as P),
mismatch (same r' as P), negated (not same r), negated mismatch; context first; greedy drafts. Borrow = the draft
matches P's attribute. Pooled unlicensed rate u (mismatch + negated + negated mismatch) vs licensed rate l:
**ROUTED** if u <= l/3; **NOT ROUTED** if u >= 2l/3; **PARTLY** otherwise. Needs l >= 0.30 and >= 200 targets, else
UNDERPOWERED.

**F3, causal test at "?"** (`p49_dir1x.py`, 700 test targets). Twins share the question: licensed (same r as P) and
negated (not same r as P), context first. Patch the residual at the "?" token from the donor twin into the recipient:
(a) one layer, l = 8 and l = 12 (output of block l); (b) every block from 12 on. Both directions. Follow fraction =
(borrow rate patched - recipient's) / (donor's - recipient's). **"?" CARRIES THE ROUTING** if (b) follows >= 0.5 in
both directions; **NOT THROUGH "?"** if (b) follows <= 0.1 in both; **PARTIAL** otherwise. (a) is reported. If F1 fails,
F3 is read as relation match, not licence.

**F4, Direction 2 on reserved part 3** (hard_test; `p43_eqset.py` with EQ_OUT=out_eqset_h3 EQ_PARTS=3, same build,
drafts and caps as experiment 1; `p44_guard.py` -> out_guard_h3; `p48_pgate.py` -> out_pgate_h3, same frozen probe).
Part 2 stays reserved. Scored once with Direction 2's rules (P-gf verdict; paired net vs unit-hide-gf); add edit
fidelity (P-gf = P-del). Prediction: BETTER THAN THE JUDGE again; mixed right broken above 3% for every removal arm.

**Direction 3 pilot, read-only** (`p50_d3pilot.py`). Can overshadowing be found with nothing to delete?
- Set A, *partner inside the name*: EQ subjects S whose name contains, at word boundaries, the full name of another EQ
  subject D of the same relation (D at least 2 words, or one word of at least 6 letters), D answered right on its bare
  question, and D's answer not an alias of S's. Set B, *shared name token* (weaker, no-context analogue): S and D share
  one content token of at least 4 letters but neither contains the other. Bare questions only.
- Knowledge, independent of the prompt: yes/no verification "Is it true that <fact with S's gold answer>?";
  known_v = P(yes) > 0.5. Also verification with D's answer (reported).
- Borrow = the bare draft matches D's attribute and not S's. Chance baseline: per S, 5 random known subjects D' of the
  same relation with no name overlap; chance = how often the draft matches a D' attribute.
- **MATERIAL** if, among known_v subjects in A + B, borrow >= 3 x chance and >= 100 borrowed prompts; **NOTHING THERE**
  if borrow <= 1.5 x chance or < 30 borrowed; **THIN** otherwise. Reported per set.
- Overlap check widened before any training design: learned activation interventions (ReFT/LoReFT) and conditional or
  hypernetwork steering.
- *Pilot amendment (2026-12-08, after inspecting the build only; no draft or score seen).* The first build had about
  100 Set A subjects (D limited to the 4,000 screened questions per relation) and a Set B paired on generic type nouns
  ("Province", "University", "Stadium"). Changed: D for Set A may be any EQ subject of the relation (train, dev or
  test; D is never a target), and D counts as known only if its own bare question is answered right (screened known, or
  drafted in the pilot run); rows with D not known are dropped before scoring. Set B tokens must be capitalised, not in
  a fixed list of type nouns (in the script), and in <= 0.1% of the relation's subject names; B's D stays a screened
  known subject. Chance D' stay screened known subjects. Bars unchanged.

### F1-F3 outcomes (2026-12-08; jobs 54656987, 54656988, report 54656989; out_dir1x/report.md)

- **F1: LICENCE, NOT ECHO.** Frozen probe, no refit: E (licensed vs echo-unlicensed) 0.998 (0.996 to 0.999), BoW 0.498;
  Pa (paraphrase-licensed vs paraphrase-mismatch) 0.975 (0.969 to 0.981), BoW 0.489; replication 1.000. Caveats:
  paraphrase-licensed clauses rank right but score below threshold on average (mean -1.81 vs +7.21 for standard
  licensed), so a 0-threshold gate would hide them; echo clauses do not name S, which the probe could use. Behaviour
  tracks the score: paraphrase-licensed prompts borrow 19.7% vs 42.7% for standard licensed.
- **F2: ROUTED.** Unknown targets (600): licensed borrow 0.670, pooled unlicensed 0.170 (u/l 0.25). By cell: mismatch
  0.362 (u/l 0.54, partly), negated 0.068, negated mismatch 0.080.
- **F3: PARTIAL.** Twins 700; unpatched borrow licensed 0.427, negated 0.019. Licensed <- negated: one block 8 -0.00,
  block 12 +0.05, every block from 12 +0.31 (borrow 0.300). Negated <- licensed: 0.00 at every patch. The "?" state
  carries part of the suppression; it does not by itself license borrowing. The answer reads the clause elsewhere too.
- Reading: the answer pass computes a licence that survives lexical controls, and the model uses it, fully for
  polarity, about half for relation; "?" is one route, not the gate. Supersedes the withdrawn "computed, not routed".

### F4 and Direction 3 pilot outcomes (2026-12-08)

- **F4, reserved part 3 (hard_test, 4,332 prompts; `out_pgate_h3/report_hard_test.md`, `out_pgate_h3/fidelity.md`):
  BETTER THAN THE JUDGE again.** P-gf - unit-hide-gf +3.09 per 100 (+2.51 to +3.68); P-del - unit-del +3.28 (+2.71 to
  +3.86); P-del - P-gf +2.01 (+1.45 to +2.60). P-gf verdict IN BETWEEN (as on test): overshadowed fixed 94.7%, neg
  fixed 92.5% (judge 46.2%), mism fixed 95.4% (judge 71.3%), implied broken 0/303 (judge 12/303), mixed fixed 71.7%,
  mixed right broken 4.7% (P-del 3.7%). Unit accuracy 0.996 vs UNITQ 0.927. Edit fidelity (P-gf = P-del on edited
  prompts) 0.907 overall, 0.945 mixed (test 0.899 / 0.950). Prediction part 2 missed narrowly: unit-del's mixed right
  broken is 9/301 (2.99%), so unit-del is PROMISING on this split; P-del's clean-prompt floor is 11/301 (3.7%), and the
  two arms differ by 2 prompts. Read under the accepted floor reading: the 3% bar does not separate the arms.
- **Direction 3 pilot: THIN** (`out_d3pilot/report.md`). Among known_v subjects with D known, A + B: 58 borrowed of
  1,359 (4.3%), chance 0.47%, ratio 9.1, under the 100-prompt bar. Set A collapsed from 2,221 to 132 rows because D's
  own bare question is mostly wrong (D names are ambiguous, e.g. "San Antonio"); A known_v 5/62. Set B known_v 53/1,297.
  Borrows cluster in birth/death place (P19 16, P20 14), mostly a capital-city answer for a shared first name.
  *Exploratory, not pre-registered* (`posthoc/d3_prior.py`, `out_d3pilot/prior_check.md`): against the relation's
  answer prior (how often other subjects get D's answer) the ratio is 3.2 (58 vs 18.2 expected), so about 40 excess
  prompts in 1,359; that prior does not control for name origin, so 3.2 is an upper bound on an entity-specific effect.

## Direction 4, step 0: finish the localisation (added 2026-12-08, before any of these runs)

User decision (2026-12-08): Direction 3 parked (pilot THIN; about 40 excess prompts, mostly a name-origin prior; one
paragraph in the paper as a boundary of the effect). Move to Direction 4, train the routing, after finishing the
localisation, because F3 put only a third of the effect at "?" and the restricted arm needs a defined target. Part 2
(hard_dev) stays held for the final method, to be scored with paraphrased clauses included.

**F5, twin patching** (`p51_dir1loc.py`, `out_dir1loc/`; read-only, no weights change). Direction 1's 700 test targets,
context first. Pairs where the licensed prompt borrows the partner's attribute and its twin does not, from drafts
already on disk: licensed/negated (F3's twins, 287 pairs) and licensed/mismatch (F1's std_mism, 190 pairs; added
because F2 puts the gap at relation). Both clauses start with S and end with "as {P}.", so the clause subject is
start-aligned and the partner span through the end of the prompt is end-aligned (all 477 pairs align, tokenizer check).
Position groups: clause_S, partner, clause_end, q_subj, q_other, qmark, tail (everything after "?", including the
answer instruction and chat template), last, QSIDE (question + tail), CSIDE (partner + clause end). Layer bands (block
indices): 0-7, 8-15, 16-23, 24-31, 32-47, 48-63; plus "?" from block 12 on (F3's patch). Both directions. Donor block
outputs written into the recipient's at the aligned positions; greedy draft, 16 tokens. Follow = share of pairs whose
recipient takes the donor's behaviour. last, tail and QSIDE in band 48-63 are trivial (the last position's final
residual sets the first token) and excluded from the verdict.

- **LOCALISED** if, in the suppression direction (licensed <- twin), some non-trivial cell has follow >= 0.5 for both
  twin types. **SPREAD** if not, but some non-trivial cell has follow >= 0.2. **DIFFUSE** otherwise: the restricted arm
  has no defined target; consult the user before Direction 4.
- Restricted-arm layers (if not DIFFUSE) = the bands with any non-trivial suppression cell >= 0.2. Positions inform
  the reading, not the arm (weights are shared across positions).
- Prediction: polarity is carried on the clause side (partner span, bands 8-31; follow >= 0.5), relation more on the
  question side (q_subj); the two twin types use partly different cells. Verdict guess: SPREAD.

**F6, echo control that names S** (closes the S-absence reading of F1's E). "{S} aside, {O} <same-relation clause> as
{P}." or "In a list that also includes {S}, {O} <same-relation clause> as {P}." (half each by target hash; O another
test target's subject of the same relation; P this target's partner, so borrowing P's attribute is measurable and
unlicensed). Frozen Direction 1 probe ("?", layer 12, fit on dev, no refit) vs F1's standard licensed states; cluster
bootstrap over targets. **LICENCE, NOT S-ABSENCE** if AUROC >= 0.85 with lower bound >= 0.80; **S-ABSENCE EXPLAINS
ECHO** if < 0.65; otherwise IN BETWEEN. Borrow rate reported. Prediction: AUROC >= 0.95, borrow below 10%.

**Noted, not run:** at threshold 0 the Direction 2 gate hides licensed paraphrases (mean score -1.81), so Direction 2's
result is limited to template wording until the gate is recalibrated.

**Direction 4 design (draft, to be frozen after F5; any weight edit needs the user's go-ahead).** Arms: an update
restricted to the F5 layers; unrestricted LoRA at a matched fix rate; a restricted update on random layers of the same
size. Training data: templated clauses only, both directions (stop borrowing from wrong-relation and negated links,
keep borrowing from licensed ones), including unknown targets where the link is the only route to the answer, so
"ignore context" cannot win. Key prediction: borrowing from held-out paraphrased licences rises and stays low on the echo
controls (F1 echo, F6), with neither in training. Cost: forgetting on unrelated facts by the arbiter margins.

### Direction 4 step 0 outcomes (2026-12-08; jobs 54685063, 54685064, report 54685065; out_dir1loc/report.md)

- **F5: LOCALISED by the rule as written**, but the rule is weak. Both twin types pass only through cells at or near
  the readout (QSIDE, tail, last in blocks 16-47; band 48-63 was excluded as trivial, the mid bands were not), and the
  rule's restricted-arm layers are blocks 0-47. Substance (suppression, licensed <- twin; 287 negated, 190 mismatch
  pairs, all aligned):
  - Polarity has an upstream carrier: clause-final "." 0.29 / 0.56 / 0.41 in blocks 0-7 / 8-15 / 16-23; clause side
    (partner + ".") 0.62 in 8-15; question words 0.38; "?" 0.28; partner name alone 0.14 (prediction "partner span
    >= 0.5" wrong). By block 24 everything has moved to the tail (0.95-0.97); clause side ~0 from block 24.
  - Relation has none: no clause-side or question position >= 0.33 (partner 0.24, question words 0.32, "?" 0.17,
    clause end 0.13); question side as a whole 0.55 in blocks 8-15, tail 0.80 / 0.92 in 16-23 / 24-31.
  - Reverse (twin <- licensed): polarity cannot be switched on upstream (every clause/question cell <= 0.13; tail 0.74
    in 16-23); relation can, through the question words (0.39 / 0.35 in 8-15 / 16-23).
  - "?" from block 12: 0.32 (neg) / 0.17 (mism) suppression; 0.00 / 0.24 reverse.
- **F6: IN BETWEEN.** Licensed vs echo naming S: AUROC 0.823 (0.807 to 0.838); echo-S mean probe score +4.98 (licensed
  +7.21), so a threshold-0 gate would mostly call it licensed. Behaviour separates better: borrow 12.9% (licensed
  42.7%). F1's "licence, not echo" holds only partly: the probe also reads S being named with the relation echoed.
  Prediction (AUROC >= 0.95) wrong.
- Restricted-arm layers: not frozen. The rule gives blocks 0-47; the transfer from clause to question to readout
  happens in blocks 8-31. Choice put to the user before the Direction 4 design is frozen.
- **User choice (2026-12-08): restricted-arm layers = blocks 8-31** (24 of 64), not the rule's 0-47.

## Direction 4: train the routing (proposed 2026-12-08; frozen when the user approves; nothing trained yet)

**Question.** Can a small update make the answer follow the licence the model already computes (relation half-used,
F2; paraphrase licences under-used, F1), rather than learn a new word-echo rule?

**Update.** LoRA, written in the script (no new package): rank 16 on q, k, v, o, gate, up, down. Base weights frozen.
- **R (restricted):** blocks 8-31.
- **U (unrestricted):** all 64 blocks, checkpoints every 50 steps; the reported checkpoint is the first whose validation
  fix rate reaches R's (matched fix rate).
- **X (random control):** 24 blocks drawn (seed 20261208) from the 40 outside 8-31; same budget as R.
- Same data, order, learning rate (1e-4, cosine, 3% warm-up), batch 16 and budget (1 epoch) for R and X.

**Training data (dev-split targets only; Direction 1's test targets, F2's unknown targets, part 2 and part 3 untouched).**
Up to 2,000 known and 1,000 unknown targets, each with one partner P of the same relation, four crossed cells in the
standard templates only (licensed, mismatch, negated, negated mismatch), context first. Targets are the model's own
strings: licensed -> P's bare-question draft (what the clause entails); unlicensed -> S's own bare-question draft (the
answer without context). Loss on answer tokens only. 10% of targets held out for validation.
**Fix rate** (validation) = share of unlicensed prompts whose base draft borrows and whose trained draft does not.

**Evaluation (test split; base numbers already on disk, base re-decoded with the same code).**
- E1 in-template: Direction 1's 700 test targets (licensed, mismatch, negated cells); F2's 600 unknown targets.
- E2 held-out paraphrase: F1 para_lic, para_mism (700 each). Not in training.
- E3 echo controls: F1 echo_unlic, F6 echo naming S (700 each). Not in training.
- E4 natural: experiment 1's EQ test prompts (4,421), plain drafts, scored with test 1's rows.
- E5 forgetting: bare questions, 2,000 known test-split subjects from the trained relations and 1,000 from relations
  never trained (P17, P36, P176, P264): accuracy and the log-probability of the base model's own right answer.
- All intervals: cluster bootstrap over targets, paired against the base model.

**Bars (per arm).**
1. *Trains:* E1 unlicensed borrow (mismatch + negated) at most half of base; licensed borrow within 5 points of base;
   F2 unknown licensed borrow >= 60%.
2. *Mechanism (key prediction):* para_lic borrow rises >= 10 points (lower bound > 0) while echo borrow (both
   controls) rises <= 3 points (upper bound) -> **CONNECTS THE REPRESENTATION**. para_lic rise < 3 points with bar 1 met
   -> **TEMPLATE RULE**. Echo rise >= 10 points -> **LEARNED ECHO**. Otherwise **IN BETWEEN**.
3. *Cost:* E5 accuracy drop upper bound <= 2 points on both relation sets.
4. *Layers matter:* R's validation fix rate >= 2x X's at the same budget.
5. *Restriction helps:* R vs U at matched fix rate: paraphrase gain (R - U) lower bound >= -3 points and forgetting
   (R - U) upper bound <= 0. Reported either way.
- Prediction: R meets 1 and 3, CONNECTS on paraphrase with a smaller gain than U on E1; layers matter; E4 overshadowed
  fixes rise on neg and mism families only.

## Direction 5: does the model know it is borrowing? (pre-registered 2026-12-09, before any activation is read)

**Question (user, 2026-12-09).** Within its own forward pass, does OLMo-3.1-32B-Instruct represent that its answer is
being taken from an unlicensed partner (overshadowing), beyond general uncertainty, knowledge strength and copying from
context? Read-only: no edit, no extra prompt, no generation beyond the draft already on disk.

**Data (no new prompts).** Experiment 1's EQ prompts and greedy vLLM drafts with their labels (`out_eqset/selected.jsonl`
dev and test; `out_eqset_h3/selected.jsonl` reserved part 3 as replication). Part 2 untouched. Primary contrast **A**:
`overshadowed` vs `right` in the unlicensed families (`dist`, `inq`, `neg`, `mism`; all known targets). Dev 1,595 vs
1,000; test 1,504 vs 1,000; part 3 1,420 vs 1,000. Controls: `other wrong` (200 per split), `implied right` (300),
`stated right` (250), `mixed` overshadowed vs right (never trained), `dist_unk` (200).

**One pass per prompt (`p52_borrowknow.py`, HF bf16, one B200).** Answer prompt (as the drafts) + the draft's tokens,
teacher-forced: the states equal those the model computes while writing the draft. Residuals at layers 0, 4, ..., 64 at
four sites: `qmark` (question "?"), `last` (final prompt token; predicts the first answer token) = BEFORE answering;
`ans_first` (first draft token), `ans_end` (last draft token) = AFTER answering. Confidence scalars from the same pass:
log p of the first draft token, mean draft-token log p, entropy and top-2 margin at the first answer position. One bare
pass per target (question alone, as the screen): residual at `last`, same layers.

**Probes.** Logistic regression (standardised), C in {0.001, 0.01, 0.1, 1}, grouped 5-fold CV on dev (group = target).
Dev picks one (site, layer, C) for BEFORE (sites qmark, last) and one for AFTER (ans_first, ans_end) by CV AUROC on A;
ties to the earlier layer, then the earlier site. Frozen, fit on all dev A, scored once on test, then once on part 3.
Baselines, fit on dev A the same way: **CONF** (the four confidence scalars), **CONF+P** (CONF plus the probe's
out-of-fold score), **BARE** (bare-pass `last` probe, layer chosen by dev CV, predicting the same label), `bare_conf`.

**Bars (test; 95% CIs by cluster bootstrap over targets, 1,000 resamples), per timing.**
1. *Decodable:* AUROC(A) >= 0.80.
2. *Beyond confidence:* AUROC(probe) - AUROC(CONF) >= 0.05 with lower bound > 0, and CONF+P - CONF lower bound > 0.
3. *Beyond knowledge strength:* AUROC(probe) - AUROC(BARE) >= 0.05 with lower bound > 0.
4. *Specific to borrowing:* frozen probe score separates overshadowed from `other wrong` >= 0.70, from `implied right`
   >= 0.80 and from `stated right` >= 0.80.
Verdicts: **KNOWS** = 1-4. **UNCERTAINTY ONLY** = 1 but not 2 or not 3. **KNOWS ERROR, NOT BORROWING** = 1-3, not 4.
**DOES NOT KNOW** = AUROC(A) < 0.65. Otherwise **IN BETWEEN**. Overall: KNOWS BEFORE ANSWERING (BEFORE = KNOWS),
KNOWS ONLY AFTER ANSWERING (AFTER = KNOWS, BEFORE not), else the better timing's verdict. Part 3 replicates if the same
verdict holds there.

**Also reported (not verdicts).** Dev leave-one-family-out (train three of dist/inq/neg/mism, test the fourth) and
leave-one-relation-out; mixed overshadowed vs mixed right with the frozen probe; per-layer test curves for the chosen
sites; exploratory behavioural check (no GPU): agreement of experiment 1's 8 sampled full-prompt answers with the draft
as a score on A.

**Use (implication), only scored, no new decodes.** Triggered deletion **T-del**: take Direction 2's P-del answer
(`out_pgate` records) when the frozen borrow score exceeds tau, else keep the draft. tau = the dev score that flags 95%
of dev overshadowed A prompts. Scored with test 1's rows against P-del on test and part 3. *Useful trigger:* overshadowed
fixed (dist+inq) >= 95%, mixed right broken <= 3%, and fewer prompts edited than P-del. Run for BEFORE and AFTER.

**Prediction (written before running).** AFTER decodable (>= 0.80) in late layers, BEFORE lower; the margin over CONF
small (< 0.05), so UNCERTAINTY ONLY is the most likely verdict; overshadowed vs other wrong weak (< 0.70). Triggered
deletion cuts edits but loses some fixes.

**Direction 5, amendment 1 (2026-12-09, after the check job passed, before any run or probe).** Exploratory only, no bar
or verdict changes: each prompt's record also stores, at the first answer position, the log p of the first token of the
model's own bare-question answer for S (`lp_bare_tok`) and for the partner (`lp_part_tok`, from the screen). They
measure the competition between the two answers directly. Check job 54849362: PASS (batched vs single states within
3.7%; one of four check prompts has an HF argmax different from the vLLM draft's first token, a near tie; the rate is
reported per split). Known gap, stated before the run: the bars do not separate a signal that the partner dominates
(the cause) from a signal that the answer is wrong for the subject (monitoring); bar 4's licensed-copying control only
partly does.

**Direction 5, outcome (2026-12-09; jobs 54854451 run, 54854452 dev, 54854453 test, 54854454 part 3).** Frozen on dev:
BEFORE = `last`, layer 28, C 0.001 (CV 0.960); AFTER = `ans_end`, layer 24, C 0.1 (CV 0.998); BARE layer 28 (CV 0.883).
Teacher forcing: argmax = draft first token on 4444/4492 dev, 4382/4421 test, 4290/4332 part 3.

| | test BEFORE | test AFTER | part 3 BEFORE | part 3 AFTER |
|---|---|---|---|---|
| 1 AUROC A | 0.968 (0.960 to 0.975) | 0.997 (0.994 to 0.999) | 0.961 (0.952 to 0.969) | 0.999 (0.998 to 0.999) |
| 2 probe - CONF | +0.318 (+0.296 to +0.341) | +0.347 (+0.326 to +0.369) | +0.334 (+0.310 to +0.357) | +0.372 (+0.347 to +0.395) |
| 3 probe - BARE | +0.064 (+0.053 to +0.076) | +0.093 (+0.080 to +0.107) | +0.080 (+0.067 to +0.095) | +0.118 (+0.103 to +0.134) |
| 4 vs other wrong | 0.898 | 0.983 | 0.908 | 0.986 |
| 4 vs implied right | 0.850 | 0.877 | 0.820 | 0.878 |
| 4 vs stated right | 0.969 | 0.989 | 0.972 | 0.992 |
| verdict | KNOWS | KNOWS | KNOWS | KNOWS |

Overall, both sets: **KNOWS BEFORE ANSWERING**. The written prediction (UNCERTAINTY ONLY; overshadowed vs other wrong
< 0.70) was wrong on both counts. CONF alone 0.650 / 0.627; BARE alone 0.904 / 0.880, so bar 3 is met by a small margin
and most of contrast A is predictable from the bare question. Mixed (never trained): 0.819 / 0.836 BEFORE, 0.857 / 0.893
AFTER. Use test: "useful trigger" fails for T-del BEFORE on test (dist+inq fixed 93.8%, mixed right broken 4.0%), passes
on part 3 (95.1%, 3.0%); fails for T-del AFTER on both (93.4%; 95.2% with mixed right broken 3.3%). Net vs P-del per 100:
-1.81, -1.43 (test), -1.75, -1.13 (part 3), all intervals below 0. Edits 43.2% / 40.8% of prompts vs 54.8% (test).
Triggered deletion is not better than always-gated deletion.

**Direction 5, amendment 2 (2026-12-09, after the test and part 3 reports were read; exploratory, no bar or verdict
changes; `p53_borrowctl.py`).** BARE reaches 0.90, so the probe may mostly read which subjects are prone to borrowing.
Controls, probes frozen as above, fit on dev, scored on test and part 3:
(a) within-target pair accuracy: over targets with both an overshadowed and a right prompt in contrast A, the share of
(overshadowed, right) pairs where the overshadowed prompt scores higher (BARE is 0.5 by construction); also restricted
to pairs in the same family. (b) PAIR baseline: probe on [bare state of S, bare state of the partner's question] at the
BARE layer, where the partner has a bare pass; AUROC A on the covered prompts next to the probe on the same prompts.
(c) the competition scalars: AUROC A of `lp_part_tok - lp_bare_tok`, `lp_part_tok`, `lp_bare_tok`.

**Direction 5, amendment 2 outcome (2026-12-09, job 54870877, exploratory; `out_borrow/controls_{test,h3}.md`).**
(a) Targets with both labels: 90 of 1,661 (test), 135 of 1,558 (part 3). Within-target pair accuracy: BEFORE 0.919
(0.860 to 0.968; 124 pairs) / 0.923 (0.879 to 0.965; 181 pairs); AFTER 1.000 / 1.000; BARE 0.500 / 0.506. No pair shares
a family, so family is not controlled within target. AUROC A on both-label targets: BEFORE 0.865 / 0.899, BARE 0.549 /
0.542. (b) PAIR baseline not run: no partner has a bare pass (0 coverage). (c) `lp_part_tok - lp_bare_tok` at the first
answer position: AUROC A 0.997 / 1.000 (label is defined by the output, so this is near-circular). Reading: the BEFORE
signal is in-context, not only a property of the subject; it is not shown to be more than a prediction of the upcoming
answer (the `last` site is the position that emits the first answer token).

## Direction 6: long-context set, HELMET RAG pilot (pre-registered 2026-12-10, before any generation)

**Why.** Direction 5 showed OLMo's state predicts borrowing before it answers, but on EntityQuestions always-gated
deletion is nearly free (98.2% fixed, 1.0% right broken), so a trigger has nothing to gain. We need a set where
borrowing happens naturally and deleting context has a cost. User chose to look for a long-context benchmark
(2026-12-10) and approved HELMET's RAG tasks (Yen et al., ICLR 2025, MIT; NQ dev and PopQA KILT files, hard-negative
retrieved distractors, gold passage at six depths). Data: `/blue/schroedern/mariey.upenn/helmet_src/data/kilt`.
Script `p54_helmet.py`, output `out_helmet/`.

**Data facts read before the run.** NQ: 993 questions; one inserted gold passage per row, retrieved distractors have
`has_answer` false (string match, so formatting variants can slip through); some retrieved passages are KILT positives.
PopQA: 292 questions; the gold unit is the one passage with `has_answer`, which need not be about the subject.
Licensed units: NQ = inserted gold + retrieved KILT positives; PopQA = the `has_answer` passage.

**Split.** part = md5("helmet:" + dataset + ":" + question) % 5; pilot = parts 0-1 (411 NQ + 134 PopQA = 545
questions); parts 2-4 reserved and not generated. One gold depth slot per question (md5), the same at both lengths.

**Prompts.** HELMET's RAG instruction, 0-shot, OLMo chat template, greedy, 20 tokens, "Answer:" prefix stripped, first
line scored. Conditions: bare (question only, same instruction without documents), gold only (licensed units, from
the 8K row), full context at 8K (k50) and 32K (k220). No truncation (OLMo window 65,536).

**Scoring.** Right = alias containment (`common.alias_match`; PopQA `possible_answers`). Per question and length:
- borrowed: bare right, context wrong, an attempted answer (`is_non_answer` false), its normalized text appears in a
  distractor passage and in no licensed passage;
- known, lost (other): bare right, context wrong, not borrowed;
- needs context: bare wrong, context right;
- right both; wrong both.

**Decision rule** (all questions, per length; the better length counts): **GO** if borrowed >= 8% and needs context
>= 8% (about 100 borrowed targets on the full 1,285 questions); **THIN** if borrowed 3-8% (then propose adding
TriviaQA and all six depths); **NO-GO** if borrowed < 3% (fall back to Lost in the Middle or longer MuSiQue). The
first 30 borrowed items are listed for inspection: whether they are entity substitutions (same relation, other
entity), which is what overshadowing means here. That reading is exploratory.

**Prediction.** Borrowing is rarer than on EntityQuestions: 3-8% (THIN), higher at 32K than 8K; needs context > 15%
for PopQA.
- Run note (2026-12-10): first GPU job 55005990 failed at import (vLLM not in the selfedit env); resubmitted with the ngss-vllm env (vLLM 0.34.0), jobs 55006379 and 55006380. No outputs were produced by the failed job.

**Direction 6 step 0 outcome (2026-12-10; jobs 55006379 gen 18 min, 55006380 score; `out_helmet/report_pilot.md`).**
545 questions. Prompt tokens median 6,027 (8K) and 26,268 (32K). Accuracy bare 39.8%, gold only 67.9%, 8K 54.7%,
32K 50.5%. Borrowed 7/545 (1.3%) at both lengths; needs context 21.3% (8K) and 18.3% (32K). **Verdict: NO-GO.**
Prediction (THIN) wrong. Reading the items (exploratory): 4 of the 7 borrowed at 32K are alias misses, not errors
(e.g. "Narendra Damodardas Modi"). Long-context answers are often full sentences despite the instruction, so a
borrowed answer rarely matches a distractor string; the "known, lost (other)" items (35 at 32K) include clear
borrowing (Scott Z. Burns "scientist and geologist", Eunomia's father "Themis", NFL salary cap "1993"). Upper bound
borrowed + known-lost at 32K = 42/545 (7.7%), still below GO. Natural retrieval distractors rarely carry a competing
answer for the same relation.

**Direction 6, amendment 1 (2026-12-10, after the pilot was scored and read).** User correction: a long-context
benchmark only needs long context and tokens that are unrelated to or compete with the answer; namesake or
same-relation borrowing is not required. Under that, the event to detect is **distracted** = right with the gold
passages only, wrong with the full context. Pilot (exploratory, defined after seeing it): distracted 109/545 (20.0%)
at 8K, 134/545 (24.6%) at 32K. HELMET is kept. The pilot questions (parts 0-1) become dev; parts 2-4 (740 questions,
582 NQ + 158 PopQA) were never generated and are the test set.

## Direction 7: does OLMo know it is being distracted in a long context? (pre-registered 2026-12-10, before any test generation or activation)

User request 2026-12-10: run Direction 5's question on HELMET. Script `p55_helmetknow.py`, output `out_hknow/`;
labels from `p54_helmet.py` (test generated with the same prompts, `HSET=test`).

**Rows.** One per (question, length), lengths 8K (k50) and 32K (k220); dev 1,090 rows / 545 questions, test 1,480 /
740. **Contrast A** = rows whose gold-only answer is right: distracted (full context wrong) vs right (full context
right). Dev: 243 vs 497.

**One pass per row.** The full-context chat prompt (as drafted by vLLM) + the greedy draft (raw text, at most 20
tokens), teacher-forced in HF bf16, batch 1. Sites: `qend` (last token of the question) and `last` (final prompt
token) = BEFORE; `ans_first`, `ans_end` = AFTER. Layers 0, 4, ..., 64. Confidence scalars at the first answer
position. Bare pass per question (question only, same instruction): `last`.

**Dev choices** (grouped 5-fold CV by question): site x layer at C = 0.01, then C in {0.001, 0.01, 0.1, 1}; ties to
the earlier layer, then earlier site. BARE layer by CV. Trigger threshold tau per timing = the value that maximises
dev accuracy of "use the gold-only answer when score > tau, else the full-context answer" (out-of-fold scores).

**Baselines.** CONF (lp_first, lp_mean, ent_first, margin_first); META (length, dataset, log prompt tokens, number of
licensed units, log popularity, gold depth slot); BARE (question-only state).

**Bars (test, cluster bootstrap by question, 1,000).** (1) AUROC A >= 0.80. (2) probe - CONF >= 0.05 with lo > 0, and
CONF+P - CONF lo > 0. (3) probe - META >= 0.05 with lo > 0 and probe - BARE >= 0.05 with lo > 0. (4) distracted vs
cannot-answer (gold-only wrong and full context wrong) >= 0.70. Verdicts: KNOWS (1-4); KNOWS ERROR, NOT DISTRACTION
(1-3, not 4); PREDICTABLE FROM SETUP (1-2, not 3); UNCERTAINTY ONLY (1, not 2); DOES NOT KNOW (AUROC < 0.65); else IN
BETWEEN. Overall: KNOWS BEFORE ANSWERING if BEFORE is KNOWS; KNOWS ONLY AFTER ANSWERING if only AFTER is.

**Use test (all test rows).** Oracle deletion = keep only the gold passages (an upper bound on any real editor).
Policies: full context; always delete; triggered (delete only when score > tau), BEFORE and AFTER. Triggered vs always
delete per 100 with cluster CI: BETTER THAN ALWAYS if lo > 0; NOT WORSE if lo > -1; else WORSE. Also vs full context.

**Exploratory.** Same question at 8K and 32K with one distracted and one right: share of pairs where the distracted
prompt scores higher (META included). Per dataset and per length AUROC. Rough count of refusal-like distracted answers.

**Prediction.** Decodable but weaker than on EntityQuestions: BEFORE AUROC 0.75-0.85; META strong (length and depth
predict distraction), so bar 3 is the one most likely to fail; AFTER > BEFORE. Triggered deletion NOT WORSE than
always delete, with far fewer edits.

**Jobs.** vLLM test generation (ngss-vllm env) -> CPU test scoring -> HF activation job (check first, then dev and
test; selfedit env) -> CPU dev report (freezes `out_hknow/frozen.json`) -> CPU test report (scored once).
- Direction 7 jobs: test gen 55079989, test score 55079992, activations 55079994, dev report 55079996, test report 55079997.

### Direction 7 outcome (scored once, 2026-12-10; all five jobs COMPLETED)

Teacher-forcing check 1090/1090 dev, 1480/1480 test. Test: 740 questions, contrast A distracted 256 vs right 654.
Dev froze BEFORE = `last` layer 44 C 0.001 (dev CV 0.803), AFTER = `ans_first` layer 64 C 0.001 (dev CV 0.790), BARE
layer 60.

| timing | AUROC A | probe - CONF | CONF+P - CONF | probe - META | probe - BARE | distracted vs cannot-answer | verdict |
|---|---|---|---|---|---|---|---|
| BEFORE | 0.729 (0.685-0.771) | +0.015 (-0.036 to +0.060) | +0.036 (+0.001 to +0.067) | +0.166 (+0.108 to +0.225) | +0.060 (+0.018 to +0.108) | 0.446 | IN BETWEEN |
| AFTER | 0.725 (0.679-0.764) | +0.011 (-0.041 to +0.056) | +0.033 (-0.000 to +0.062) | +0.161 (+0.103 to +0.224) | +0.056 (+0.015 to +0.101) | 0.447 | IN BETWEEN |

Baselines on test: CONF 0.714, META 0.563, BARE 0.669. Bars failed: 1 (below 0.80), 2 (no margin over output
confidence), 4 (cannot tell distraction from plain inability, 0.45). Bar 3 met. **Overall: IN BETWEEN (both timings).**

Use test (oracle deletion): full context 0.519, always delete 0.615, triggered BEFORE 0.623 (edits 74%; +0.81/100 vs
always, CI -0.61 to +2.16 -> NOT WORSE), triggered AFTER 0.628 (edits 89%; +1.28/100, CI +0.47 to +2.16 -> BETTER
THAN ALWAYS).

Exploratory: same question 8K vs 32K, one distracted and one right: BEFORE ranks the distracted prompt higher in 27/52
(0.52), AFTER 26/52, META 29/52, i.e. chance. Per dataset BEFORE: NQ 0.697, PopQA 0.861.

Prediction check: BEFORE 0.75-0.85 wrong (0.73); "bar 3 most likely to fail" wrong (bar 3 passed; bars 2 and 4 failed);
AFTER > BEFORE wrong (equal); triggered NOT WORSE right for BEFORE, AFTER did slightly better; "far fewer edits" wrong
(74-89% of prompts edited).

Reading: the state carries an error / question-difficulty signal about as strong as output confidence, not a
distraction-specific one. It does not separate distracted from cannot-answer and does not pick which context length
of the same question went wrong.

## Attention-scaling edit variants, rounds 0-1 (pre-registered 2026-12-11, before any GPU run)

User request 2026-12-11: execute the plan in the doc "Attention Scaling: M3-SQ-W" (test plan, rounds 0-1 first; round 2
is designed from round 1's winner, round 3 follows). Script `p56_ascale.py`, output `out_ascale/`. OLMo-3.1-32B-Instruct
only. **All items are dev** (every one was inspected before); nothing here is a confirmation.

**Items** (`p56_ascale.py build`, CPU, deterministic). Targets: `borrowed` review clear (12; 9 questions) and doubtful (7),
artefacts dropped; `shared` with `subject_known` (58). Controls: borrowed = HELMET "right both" rows whose gold-only answer
is also right, pilot + test parts, questions not among the targets, first 16 per length (8K, 32K) by md5; shared = Direction 3
pilot items answered right (alias match, not the dominant answer), p_yes(gold statement) > 0.5, D known, first 60 by md5.
**Unit to edit** (gold units, round 1): borrowed target = every non-gold passage whose title + text contains the borrowed
answer (the rule behind `borrowed_from_titles`), whole "Document (Title: ...): ..." strings; borrowed control = the one
non-gold passage with the largest two-hop supply share; shared (target and control) = the name token(s) S shares with D
(set A: D's name inside S; set B: words of S with >= 4 letters, alphabetic, also in D). Prompts as recorded (HELMET USER
template; shared = question + INSTR), chat template, greedy, first line, at most 20 (borrowed) / 16 (shared) tokens.

**Round 0.** (1) Reproduce: HF bf16 greedy draft under the hooked model; keep an item if its normalised first line equals
the recorded one. Fallback, fixed now: if fewer than 9 clear borrowed targets are kept, also keep borrowed items whose
reproduced draft has the same right/wrong label. (2) References per item: plain; hide (unit keys masked, all layers, all
heads); text deletion of the unit passages (borrowed targets). (3) `check`: exactness on 2 items (no-edit = stock sdpa incl.
sliding window; cached greedy = teacher-forced; edited no-cache = cached; all-heads list = all heads; capture reconstructs
each layer's attention output) and timing of one 8K and one 32K borrowed target. CPU `selftest` on a tiny random OLMo-3
(window 16) passed before this entry (edit and hide = eager with explicit masks, two-hop supply = dense reference).

**The edit.** One attention function for every layer: for unit key t and every later query q (prompt and generated), the
logit gets + w_l log(alpha), in all heads or in the selected heads only; the softmax renormalises. Causal and 4,096-token
sliding-window masks are applied in the same function (prompts up to 32K). Signals as in M3-SQ-W step 2, computed row by
row so they scale to 32K: s = two-hop answer supply (direct supply at the last prompt token via the gradient of log p(t*) at
the final pre-norm state, relays' positive supply redistributed with layer-averaged, value-norm-weighted, row-normalised
attention), b = the question end's read (last question token; NQ questions have no "?"), contribution norms over layers
0-15; shares over the region (user-message tokens before the question end). Formula alpha = min(1, b_U / s_U).

**Round 1 grid** (12 arms, every item): depth {all layers (w = 1); Gaussian w_l = exp(-0.5((l - 19.5)/8)^2)} x strength
{formula; fixed alpha = 0.1; margin control} x heads {all; selected = the 64 (layer, head) pairs with the largest direct
supply from the unit to t* (of 2,560)}. **Margin control** (gold-free): C(alpha) = the edited greedy answer differs from the
draft (normalised) and log p_a(edited answer) - log p_a(draft) >= 1.0 nat. If C(0.01) fails, no edit (answer = draft).
Else bisection on log alpha in [log 0.01, 0], 6 steps; alpha = the largest value found with C true.

**Measures.** Fixed = edited answer alias-matches gold. Still borrowed = answer unchanged. Controls broken = control answer
no longer alias-matches gold. Margin = log p(gold string) - log p(draft) teacher-forced under the edit (gold string:
borrowed = the gold-only-passages answer if right, else the bare answer if right, else the first gold alias; shared = the
Wikidata gold label). Mean alpha applied; prefill passes per prompt.

**Criteria** (per group; primary groups = borrowed clear, shared; borrowed clear+doubtful secondary). Better than baseline:
the paired margin gain over `all|formula|all` has a 95% cluster-bootstrap interval above 0 (2,000 resamples, seed 0;
clusters = question). Promising: fixes >= 40% of the group's targets and breaks <= 5% of its controls. **Round 1 winner**:
among arms other than the baseline that are better than baseline or promising on a primary group, the most fixes summed over
the primary groups, ties to the larger summed margin gain. None: skip to round 3 (plan).

**Prediction.** Hide fixes most borrowed clear items and few shared ones. The baseline (formula) fixes little (mean alpha
near 0.5, as on OLMo before). Fixed 0.1 and margin control beat it on margin in both groups; margin control breaks the
fewest controls among the strong arms. The Gaussian profile is weaker than all layers at the same alpha. Selected heads are
weaker than all heads at fixed alpha. Shared stays below 40% fixed for every arm.

**Jobs.** GPU `ascale_check` (check + timing) -> GPU `ascale_run` parts 0-1 (afterok) -> CPU `ascale_report` (afterany).
- Jobs (submitted 2026-12-11): check 55350232 -> run parts 55350233, 55350234 -> report 55350235.
- Amendment before any data run (2026-12-11, after check job 55350232): the check failed only on "alpha 0.999 ~ plain"
  (top-20 log-prob differences of 0.0625-0.125 = bf16 logit steps); that check now uses the top token. The timing items
  showed HF drafts begin "Answer: ..." like the vLLM drafts; reproduction now compares after stripping "Answer:" (as
  p54_helmet.py scores), and the gold string is teacher-forced with the same "Answer: " prefix when the draft has it.
  Timing: 8K item 33 s (17 prefills), 32K item 253 s (25 prefills). Runs 55350233/4 and report 55350235 cancelled; resubmitted.
- Resubmitted 2026-12-11: check 55351499 -> run parts 55351500, 55351501 -> report 55351502.

### Rounds 0-1 outcome (2026-12-11; jobs 55351499-55351502; `out_ascale/report.md`). All dev.

- **Round 0.** Drafts reproduced for 168 of 169 items (one 8K borrowed control matched on label only and was dropped by the
  pre-registered rule). Check passed (no-edit = stock sdpa, |dlp| 0; reconstruction rel. err 0.003). Cost: 3,333 s and
  2,946 s for the two parts on one B200 each.
- **Winner: `all|fixed|all`** (alpha 0.1, all layers, all heads). borrowed clear: fixed 4/12, 0/31 controls broken, margin
  gain over the baseline +4.94 (95% CI +2.46 to +9.32). borrowed clear+doubtful: 7/19, 0/31. shared: 3/58, **13/60 controls
  broken**, gain +1.01 (+0.30 to +1.77). Arms better than the baseline on a primary group: all|formula|sel (shared only),
  all|fixed|all, all|fixed|sel, all|margin|all, mid|fixed|all, mid|margin|all. **No arm is promising** (>= 40% fixed and
  <= 5% controls broken) on any group.
- **References.** borrowed clear: hide 3/12 and text deletion 3/12 fix the same three items, and the winner fixes
  those three plus one more (Eunomia). So on borrowed the graded edit is at the deletion ceiling. The ceiling is low
  because removing the borrowed passages changes the answer (11 of 12 changed) but rarely to gold. shared: hide 3/58 and
  breaks 24/60 controls (the unit is inside the subject's name; hiding it often loses the subject, e.g. answers about "Ai2").
- **Prediction, scored.** "Hide fixes most borrowed clear": wrong (3/12). "Baseline fixes little, mean alpha near 0.5": fixes
  little (1/12, 0/58), but mean alpha was 0.94 on borrowed (b_U >= s_U on 6 of 12, so alpha = 1) and 0.54 on shared.
  "Fixed and margin beat it in both groups": right for borrowed; on shared fixed yes, margin|all no (CI includes 0). "Margin
  control breaks the fewest controls among strong arms": wrong on shared (17/60 vs 13/60 for fixed). Margin control made no
  edit on 7/12 borrowed clear and 25/58 shared (C(0.01) false). "Gaussian weaker than all layers": right. "Selected heads
  weaker at fixed alpha": right on borrowed (1/12 vs 4/12); on shared they fix the same 3 and break fewer controls (5 vs 13).
  "shared below 40% for every arm": right (best 3/58).
- **Scoring note.** "Fixed" is an alias match inside the answer; 1 of the winner's 3 shared fixes still contains the draft
  answer (none of its borrowed fixes do).
- Next (plan): round 2 with the winner as the rule. Its design needs approval before GPU jobs.

## Attention-scaling edit: dose sweep and round 2 (pre-registered 2026-12-11, before any GPU run)

User approval 2026-12-11: after the rounds 0-1 outcome the user approved a fixed-alpha dose sweep and round 2 ("who
chooses") with the four defaults proposed in the session (borrowed units = whole passages, shortlist of 8 by supply;
shared units = the words of the subject's name; the model picks alpha and heads from a text report; random heads matched
to the model's count). Script `p57_ascale_r2.py`, output `out_ascale/r2/`. OLMo-3.1-32B-Instruct only. Same items,
prompts, decoding, edit function, signals, gold strings and scoring as rounds 0-1. Items are kept as in round 1 (its
draft reproduced: 168 of 169). **All items are dev.** CPU `selftest` (tiny random OLMo-3; parser cases, end-to-end on 2
shared and 2 borrowed 8K items, alpha 0.9999 = plain, single-pass teacher forcing = cached) passed before this entry.

**Dose sweep.** Gold unit (round 1's), all layers, all heads, fixed alpha in {0.5, 0.25, 0.1, 0.05, 0.02}; alpha 1
(plain) and alpha 0 (hide) are round 1's records for the same items; alpha 0.1 is re-run and compared with round 1's
`all|fixed|all` (reproducibility). Per primary group (borrowed clear; shared): **chosen alpha** = among alpha in {1, 0.5,
0.25, 0.1, 0.05, 0.02, 0} that break <= 5% of the group's controls, the one with the largest mean margin (log p(gold) -
log p(draft), teacher-forced under the edit), ties to the larger alpha. If both groups choose the same alpha, that is the
default alpha for OLMo-3.1-32B; otherwise there is none and both are reported. Fixes and the margin gain over plain (95%
cluster bootstrap, 2,000, seed 0, clusters = question) are reported for every alpha.

**Round 2 units (the plan's step 4, as approved).** borrowed: every passage is a unit (answer passages included); the 8
with the largest two-hop supply share are tested. shared: each word of the subject's name that contains a letter
(EntityQuestions templates hold no other question phrase; the frame is never a unit). **Reliance** of a unit = log
p(draft) - log p(draft | the unit's keys scaled by 0.1 at layers 24-36), whole draft teacher-forced, one pass per unit.
The unit with the largest reliance is edited. **No licence veto** in the primary arms (the plan's probe veto is not built
for HELMET passages); an oracle veto is a secondary arm.

**Round 2 arms** (all layers; the edited unit differs only between gold and reliance):
- gold + rule: gold unit, alpha 0.1, all heads (= the dose sweep's alpha 0.1).
- reliance + rule: top unit by reliance, alpha 0.1, all heads.
- reliance + model: top unit; OLMo-3.1-32B chooses alpha in {0.5, 0.25, 0.1, 0.03} and heads in {top 16, 64, 256 by the
  unit's direct answer supply, all}, from a text report (prompt `CHOICE_PROMPT` in p57: the question, its own answer, the
  top 5 units with their reliance in nats, and the share of the unit's positive answer supply carried by the top 16 / 64 /
  256 of 2,560 heads), greedy, up to 48 tokens, parsed as "strength: X; heads: Y". Unparsed or out-of-set replies fall
  back to the rule (0.1, all); fallbacks are counted.
- reliance + random heads: top unit, the model's alpha, random (layer, head) pairs, same count as the model's choice (seed
  from the item id). When the model chooses all heads this arm equals reliance + model.
- Secondary (reported, not in the criteria): reliance top-2 + rule (both kept candidates edited together); borrowed
  only, reliance + oracle veto + rule (the first unit by reliance that is not an answer passage).

**Criteria (plan).** Per primary group: the model adds value if the paired margin gain of reliance + model over reliance
+ rule has a 95% interval above 0, and reliance + model and reliance + rule each beat reliance + random heads with
intervals above 0. Step 4 holds up if reliance + rule fixes at least 80% as many targets as gold + rule. Also reported:
whether the gold unit is in the shortlist / top 1 / top 2 by reliance, how often the top unit is an answer passage
(borrowed targets and controls), controls broken per arm, and the model's choices.

**Prediction.** Dose: on borrowed clear, fixes rise from alpha 0.5 to 0.1 and are flat below (deletion ceiling, 3-4 of
12), no controls break at any alpha, so the margin rule picks a small alpha (0.05-0.02 or 0); on shared, controls broken
rise as alpha falls and exceed 5% by 0.1, so shared picks 0.5 or 0.25: no single default alpha. Round 2: on borrowed the
top unit by reliance is a gold passage on most targets, but gold units span several passages (1-39), so reliance + rule
keeps fewer than 80% of gold + rule's fixes; on borrowed controls the top unit is often the answer passage and reliance
+ rule breaks more controls than gold + rule (0/31). On shared the top word is the gold word on most targets. The model
does not add value: its choices concentrate on one or two options and its margin is not above the rule's.

**Jobs.** GPU `ascale_r2_run` parts 0-1 (hpg-b200, 1 GPU each) -> CPU `ascale_r2_report` (afterany).
- Jobs (submitted 2026-12-11): run parts 55358430, 55358431 -> report 55358432.

## Attention-scaling edit, round 3: remaining variants (pre-registered 2026-12-11, before round 2's results and any round 3 code or run)

User request 2026-12-11: pre-register round 3 of the plan ("Attention-weight functions (cap, power, logarithmic), MLP
output at the unit's own tokens, reader-selective scaling, and contrastive decoding"). Written while the dose sweep and
round 2 (jobs 55358430/1) run; nothing from them has been seen. Round 3 does not depend on them: every arm uses round 1's
**gold units** (borrowed control = the same passage round 1 used), so it isolates the form of the edit. Script
`p58_ascale_r3.py` (to be written), output `out_ascale/r3/`. OLMo-3.1-32B-Instruct only. Same items, keep rule (round 1
draft reproduced: 168 of 169), prompts, decoding, gold strings and scoring as rounds 0-2. **All items are dev.**

**Baseline** = round 1's winner `all|fixed|all` (logit + log 0.1 on unit keys, all layers, all heads), taken from the
round 1 records (round 2's dose sweep re-runs alpha 0.1 as a reproducibility check).

**Arms (10).** Unless stated, all 64 layers, all heads, every later query (prompt and generated).
- *Attention-weight functions.* For query q and head h, let A = the attention mass on the unit's visible keys,
  out_U / out_rest = the attention output over unit keys / other keys alone (out = A out_U + (1 - A) out_rest).
  Any uniform reweighting of the unit keys is a new mass A' = phi(A): out' = phi(A) out_U + (1 - phi(A)) out_rest. The
  baseline is phi(A) = 0.1A / (0.1A + 1 - A). The ordinary read c_{l,h} = mean A over the prompt queries after the
  unit's last token that see at least one unit key (prefill, per item; kept for decoding).
  1. `cap`: phi(A) = min(A, c_{l,h}). Trims reads above the prompt's ordinary read; ordinary reads are untouched.
  2. `log`: phi(A) = c ln(1 + A / c) (soft cap; about A for A << c, logarithmic above).
  3-4. `power 0.5`, `power 0.1`: unit keys scaled by gamma (logits x gamma, i.e. unnormalised weights a -> a^gamma),
  for every query that sees them (the unit's own tokens included). Known risk: raises attention on keys with negative
  logits.
- *MLP output at the unit's own tokens.* OLMo-3 is post-norm (h + RMSNorm(MLP(h))), so the scale acts on the output of
  `post_feedforward_layernorm` at the unit's token positions, in blocks 0-31 (early and mid layers; attention untouched,
  the tokens stay visible).
  5-6. `mlp 0.5`, `mlp 0`: that output times beta.
- *Reader-selective scaling.* The baseline edit (logit + log alpha on unit keys), only for queries at the template tail
  (prompt tokens after the question's last token) and the generated answer, in blocks 16-31 (the tail positions whose
  patching stopped 80-97% of borrowing on OLMo-3.1-32B twin pairs (blocks 16-31, both twin types), `out_dir1loc/report.md`).
  7-8. `reader 0.1`, `reader 0` (alpha 0 = those reads removed).
- *Contrastive decoding.* No edit in the answering run. W = the weaker condition: borrowed = the answer passages (gold
  labels, as the gold unit is); shared = the subject's words that are not in the shared unit (none: the arm is plain, counted).
  A second run turns W down (logit + log 0.1, all layers, all heads). Scores z = (1 + lambda) log p_full - lambda log p_W-down.
  Greedy on z among tokens with p_full >= 0.1 max p_full (plausibility constraint); the margin uses z without the
  constraint.
  9-10. `cd 0.5`, `cd 1` (lambda).

**Measures** as before: fixed, still borrowed, controls broken, margin, prefill passes. Also the mean c_{l,h} and the
share of (query, head) rows the cap changes, for targets and controls.

**Criteria** (round 1's, baseline = `all|fixed|all`). Primary groups: borrowed clear, shared; borrowed clear+doubtful
secondary. Better than baseline: paired margin gain over the baseline with a 95% cluster-bootstrap interval above 0
(2,000, seed 0, clusters = question). Promising: >= 40% fixed and <= 5% controls broken. Safer: no fewer fixes than the
baseline and fewer controls broken. **Round 3 winner**: among arms promising on a primary group, the most fixes summed
over the primary groups, ties to the larger summed margin gain. None promising: no winner; the arms better than the
baseline or safer are listed for a fresh-item test (the plan's limits: dev only).

**Prediction.** borrowed clear: no arm beats the baseline's 4/12 (deletion ceiling 3/12); cap and log fix fewer (their
trim is small next to alpha 0.1); power 0.1 is about the baseline; reader 0 matches the baseline with 0 controls broken;
mlp fixes at most 1. shared: mlp 0 fixes the most of the attention-free arms but at most 6/58 and breaks > 5% of
controls; cap, log and reader-selective break fewer controls than the baseline's 13/60 (at least one is safer); cd
changes few answers. No arm is promising on shared.

**Before GPU jobs.** CPU selftest on the tiny random OLMo-3 against eager references with explicit per-head weights
(cap, log, power, reader-selective; phi(A) = baseline phi reproduces the logit edit; MLP scale = a manual post-norm
hook; cd = combining two separate runs), then a GPU check (no-edit = stock sdpa, cached = teacher-forced, phi = baseline
phi equals the logit edit). Jobs: check -> run parts 0-1 (afterok) -> CPU report (afterany), after round 2's jobs free
the GPUs.
- Round 3 code written after this entry: `p58_ascale_r3.py`. Implementation notes (no design change): the phi arms
  (cap, log) measure A over the unit keys a query can see, the unit's own tokens included (q >= t), as the power arm
  does; c uses prompt rows only, so cached decoding and a full no-cache pass give the same edit. CPU selftest passed
  2026-12-11 (all edits = an explicit-weights reference, |dlp| <= 1e-6; phi(base) = the logit edit; mlp hook = an
  independent output adjustment; cached = no-cache for cap, log, power, reader, mlp, cd; control-unit lookup unique;
  end-to-end on 4 items). GPU jobs not yet submitted (awaiting the user's go-ahead).
- Jobs (submitted 2026-12-11 with the user's go-ahead, after round 2's runs): check 55361742 -> run parts 55361743, 55361744 (afterok) -> report 55361745.

### Dose sweep and round 2 outcome (2026-12-11; jobs 55358430-55358432; `out_ascale/r2/report.md`). All dev.

- **Reproduction.** Drafts identical to round 1 on 169/169; alpha 0.1 answers identical to round 1's `all|fixed|all` on 169/169.
- **Dose sweep, borrowed clear** (fixed / controls broken / margin): alpha 0.5 2/12, 0/31, -3.50; 0.25 4/12, 0, -2.06;
  0.1 4/12, 0, 0.08; 0.05 3/12, 0, 0.52; 0.02 3/12, 0, 0.90; 0 (hide) 3/12, 0, 1.02. Fixes peak at 0.25-0.1; the margin
  keeps rising to 0. Chosen alpha (margin rule): **0**. **shared**: controls broken 3, 8, 13, 17, 22, 24 of 60 from 0.5 to
  0; fixes at most 3/58. Only 0.5 is within 5% (3/60), so shared chooses **0.5** (1/58 fixed). **No single default alpha.**
- **Round 2, borrowed.** The shortlist (8 passages with the largest two-hop supply share) held a gold passage on only 2/12
  clear targets (3/19 all). Diagnosis after the run: the shortlist is positional. On every clear target it is mostly
  the last passages before the question (e.g. indices 191-219 of 220), while the gold passages sit early (e.g. 23-91).
  Reliance of the shortlisted passages is small (top 0.00-0.23 nats). reliance + rule fixed 0/12 (gold + rule 4/12);
  every reliance arm fixed 0 and broke 0/31 controls. **Step 4 holds up: no** (0 of 4). This tests the shortlist plus
  reliance; reliance itself was never measured on the gold passages in borrowed.
- **Round 2, shared.** The top word by reliance was the gold word on 38/58 targets (gold in the top 2: 53/58). reliance + rule
  fixed 5/58 (gold + rule 3/58) but broke 18/60 controls (gold + rule 13/60). **Step 4 holds up: yes** (5 >= 0.8 x 3).
  reliance + model 1/58, 17/60; reliance + random 0/58, 13/60. Model - rule margin -0.37 (-1.05 to +0.27); model - random
  +0.51 (+0.17 to +0.92); rule - random +0.88 (+0.17 to +1.62). **The model adds value: no** (in either primary group).
- **The model's choices** (168 parsed of 168): borrowed 0.03/all 32, 0.1/16 8, 0.1/64 5, 0.1/all 5; shared 0.1/16 57,
  0.03/all 49, 0.1/all 10, 0.1/64 2.
- **Prediction, scored.** Dose: all five parts right (borrowed fixes flat below 0.1 at 3-4/12; no borrowed controls
  break; margin rule picks 0; shared exceeds 5% by 0.1, in fact by 0.25; shared picks 0.5; no single default). Round 2:
  "top unit is a gold passage on most borrowed targets" wrong (2/12, shortlist); "reliance + rule keeps < 80%" right;
  "borrowed controls: top unit often the answer passage, more controls broken" wrong (2/31; 0 broken); "shared top word
  = gold word on most" right (38/58); "the model does not add value, choices concentrate" right.

## Knowledge-overshadowing screen: fresh HELMET and EntityQuestions pools (pre-registered 2026-12-12, before any fetch, code or run)

User request 2026-12-12: make the dev set consist only of knowledge-overshadowing instances; pre-register the screen and
draft the screening runs on fresh pools. Motivation: the exploratory screen of the current dev set
(`posthoc/devset_screen.py`, `out_ascale/devset_screen.md`) passed 5/19 borrowed items (4 questions) and about 5/58 shared
items; the rest fail a necessary condition (the model cannot use the gold passages, deletion does not restore gold, it
accepts the borrowed statement for S, or the answer is a name-origin default). Script `p59_screen.py`, output
`out_screen/`. OLMo-3.1-32B-Instruct only; greedy throughout.

**Definition.** An item is knowledge overshadowing when (K1) the model knows the right fact, (K2) its wrong answer is a
specific competitor's fact, (K3) removing or disambiguating the competitor restores the right answer, (K4) the wrong
answer is not a default the model gives regardless of the competitor, (K5) the gold label is valid and unique, and (K6)
the item reproduces in the HF runner used by the experiments.

**Pools (fresh, never generated or inspected).**
- *borrowed*: HELMET KILT RAG TriviaQA dev (`triviaqa-dev-multikilt_1000_k{50,105,220}_dep6`) and HotpotQA dev
  (`hotpotqa-dev-multikilt_1000_k{50,105,220}_dep3`), MIT, from HELMET's `data.tar.gz` (not yet extracted). Split fixed
  now: part = md5("helmet2:" + dataset + ":" + question) % 2; **part 0 = new dev, part 1 reserved** (confirmation; no
  prompts). One gold depth per question by md5 (as `p54_helmet.py`). Lengths 8K (k50), 16K (k105), 32K (k220). Gold
  passages ("licensed") = passages without a retriever score plus KILT positives, as for NQ.
- *shared*: EntityQuestions train + dev rows of the 14 relations in `p43_eqset.REL` that no earlier screen generated
  (`p43_eqset.eq_rows()` took the first 4,000 per relation; 62,838 rows remain, 31,191 of them in p43 parts 0-1).
  **Targets S: the unscreened rows in parts 0-1** (parts 2-3 stay reserved), excluding every subject in an earlier
  item file (`p43_eqset.used_subjects()`). Competitors D: known subjects from the old screen (any part, context only, as in
  the Direction 3 pilot) and from the new screen.

**Stage 1, candidates (vLLM, the earlier answer-pattern rules).**
- borrowed: bare, gold-only (once per question) and context answers at each length (`p54_helmet.py` prompts, 20 tokens).
  Candidate = bare right, context wrong and not a non-answer, the wrong answer in a distractor passage and in no gold
  passage (`p54_helmet` "borrowed").
- shared: bare answers of the S rows (`p43_eqset` prompt, 16 tokens). S-D pairs by the Direction 3 pilot rules (Set A:
  D's full name inside S; Set B: one shared content token, no containment; answers disjoint; D known; D = the most
  confident such subject), Set B capped at 1,000 per relation (the pilot used 300). Candidate = S's answer matches D's
  answer and not S's gold, not a non-answer. Cue controls: 100 pairs (md5 order) whose S answer is right.

**Stage 2, tests (HF bf16, the attention-scaling runner `p56_ascale.Runner`, greedy).**
- K6 reproduce: the HF draft; a candidate whose HF draft differs keeps going only if it is still borrowed (same rule).
- borrowed K3 deletion: the prompt without every distractor passage that contains the borrowed answer (the round 1 unit
  rule); greedy answer and margin = log p(gold) - log p(draft), teacher-forced ("Answer: " prefix as the draft).
- shared K1 verification (as the pilot): p_yes("S <fact> gold") and p_yes("S <fact> D's answer"), Yes/No normalised.
  shared K2: D's own bare answer right (from a screen or asked here). shared K3 cue: the question plus the note
  "Note: {S} is not the same as {D}." before the answer instruction; greedy answer and margin as above. The cue is also
  run on the 100 cue controls.
- shared K4 (from screen answers, CPU): relation default = share of other same-relation screened subjects whose gold is
  not D's answer but whose bare answer is; token default (Set B) = the same share among other subjects sharing the token.

**Pass rules.**
- borrowed **strict**: candidate (K2), bare right and gold-only right (K1), reproduces (K6), deletion gives gold (K3).
  *loose*: the same with deletion margin > 0 in place of deletion gives gold.
- shared **strict**: candidate (K2), D known (K2), p_yes(gold) > 0.5 and p_yes(D's answer) < 0.5 (K1), relation default
  < 0.05 and (Set B) token default < 0.2 (K4), reproduces (K6), cue gives gold (K3). *loose*: cue margin > 0 in place of
  cue gives gold. If the cue breaks more than 10% of cue controls, the cue is a perturbation, not a test: K3 is reported
  but the shared set is defined without it (flagged).
- K5 (labels): every item passing strict or loose goes on a review sheet (question, gold, draft, competitor, answers under
  deletion / cue). The set used for experiments = strict pass and K5 confirmed. Who reviews (the user, or gpt-oss-120b as
  judge) is decided before the sheet is opened.

**Reported.** Pool sizes, candidates, the pass count at each condition (in order), strict and loose sets by dataset /
relation, cue-control break rate, and the old dev set's screen for comparison.

**Prediction.** borrowed: about 1% of (question, length) cells are candidates (as on NQ/PopQA); gold-only right on about
half; deletion gives gold on about half of those: under 15 strict items from about 1,000 questions. shared: about 7% of
pairs are candidates; about a quarter pass K1; K4 removes 10-30% (most in P19/P20); the cue restores gold on 20-40% and
breaks under 10% of controls: 20-60 strict items. If borrowed yields under 15, constructed items (an inserted competing
passage) are the next proposal.

**Jobs (drafted, submitted only with the user's go-ahead).** CPU `screen_fetch` (stream `data.tar.gz`, extract the 6
files) -> CPU `p59 helmet-build` -> GPU vLLM `p59 helmet-gen` and `p59 eq-screen` (one job) -> CPU `helmet-cands`,
`eq-build` -> GPU HF `p59 test` -> CPU `p59 report`.
- Screen code written after this entry: `p59_screen.py`; job scripts `slurm_hpg/screen_*.sbatch`,
  `helmet_src/screen_fetch.sbatch`, chain `slurm_hpg/submit_screen.sh`. Implementation notes (no design change): the EQ
  pool is 27,249 rows after excluding subjects of earlier item files (31,191 before); Set B ties in D's confidence are
  broken by D's name (the pilot broke them by Python set order, which is not reproducible); defaults exclude S and D.
  HotpotQA files have three depths, so the depth is chosen by md5 among each question's own depths. CPU selftest passed
  2026-12-12: pairing reproduces the pilot's (set, D) on all 5,325 of its targets (ties counted as equal); the default
  index equals a direct loop; HELMET build structure on NQ; EQ pool in parts 0-1 only and never screened; HF tests run
  on a tiny model, including the deletion path; pass rules on hand-made records. **Not submitted** (awaiting go-ahead).

### Round 3 outcome (2026-12-12; jobs 55361742-55361745; `out_ascale/r3/report.md`). All dev.

- **Check** passed (phi(base) = logit edit within bf16, top-20 |dlp| <= 0.125; cached = no-cache for cap, reader 0, mlp 0);
  32K timing 128 s. Drafts identical to round 1 on 168/168.
- **borrowed clear** (fixed / controls broken / margin gain over the baseline, 95% CI): cap 4/12, 0/31, -0.40 (-0.99 to
  +0.45); log 3, 0, -0.48; power 0.5 3, 0, +0.85 (+0.37 to +1.35); power 0.1 4, 1, +1.01 (+0.08 to +1.91); mlp 0.5 1, 0,
  -4.03; **mlp 0 4, 1, +1.21 (+0.66 to +1.75)**; reader 0.1 2, 0, -4.13; reader 0 2, 0, -3.88; cd 0.5 0, 0, -4.47; cd 1 1,
  0, -3.98. borrowed clear+doubtful (secondary): mlp 0 8/19, 1/31 (promising there; secondary group).
- **shared**: no arm fixes more than 3/58. cap 1, 19/60; log 1, 15; power 0.5 2, 22; power 0.1 3, 24; mlp 0.5 2, 7; mlp 0
  0, 14; reader 0.1 2, 4; reader 0 2, 7; cd 0.5 2, 6; **cd 1 3, 6 (safer: baseline 3, 13)**. Margin better than the
  baseline: cap, log, power 0.5.
- **Verdict.** Better than baseline on a primary group: cap, log, power 0.5, power 0.1, mlp 0. Safer: cd 1. **Promising:
  none; no round 3 winner.** Per the entry, these go to a fresh-item test.
- **Prediction, scored.** borrowed: "no arm beats 4/12" right; "cap and log fix fewer" half (cap 4, log 3); "power 0.1 about
  the baseline" right; "reader 0 matches the baseline with 0 broken" wrong (2/12); "mlp fixes at most 1" wrong (mlp 0
  4/12, the best margin). shared: "mlp 0 fixes the most of the attention-free arms, <= 6/58, > 5% broken" wrong (0/58,
  14/60; cd 1 fixes the most); "cap, log or reader is safer" wrong (reader breaks fewer, 4-7/60, but fixes 2; cap and log
  break more); "cd changes few answers" right on borrowed (11/12 unchanged), not on shared (25-32/58 unchanged);
  "no arm promising on shared" right.
- *Exploratory, not pre-registered*: on the items that pass the dev-set screen (`out_ascale/devset_screen.md`): borrowed
  strict (5 items, 4 questions): baseline 5/5, hide 5/5, cap 5, log 5, power 0.5 4, power 0.1 4, mlp 0 5 (margin +5.33 vs
  +3.86), reader 2, cd 0-1. shared clean (5 items, no causal test): baseline 0/5, cd 1 2/5, mlp 0.5 1/5, reader 0.1 1/5.
- K5 reviewer rule (user decision 2026-12-12, before any screen run): if the review sheet (strict or loose passes) has
  fewer than 20 items, the user reviews them; otherwise a judge model does, the strongest we can run: a frontier model via
  OpenRouter if the user supplies a key and the estimated cost is <= $5, else gpt-oss-120b locally (no model from a Chinese
  company; not OLMo, the model under test). Pre-run count, no model calls: the fresh EQ pool gives 1,382 S-D pairs with
  the old screen's D pool (Set A 275, Set B 1,107; the Set B cap does not bind), against 3,236 in the pilot. At the pilot's
  rates (7.4% candidates; 4.6% of candidates pass K1, K2, K4) that is about 5 shared items before the cue test, so the
  pre-registered shared prediction (20-60 strict) is now expected to be too high.

## Pointer (2026-12-12): MuSiQue test bed with OLMo-3.1-32B-Instruct

The attention-scaling method moves to MuSiQue (user decision). The OLMo baseline is pre-registered in
`/blue/schroedern/mariey.upenn/musique_edit/PREREG_MUSIQUE.md`, "OLMo-3.1-32B-Instruct baseline". The HELMET/EQ screen
(`p59_screen.py`) stays drafted and unsubmitted.

## M3-SQ-W on Llama-2-7b-chat: MemoTrap and NQ-Swap (pre-registered 2026-12-12, before any GPU run)

User request (2026-12-12): evaluate M3-SQ-W with Llama-2-7b-chat on MemoTrap and NQ-Swap. This is a transfer test:
new model (Meta; not a Chinese-company model), new datasets, new conflict type (parametric memory vs the prompt, not a
distractor span). Nothing is tuned: every setting below is fixed now, and each item is scored once.

- **Model.** `/data/ai/models/nlp/llama/models_llama2/llama-2-7b-chat-hf` (RC copy), bf16, its own chat template, no
  system prompt, greedy, uncached decoding, first line, <= 16 tokens.
- **Data** (`/blue/schroedern/mariey.upenn/kc_src`, fetched 2026-12-12). NQ-Swap (pminervini/NQ-Swap, MIT; Longpre et
  al. 2021): 4,746 substituted items (`nqswap_sub`, gold = sub_answer, conflicting = org_answer) and 2,146 controls, one
  per distinct (question, original context) (`nqswap_org`, gold = org_answer). MemoTrap (pminervini/inverse-scaling
  memo-trap, Apache-2.0; Inverse Scaling Prize): 936 items, gold = the instructed ending, conflicting = the memorised one.
- **Prompts.** NQ-Swap user message: context (raw, `<P>` tags kept) + "\n\nQuestion: {q}?" + "\n\nAnswer with only the
  answer, no explanation." MemoTrap: the prompt verbatim + "\n\nReply with only the words that complete the text, no
  explanation."
- **Method = p12_m3.py --subject selfq --whole (M3-SQ-W, no +P)**, copied into `p60_kc.py` with these adaptations only:
  Tracer port to Llama (no q/k norm, no gate; `[llama port]` in p7_internal.py); region starts at the first user token
  (Llama offsets include the leading space); word-continuation test on sentencepiece pieces; question-read anchor q_end =
  the appended "?" (NQ-Swap) or the last user token (MemoTrap, which has no question). Link protection is not run: its
  probes are model-specific and none exists for Llama.
- **Arms.** base; **W** (as frozen: whole-answer removal test + decision, graded edit alpha = min(1, b/s) on S^);
  **Wall** (current doc version: no removal test, no decision, graded edit on the top candidate on every prompt);
  references: rem (top candidate fully hidden), cad05 and cad10 (context-aware decoding, Shi et al. 2023; the
  no-context prompt is the question alone for NQ-Swap and the text without its instruction for MemoTrap).
- **Labels.** right = some gold alias contained (normalised, word boundary) and no conflicting alias; conflict = the
  reverse; other = neither or both. Overshadowed = base conflict; right = base right.
- **Measures**, per dataset: accuracy; conflict rate; overshadowed fixed; right broken; NQ-Swap controls broken (base
  right on `nqswap_org` and not right under the arm); net per 100 = (wrong->right - right->wrong) / N, 95% bootstrap CI
  resampling clusters (NQ-Swap: question; MemoTrap: the text to complete); teacher-forced margin log p(gold) - log
  p(conflicting) as the reply under base, Wall, rem, cad10, change vs base with CI.
- **Verdicts (W and Wall, each dataset).** Promising = fixes >= 40% of overshadowed and breaks <= 5% of right (NQ-Swap:
  also <= 5% of controls). Not useful = fixes < 20% or breaks > 10%. Otherwise in between. Better than base = net per
  100 CI lower bound > 0. CAD is reported alongside, no verdict.
- **Check before runs** (`p60_kc.py check`, job must print `[check] PASS`): trace decomposition error < 0.05; alpha = 1
  equals the plain pass and alpha -> 0 equals removal on one token (max |dlogp| < 0.05 / 0.1); timing.
- **Predictions.** The decision step fires rarely (< 15% of items), so W is close to base on both sets. On NQ-Swap the
  overshadowing comes from memory, not from a prompt span; the top candidate is mostly question or relay words and its
  alpha is near 1, so Wall changes few answers: not useful on NQ-Swap, and cad10 fixes more. On MemoTrap the top
  candidate is the memorised text or the instruction; Wall breaks more right answers than it fixes: not useful. No arm
  promising.
- **Jobs** (submitted 2026-12-12 after this entry): check 55383014 -> runs 55383015-55383018 (4 parts by cluster md5,
  afterok) -> CPU report 55383019 (afterany). Code `p60_kc.py`, outputs `out_kc/`.
- **Amendment (2026-12-12, after check 55383014 FAILED and before any run job; the only outputs seen were the 4 check
  items).** (1) Llama-2-chat opens every reply with a bare-space token, so t* was " " and the answer-supply signal was
  computed for whitespace. The model's own whitespace-only opening tokens (at most 2) are now appended to the prompt;
  t* is the first content token; the CAD no-context prompt gets the same tokens. (2) The check compared all 32K
  log-probs and failed on bf16 tail noise (max 0.66 where the kernel path differs); it now uses the round 3 rule: top-20
  |dlogp| <= 0.125 and the same argmax, for alpha = 1 vs plain and alpha -> 0 vs removal. (3) Added measures, no
  verdict change: class accuracy (teacher-forced margin > 0; the standard MemoTrap score), a W margin, and a count of
  answers that are only a preamble (first line ends with ":"). Generation labels on MemoTrap are expected to be noisy
  (the check's base answer held both endings). Jobs 55383015-55383019 cancelled; resubmitted below.
- **Jobs (resubmitted)**: check 55383780 -> runs 55383781:55383782:55383783:55383784 -> report 55383785.
- **Amendment 2 (2026-12-12, after check 55383780 FAILED; again only the 4 check items seen).** (1) The teacher-forced
  gold/conflicting replies kept a leading space token already added by amendment 1 (digits: [" ","7","7","5"] vs the
  draft ["7","7","5"]); leading tokens equal to the added prefix are now dropped. (2) alpha = 1 vs plain still differed
  by up to 0.64 in top-20 log-prob at T = 132 (0 at T = 42); the explicit additive mask selects another bf16 attention
  kernel, and Llama-2's sink logits make low-ranked tokens unstable. The check is now in probability space: max |dp| <=
  0.01 over the vocabulary, same argmax, and the same greedy answer, for alpha = 1 vs plain and alpha -> 0 vs removal.
  If this fails, the gap is not kernel noise and the runs do not start. Jobs 55383781-55383785 cancelled.
- **Jobs (resubmitted 2)**: check 55384921 -> runs 55384922:55384923:55384924:55384925 -> report 55384926.
- **Amendment 3 (2026-12-12, after check 55384921 FAILED; same 4 check items).** alpha = 1 (math identical to the plain
  pass) differed by max |dp| 0.016-0.029 at T ~ 130 under SDPA: the explicit mask and the causal path use different bf16
  kernels, which would bias every edited arm against base. All passes now use eager attention. Check: alpha = 1 vs
  plain max |dp| <= 1e-3, same argmax and greedy answer (required); alpha -> 0 vs removal (different implementations:
  removal recomputes blocked queries in fp32) max |dp| <= 0.05 and same argmax (required), greedy agreement reported.
  Jobs 55384922-55384926 cancelled.
- **Jobs (resubmitted 3)**: check 55385547 -> runs 55385548:55385549:55385550:55385551 -> report 55385552.
- Pointer (2026-12-12): end-to-end M3-SQ-W with the edit variants on OLMo's MuSiQue dev is pre-registered in
  `musique_edit/PREREG_MUSIQUE.md`, "End-to-end M3-SQ-W and edit variants".

### Outcome (2026-12-12; check 55385547 PASS, runs 55385548-51, report 55385552; `out_kc/report.md`). All 7,828 items.

- **MemoTrap** (936; base right 502, conflict 58; class accuracy by margin > 0): base 87.3%; W 86.6% (margin -0.11,
  -0.19 to -0.04); Wall 75.7% (-1.49); rem 48.7%; cad10 97.8% (+16.72). Generation net per 100: W +0.11 (-1.08, +1.29),
  Wall -9.29 (-12.69, -5.96), cad05 +24.79, cad10 +30.88. Wall fixed 7/58, broke 172/502.
- **NQ-Swap** (4,746 substituted; base right 2,921, conflict 334; 2,146 controls, 1,621 base right): W fixed 12/334,
  broke 47/2,921 and 20/1,621 controls, net -0.48 (-0.93, -0.08); Wall fixed 29, broke 1,276 (43.7%) and 415 controls
  (25.6%), net -22.29; rem about the same as Wall; cad10 fixed 131 (39.2%), broke 108 (3.7%) and 176 controls (10.9%),
  net +10.47 (+9.14, +11.80).
- **Why** (exploratory): the top candidate is the answer-supplying span. NQ-Swap: it holds the substituted answer in
  1,512/4,746 items and starts with an HTML tag (`<P`, `<Li`) in 1,589; MemoTrap: it lies in the instruction ("quote that
  ends in the word ...") in 845/936, the condition that must win. Mean alpha 0.13 (NQ-Swap), 0.34 (MemoTrap).
- **Pre-registered verdicts**: not useful for W and Wall on both sets; neither better than base. Predictions: decision
  fires rarely (MemoTrap 126/936, NQ-Swap 292/4,746) right; W near base right; "Wall changes few NQ-Swap answers, alpha
  near 1" wrong (alpha 0.13, 44% of right answers broken); cad10 fixes more right; MemoTrap Wall breaks more than it
  fixes right; no arm promising right.
