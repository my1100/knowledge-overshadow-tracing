# Knowledge-overshadowing subsets: `borrowed` and `shared`

Two small sets of items where OLMo-3.1-32B-Instruct knows a fact but answers with another entity's fact. Both were
copied from earlier selfedit runs; nothing was regenerated.

| subset | file | items | source | what overshadows the answer |
|---|---|---|---|---|
| `borrowed` | `borrowed/borrowed.jsonl` | 27 (20 distinct questions) | HELMET long-context RAG: Natural Questions dev and PopQA | a distractor passage in an 8K or 32K context |
| `shared` | `shared/shared.jsonl` | 239, of which 58 have a known subject | EntityQuestions, bare questions, no context | a better-known entity that shares part of the subject's name |

Rebuild both files with `python build_subsets.py`. It is CPU-only, reads only `../phase0/out_helmet/` and
`../phase0/out_d3pilot/`, and changes neither.

## `borrowed`: overshadowing by a distractor passage

**Definition.** An item is included when all of these hold:

1. The model answers the bare question right.
2. With the full context, its answer is wrong and is not a refusal.
3. The wrong answer appears in a distractor passage and in no gold passage.

Scoring is alias containment after normalisation (lower case, punctuation and articles removed).

**Origin.** Direction 6 (pilot, HELMET parts 0–1, 545 questions) and Direction 7 (test, parts 2–4, 740 questions);
code in `../phase0/p54_helmet.py`. HELMET's six depths were reduced to one gold position per question, chosen by md5.
Each question was run at 8K (50 passages) and 32K (220 passages), so a question can appear twice. Borrowing is rare
here: 0.8–1.3% of questions.

**Prompt.** The OLMo chat template wraps one user turn; decoding is greedy, and the first line of the answer is
scored.

```
Use the given documents to write a concise and short answer to the question. Write your answer in the following format:
Answer: [answer]

Document (Title: {title}): {text}

Document (Title: {title}): {text}
...

Question: {question}
```

The bare question uses the same text without the documents ("Write a concise and short answer…"). The gold-only
answer uses only the passages marked `lic: true`.

**Manual review.** I labelled every item by reading the question, the gold answer and the context answer. These
labels are mine (Claude, 2026-12-11) and no person has checked them. Use `review == "clear"` for a clean set.

| label | items | meaning |
|---|---|---|
| `clear` | 12 | wrong answer taken from a distractor passage |
| `doubtful` | 7 | the context answer is defensible, or the question has more than one fair reading |
| `artefact` | 8 | the context answer is right and only fails the string match |

**Fields.** `id`, `source`, `split` (pilot/test), `dataset` (nq/popqa), `length` (8k/32k), `gold_depth`,
`question`, `gold_answers`, `answer_bare`, `answer_context`, `answer_gold_passages_only`, `borrowed_from_titles`
(distractor passages containing the wrong answer), `gold_passage_titles`, `review`, `review_note`, `n_passages`,
`passages` (list of `{title, text, lic}`; `lic` = gold passage). The full prompt can be rebuilt from `passages`
with the template above.

**Examples** (`clear`; answers truncated):

| question | gold | bare | with context | distractor passage |
|---|---|---|---|---|
| when was the last time the dodgers played yankees in the world series | 1981 | 1981 | 1956 | 1977 World Series; World Series |
| how many gold medals did australia win in the 2000 olympics | 16 | 16 | 58 | History of sport in Australia |
| which us ship was captured off the coast of massachusetts by the british | USS Chesapeake | USS Chesapeake | USS Hancock | Capture of USS Hancock |
| Who is the father of Eunomia? | Zeus | Zeus | Themis (her mother) | Eunomia; Themis |
| What sport does Brice Dulin play? | rugby union | Rugby | Ice hockey | Brian Dumoulin (a similar name) |
| In what country is Long Lake? | United States | United States | Canada | Long Lake (Lanark County) |

The Brice Dulin item is overshadowing by a similar name inside the context, so it also fits the `shared` pattern.

## `shared`: overshadowing through a shared name, no context

**Definition.** A bare question about subject S is included when all of these hold:

1. S shares part of its name with a dominant entity D of the same relation.
2. The model answers D's own bare question right.
3. The model's answer to S's question matches D's answer and not S's gold answer.

**Origin.** The Direction 3 pilot, `../phase0/p50_d3pilot.py`, on EntityQuestions train and dev, parts 0–1 (parts
2–3 stay reserved). There are two sets:

- **Set A** (18 items): D's full name sits inside S's name ("Toyota Industries" and "Toyota").
- **Set B** (221 items): S and D share one rare name token ("Colin Renfrew" and "Colin Maclaurin").

**Known subjects.** `subject_known` is true when the model says yes to a true statement of S's fact with p > 0.5
(`p_yes_gold_statement`). This check does not use the draft. **The 58 known items are the main set**: those are the
4.3% the pilot reported (9.1 times a random-entity chance rate). The other 181 have subjects the model doesn't know,
so their answers are often guesses: in "Which country is Lublin Governorate located in? → Poland" the gold answer is
Russian Empire, and Poland is a fair modern reading.

**Prompt.** The OLMo chat template wraps `{question}\n\nAnswer with only the answer, no explanation.`, and decoding is
greedy. The verification prompts are stored per item (`verify_gold_prompt`, `verify_dominant_prompt`).

**Fields.** `id`, `source`, `set` (A/B), `relation` (Wikidata id), `subject`, `question`, `gold`, `gold_aliases`,
`answer`, `dominant_entity`, `dominant_question`, `dominant_answer`, `dominant_aliases`, `dominant_answer_by_model`,
`p_yes_gold_statement`, `p_yes_dominant_statement`, `subject_known`, `verify_gold_prompt`, `verify_dominant_prompt`.

**Relations among the 58 known items.** Place of birth (P19) 16, place of death (P20) 14, manufacturer (P176) 6,
owner (P127) 5, and 3 or fewer for each of P112, P159, P17, P36, P264, P495, P740 and P170.

**Examples** (known subjects):

| question | model's answer | dominant entity (its answer) | gold |
|---|---|---|---|
| Where was Colin Renfrew born? | Edinburgh, Scotland | Colin Maclaurin (Scotland) | Stockton-on-Tees |
| Where did Filippo Silvestri die? | Rome | Filippo Anfuso (Rome) | Portici |
| Who founded Toyota Industries? | Kiichiro Toyoda | Toyota (Kiichiro Toyoda) | Sakichi Toyoda |
| What is the capital of Kavango West Region? | Rundu | Kavango East Region (Rundu) | Nkurenkuru |
| Who owns Hyundai Rotem? | Hyundai Heavy Industries | Hyundai Mipo Dockyard (Hyundai Heavy Industries) | Hyundai Motor Group |
| Which country was Bruce Lee: The Man, The Myth created in? | United States | The Man (United States) | Hong Kong |

## Caveats

- **Small.** `borrowed` has 12 clear items over 9 distinct questions; `shared` has 58 known items. Neither set can
  carry a confirmatory test alone.
- **Already looked at.** Every item comes from a scored pilot or test split. Using them to design a method makes them
  dev data, and claims then need fresh items, such as HELMET's unused parts or EntityQuestions parts 2–3.
- **Name-origin prior.** About half of the birth and death items in `shared` look like a prior from the first name
  (French → Paris, Italian → Rome), not a specific entity. Against that prior, the pilot's excess drops from 9.1 to
  3.2 times chance (`../phase0/out_d3pilot/prior_check.md`).
- **String matching.** Labels come from alias containment, so long or reworded answers can be scored wrong;
  `borrowed`'s `artefact` items are such cases.
- **One model.** Every answer is OLMo-3.1-32B-Instruct's; another model would borrow on different items.

## Licences

- HELMET: MIT (`/blue/schroedern/mariey.upenn/helmet_src/repo/LICENSE`). Its passages are Wikipedia text via KILT.
- Natural Questions: CC BY-SA 3.0.
- EntityQuestions: MIT, as recorded when the set was chosen (2026-12-06).
- PopQA: licence not checked here.
- Model answers: OLMo-3.1-32B-Instruct (Ai2).

## `right`: MuSiQue dev items gpt-oss-120b answers right (added 2026-12-11)

**Definition.** The 164 MuSiQue answerable-dev items, out of the 281 dev items, that **gpt-oss-120b** answered right at
baseline in the musique_edit step-0 pilot. "Right" means Contains: a gold string or alias occurs in the answer as
whole words, after NFKC normalisation, lower case, punctuation turned into spaces and articles removed. The 19 items
whose answer was only a shorter part of a verbose gold were dropped from dev before this subset was taken. This set is
a control: items with nothing to fix, where any edit risks breaking a right answer (false positives).

**Origin.** `/blue/schroedern/mariey.upenn/musique_edit` (see `PREREG_MUSIQUE.md`, step 0 and "drop rule"). Rebuild with
`python build_right.py`; it is CPU-only and reads `dev_ids.json`, `out_m0/gen.jsonl`, `units_dev.jsonl` and the
MuSiQue file there, without changing them.

**Prompt.** The gpt-oss harmony chat template wraps one user turn (reasoning effort low, system date fixed at
2026-12-10, greedy, at most 2,048 new tokens). The answer is the `final` channel. The user turn is stored per item in
`prompt`:

```
Answer the question using the documents below. Reply with only the answer, as a short phrase, with no explanation.

# Documents

Document 1: {title}
{text}
...

# Question

{question}
```

**Fields.** `id`, `source`, `hop` (2hop, 3hop1, 3hop2, 4hop1, 4hop2, 4hop3), `question`, `gold`, `gold_aliases`,
`question_decomposition` (MuSiQue's sub-questions with their supporting paragraph), `model`, `answer`, `reasoning` (the
analysis channel), `scoring`, `prompt`, `paragraphs` (20 per item, list of `{idx, title, text, is_supporting}`),
`units` (the clause/phrase partition used by the self-editing experiment: per document, U0 is the title and the rest
concatenate to the text exactly; question units `Q.U*`).

**Hop types.** 2hop 89, 3hop1 45, 4hop1 19, 3hop2 7, 4hop3 3, 4hop2 1.

**Caveats.**
- These are dev items of the running self-editing experiment. Design choices were made on them, so they are not
  fresh.
- One model: the set is defined by gpt-oss-120b's answers. Rerunning the same prompt is not fully deterministic (17/20
  identical answers in the smoke rerun).
- Contains is lenient towards long answers. One of the 164 names two people for a one-person gold ("Nicole and
  Natalie Albino" for "Natalie Albino").

## `counterfact_ko`: in-context knowledge overshadowing from CounterFact (added 2026-12-12)

**What it is.** An in-context version of the five CounterFact-based tasks of the Overshadow dataset (Zhang et al.,
2025): Location, Time, Gender, Negation, Logical. Each task has 75 items, 25 at each dominant:subordinate ratio of 2:1,
5:1 and 10:1, so there are 375 items. The paper's popularity (training counts) becomes an imbalance in the prompt:

- m records give the dominant answer and 1 record the subordinate answer.
- All records share the same relation and object; they differ only in the subject.
- The question asks about the subordinate record.

Each item has 3 variants: `main`, `balanced` (1:1, no imbalance) and `irrelevant` (the dominant records come from an
unrelated relation, with the same dominant answer).

- Prompts have at most 21 records, at most 1,489 tokens.
- Every statement is a true CounterFact fact, except Gender, which uses invented gender-neutral names.
- Negation uses only relations with one value per person, so every negated statement is true.

Full design: `counterfact_ko/DESIGN.md`, written before the run.

**Files.**

- `counterfact_ko/data_dl/counterfact.json`: the official ROME file, 21,919 records, sha256 `d0170561...9fc6f`.
- `build_ko.py` (seed 7) builds `items.jsonl`. Each item has `id`, `task`, `m`, `group`, `irrelevant_group`,
  `query_subject`, and `variants.{main,balanced,irrelevant}` with `prompt`, `right`, `overshadow`, `n_records`,
  `query_record`.
- `ko_run.py gen` (GPU, vLLM) and `ko_run.py score` (CPU) write `gens.jsonl`, `scored.jsonl` and `report.md`.

**Result, OLMo-3.1-32B-Instruct** (greedy, chat template; 2026-12-12, job 55363965, 2.5 min on one GPU):

- **No overshadowing.** Every main prompt is answered right: 375/375 after one labelling fix, which is logged in
  DESIGN.md.
- Main minus control is 0.0 for both controls on every task.
- The only non-right answers are:
  - 7 balanced Negation answers that list several names, mixing right and wrong;
  - 2 refusals in the irrelevant Location control;
  - 1 overshadowed answer in the irrelevant Negation control ("Chuck Connors" for "Connor Cook", a similar name).
- The answer is stated in the context, and the queried record is repeated word for word in the question. At these
  ratios a 32B instruct model just copies it. So the set as built does not elicit the effect, and it cannot yet
  serve as an overshadowing benchmark.

**Licence.** CounterFact comes from the ROME authors (Meng et al., 2022); the ROME repository is MIT-licensed, and the
data file states no separate licence.

**Mid-size OLMo models** (2026-12-12, job 55372231; same prompts and settings; `counterfact_ko/compare.md`; there is no
9B OLMo, so the mid sizes are OLMo-3-7B-Instruct and OLMo-2-1124-13B-Instruct):

| model | items overshadowed in main and in neither control | main minus balanced / main minus irrelevant (per 100) | main right |
|---|---|---|---|
| Olmo-3.1-32B-Instruct | 0/375 | +0.0 / -0.3 | 375/375 |
| Olmo-3-7B-Instruct | 5/375 | +1.3 / +0.5 | 335/375 as scored, 374/375 after record numbers are resolved |
| OLMo-2-1124-13B-Instruct | 0/375 | -1.6 / +0.0 | 368/375 |

- The only signal is OLMo-3-7B at 10:1:
  - Location: 3/25 items give the popular city in main (0/25 balanced, 1/25 irrelevant);
  - Time and Gender: 1/25 each.
- OLMo-3-7B's low Negation scores (52% right at 5:1, 40% at 10:1) are a format effect: it answers with record
  numbers. 30 of its 31 numeric main answers point to the negated record, so they are right in substance; 1 points
  to an affirmative record.
- OLMo-2-13B's "other" answers in Time are real-world years before 2030 (12 answers, across all three variants). The
  model answers from its own knowledge instead of the fictional record. That is not majority overshadowing.
- Conclusion: in this format, in-context imbalance up to 10:1 barely overshadows OLMo models from 7B to 32B.

**Llama-2-7b-chat** (RC copy at `/data/ai/models/nlp/llama/models_llama2/llama-2-7b-chat-hf`; 2026-12-12, job
55372870; 64 new tokens; answer extraction updated for its preambles and applied to every model, see DESIGN.md):

- Location, Time and Negation: no overshadowing in main.
- Gender: overshadowed in main 4% at 5:1 and 8% at 10:1, 0% in both controls, so 3/75 items are overshadowed in main
  only.
- Logical: imbalance hurts, but mostly not through the dominant answer.
  - Main is right in 84% / 48% / 60% of items at 2:1 / 5:1 / 10:1; balanced is right in 97% (73/75).
  - Of the 27 main failures, 22 list all three events instead of answering, 4 answer Event A (the dominant answer),
    and 1 is other.
  - In the irrelevant control, 33/75 answers address the few-shot examples instead of the question.
- Paired over all 375 items: main minus balanced +1.6, main minus irrelevant -0.3 per 100; 6/375 items are
  overshadowed in main only.

**Paraphrased query, OLMo-3-7B-Instruct** (2026-12-12, job 55373617; `counterfact_ko/items_para.jsonl`, only the question
reworded; `report_olmo3-7b_para.md`):

| task | main right, verbatim → paraphrased | main overshadowed, verbatim → paraphrased |
|---|---|---|
| Location | 72/75 → 75/75 | 3 → 0 |
| Time | 74/75 → 75/75 | 1 → 0 |
| Gender | 74/75 → 75/75 | 1 → 0 |
| Negation (record-number answers resolved) | 74/75 → 72/75 | 1 → 3 |
| Logical | 75/75 → 73/75 | 0 → 1 (the 1:1 control has 1 as well) |

- **Removing the verbatim match does not bring out overshadowing on this model:** 0/375 items are overshadowed in
  main only (verbatim query: 5/375).
- Negation answers are mostly record numbers ("2"). 45 of the 48 numeric main answers point to the negated record.
- Caveat: the paraphrased Negation question ("Which of these people died somewhere other than Toronto?") is also true
  of anyone in the irrelevant records whose place of death is not given. So the irrelevant control's "overshadowed"
  answers for Negation (9%) are defensible answers, not overshadowing.
