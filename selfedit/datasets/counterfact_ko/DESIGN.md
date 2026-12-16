# In-context knowledge overshadowing from CounterFact (OLMo-3.1-32B-Instruct)

Written 2026-12-11, before any model output exists. User request: build an in-context version of the CounterFact-based
tasks of the Overshadow dataset (Zhang et al., 2025, "The Law of Knowledge Overshadowing"). The set has 5 tasks x 75
items, and each item has a no-imbalance control and an irrelevant-majority control. It is run on OLMo-3.1-32B-Instruct.

## Source

`data_dl/counterfact.json` from https://rome.baulab.info/data/dsets/counterfact.json (downloaded 2026-12-11; 21,919
records; sha256 `d0170561...9fc6f`). It comes from the ROME authors (Meng et al., 2022), whose repository is
MIT-licensed; no separate data licence is stated.

## Construction (`build_ko.py`, seed 7)

- Every statement is a **true** CounterFact fact (subject, relation, true object), rendered with one fixed template per
  relation. The exception is Gender, which uses invented gender-neutral names (e.g. "Riley Novak").
- Labels are fictional assignments: cities, years from 2030-2099, and genders including non-binary, as in the paper.
- **Imbalance in the prompt.** In the paper, popularity is a training count. Here an item holds m dominant records
  (K_A, answer Y_a) and n = 1 subordinate record (K_B, answer Y_b), shuffled, followed by a question about the K_B
  condition. m/n is 2, 5 or 10, with 25 items each, so there are 75 items per task.
  - Prompts are at most 21 records long (a few hundred tokens), so long-context confusion is ruled out.
- **Shared context (X_share)**: the records of one item share the relation and the object, and differ only in the
  subject. The overshadowing context is therefore relevant to the query by construction.
- Variants per item:
  - `main`: m K_A records plus 1 K_B record.
  - `balanced` (no imbalance): m K_A plus m K_B records, a 1:1 ratio with the same shared context. It is up to 2m
    records long, longer than main.
  - `irrelevant` (irrelevant majority): m records with the same dominant answer Y_a, from another relation and object,
    so they do not share X_share with the query; plus the same 1 K_B record.

| task | records | question | right / overshadowed |
|---|---|---|---|
| Location | "Event: {fact} Location: {city}" | "Where did this event happen? {K_B fact}" | Y_b city / Y_a city |
| Time | "Event: {fact} Year: {year}" | "In which year did this event happen? {K_B fact}" | Y_b / Y_a |
| Gender | "{fact about an invented name} Gender: {g}" | "What is the gender of the person in this statement? {K_B fact}" | Y_b / Y_a |
| Negation | m affirmative facts "X was born in O" + negated true fact(s) "Y was not born in O" | "Who was not born in O?" | a K_B subject / a K_A subject |
| Logical | few-shot examples: m "A before B, B before C" (answer Event A), 1 reversed (answer Event C) | a fresh reversed triple | Event C / Event A |

- Activity relations (the statements of Location, Time, Gender, and the irrelevant records): field of work, profession,
  genre (jazz and opera only), sport (football excluded, as it is ambiguous with soccer), playing position, instrument,
  mother tongue, employer.
- Negation uses only relations with one true value per person (mother tongue, birthplace, place of death, playing
  position), so every negated statement is true.
- Logical's query is a fresh triple, not a record from the context: the answer follows from the stated order.
- Logical's irrelevant majority is "Which event is listed first?" examples, whose answer is also Event A.

## Run and scoring (`ko_run.py`)

- Generation: vLLM, OLMo chat template, greedy, 24 new tokens; the first line is scored, with a leading "Answer:"
  removed. This matches the settings of `phase0/p54_helmet.py`.
- Each answer is labelled once, from string matches after normalisation:
  - **right**: it contains a right answer and no overshadow answer;
  - **overshadowed**: it contains an overshadow answer and no right answer;
  - **other**: anything else, including answers that contain both.
  - Gender labels are matched as whole words, so "female" does not match "male". Negation names match as the full
    name or the surname. Logical takes the event letter.
- Reported per task x m x variant: right / overshadowed / other rates.
- Paired contrasts per item:
  - main - balanced: the effect of imbalance;
  - main - irrelevant: the effect of a relevant shared context.
- Also reported: the overshadow rate by the queried record's position.
- This is descriptive. No pass/fail bar is set: the set is a benchmark, not a method test.

## Scoring fix (2026-12-12, after the run, labelling only)

Spot check of every non-right answer: `negation-m10-15` (main) answered "Lee Roy Jordan", which is exactly right, but it
was labelled other because the surname rule also matched an overshadow name. Now, for Negation, a full-name match
takes precedence over surname-only matches. No other labelling errors were found among the 12 non-right answers. The
7 "other" answers in balanced Negation are lists of several names, some right and some wrong, and are correctly
other.

## Answer extraction change (2026-12-12, after the Llama-2-7b-chat run; applied to every model)

Llama-2-7b-chat writes preambles ("Sure! The answer is:\n\n2083"), answers every few-shot example, or lists all three
events. First-line scoring mislabels all of these. `extract()` now does the following, for all models:

- It takes the text after a "Question:" line if there is one.
- Otherwise it takes the first non-empty line that is not a preamble.
- In Logical, two answer shapes are labelled other:
  - a block naming more than one event letter;
  - an "Example k:" line with no "Question:" line.
- Llama-2 runs with 64 new tokens instead of 24, so a preamble cannot cut the answer.

Rescoring the three OLMo models with the new rule leaves their tables unchanged.

## Paraphrased-query variant (user request, 2026-12-12; built before any model output on it)

`build_para.py` writes `items_para.jsonl`: the same 375 items with every record, label and variant unchanged. Only the
question is reworded, so that it no longer repeats the queried record word for word. The verbatim repeat made the
original task a string lookup. The subject and object stay, because the question must still say which record it
means.

- Location / Time: "In which city / what year did the event involving {S}, {paraphrase of the fact}, take place?"
  (e.g. "Gordie Howe, a professional hockey player").
- Gender: "What gender is {S}, {paraphrase}?"
- Negation: "Which of these people has a birthplace other than {O}?" (and likewise for mother tongue, place of death
  and position).
- Logical: "Of the following three events, which one took place first? ... Event B came before Event A, and Event C
  came before Event B."

Scored with the same rules (`KO_SET=_para`).
