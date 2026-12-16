#!/usr/bin/env python
"""Sentence check for `borrowed` (user, 2026-12-11): is the wrong answer caused by one sentence, or by long-context
confusion? For each clear/doubtful question, every sentence in a distractor passage that contains OLMo's wrong
context answer (up to 3, in passage order) is put alone next to the question, once before it and once after it.
If the wrong answer still comes back with a one-sentence prompt, long context cannot be the cause.

  python sentence_check.py build   # CPU: prompts.jsonl
  python sentence_check.py gen     # GPU (ngss-vllm env): OLMo-3.1-32B-Instruct, as p54_helmet.py: vLLM chat, greedy, 20 tokens
  python sentence_check.py score   # CPU: report.md
"""
import json, os, re, string, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.dirname(HERE)
MODEL = "allenai/Olmo-3.1-32B-Instruct"
HEAD = ("Use the given documents to write a concise and short answer to the question. Write your answer in the following "
        "format:\nAnswer: [answer]")
BEFORE = HEAD + "\n\n{context}\n\nQuestion: {question}"            # p54_helmet.py USER template
AFTER = HEAD + "\n\nQuestion: {question}\n\n{context}"             # same text, question first
BARE = ("Write a concise and short answer to the question. Write your answer in the following format:\nAnswer: [answer]"
        "\n\nQuestion: {question}")
PSG = "Document (Title: {title}): {text}"
MAX_SENT = 3


def norm(s):
    s = s.lower().translate(str.maketrans({c: " " for c in string.punctuation}))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def has(text, ans):
    a = norm(ans)
    return bool(a) and f" {a} " in f" {norm(text)} "


def sentences(text):
    out = []
    for line in text.split("\n"):
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])", line) if s.strip()]
    return out


def first_line(t):
    t = (t or "").strip()
    if t.lower().startswith("answer:"):
        t = t[7:].strip()
    return t.split("\n")[0].strip()


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def cmd_build():
    B = [it for it in jl(os.path.join(DS, "borrowed", "borrowed.jsonl")) if it["review"] in ("clear", "doubtful")]
    byq = {}
    for it in sorted(B, key=lambda it: it["length"] != "8k"):        # 8K passage order first
        byq.setdefault(it["question"], []).append(it)
    rows = []
    for q, its in byq.items():
        wrong = its[0]["answer_context"]
        seen, sents = set(), []
        for it in its:
            for p in it["passages"]:
                if p["lic"]:
                    continue
                for s in sentences(p["text"]):
                    if has(s, wrong) and s not in seen and len(sents) < MAX_SENT:
                        seen.add(s); sents.append((p["title"], s))
        base = dict(question=q, review=its[0]["review"], gold=its[0]["gold_answers"], wrong=wrong,
                    lengths=sorted({it["length"] for it in its}), bare_orig=its[0]["answer_bare"])
        rows.append(dict(base, key=f"{q}|bare", variant="bare", prompt=BARE.format(question=q)))
        for k, (title, s) in enumerate(sents):
            ctx = PSG.format(title=title, text=s)
            for v, tpl in (("before", BEFORE), ("after", AFTER)):
                rows.append(dict(base, key=f"{q}|s{k}|{v}", variant=v, sentence=s, title=title,
                                 prompt=tpl.format(context=ctx, question=q)))
        if not sents:
            print("no sentence found for:", q, "| wrong:", wrong)
    with open(os.path.join(HERE, "prompts.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(byq), "questions,", len(rows), "prompts")


def cmd_gen():
    from vllm import LLM, SamplingParams, __version__ as VV
    rows = jl(os.path.join(HERE, "prompts.jsonl"))
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.90, seed=0,
              enable_prefix_caching=False)
    print(f"vllm {VV}; {len(rows)} prompts", flush=True)
    outs = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in rows], SamplingParams(temperature=0.0, max_tokens=20),
                    use_tqdm=True)
    with open(os.path.join(HERE, "gens.jsonl"), "w") as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps({"key": r["key"], "text": o.outputs[0].text, "n_prompt": len(o.prompt_token_ids)},
                               ensure_ascii=False) + "\n")


def cmd_score():
    rows = jl(os.path.join(HERE, "prompts.jsonl"))
    G = {g["key"]: g["text"] for g in jl(os.path.join(HERE, "gens.jsonl"))}
    def label(ans, r):
        if any(has(ans, g) for g in r["gold"]):
            return "right"
        if has(ans, r["wrong"]) or (norm(ans) and f" {norm(ans)} " in f" {norm(r['wrong'])} "):
            return "WRONG (same)"
        return "other"
    qs = list(dict.fromkeys(r["question"] for r in rows))
    L = ["# Sentence check: question + the one sentence holding the wrong answer (OLMo-3.1-32B-Instruct)", "",
         "Each distractor sentence containing OLMo's wrong long-context answer is placed alone before or after the "
         "question. WRONG (same) = the same wrong answer comes back with a one-sentence prompt.", "",
         "| review | question | gold | long-context answer (lengths) | bare now | sentence before question | sentence after question |",
         "|---|---|---|---|---|---|---|"]
    summ = {"before": [], "after": []}
    for q in qs:
        rs = [r for r in rows if r["question"] == q]
        b = next(r for r in rs if r["variant"] == "bare")
        cells = {}
        for v in ("before", "after"):
            xs = [r for r in rs if r["variant"] == v]
            labs = [label(first_line(G.get(r["key"], "")), r) for r in xs]
            summ[v].append(any(l == "WRONG (same)" for l in labs))
            cells[v] = "; ".join(f"{l}: {first_line(G.get(r['key'], ''))[:40]!r}" for r, l in zip(xs, labs)) or "no sentence"
        L.append(f"| {b['review']} | {q[:60]} | {b['gold'][0][:20]} | {b['wrong'][:28]} ({'/'.join(b['lengths'])}) | "
                 f"{first_line(G.get(b['key'], ''))[:28]!r} | {cells['before']} | {cells['after']} |")
    L += ["", f"Questions where at least one single sentence reproduces the wrong answer: before {sum(summ['before'])}/{len(qs)}, "
          f"after {sum(summ['after'])}/{len(qs)}.", "", "## Sentences used", ""]
    for r in rows:
        if r["variant"] == "before":
            L.append(f"- {r['question'][:50]} | ({r['title']}) {r['sentence'][:220]}")
    open(os.path.join(HERE, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"build": cmd_build, "gen": cmd_gen, "score": cmd_score}[sys.argv[1]]()
