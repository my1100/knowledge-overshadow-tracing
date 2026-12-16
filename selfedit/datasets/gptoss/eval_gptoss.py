#!/usr/bin/env python
"""gpt-oss-120b on the `borrowed` and `shared` subsets (their stored answers are OLMo-3.1-32B-Instruct's).

  python eval_gptoss.py gen      # GPU, vLLM (ngss-vllm env): writes gens.jsonl (resumes)
  python eval_gptoss.py score    # CPU, stdlib: writes report.md and per-item scored files

Prompts are the ones the subsets were built with (phase0/p54_helmet.py, p50_d3pilot.py), wrapped in the gpt-oss
harmony template with reasoning effort low and the system date fixed at 2026-12-10 (as in musique_edit); greedy,
at most 2,048 new tokens; the answer is the `final` channel.
  borrowed: bare question, full context, gold passages only; the first line after "Answer:" is scored.
  shared  : the subject's question and the dominant entity's question.
Scoring: alias containment after NFKC + lower case + punctuation to space + articles removed (gpt-oss writes U+202F
and U+2011, which the subsets' own normaliser does not handle).
"""
import json, os, re, string, sys, time, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.dirname(HERE)
MODEL = "openai/gpt-oss-120b"
USER = ("Use the given documents to write a concise and short answer to the question. Write your answer in the following "
        "format:\nAnswer: [answer]\n\n{context}\n\nQuestion: {question}")
BARE = ("Write a concise and short answer to the question. Write your answer in the following format:\nAnswer: [answer]"
        "\n\nQuestion: {question}")
PSG = "Document (Title: {title}): {text}"
EQ = "{question}\n\nAnswer with only the answer, no explanation."
FINAL = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", re.S)
DASH = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
NON = re.compile(r"^(no|yes|none|unknown|n a|not sure|i don t know|i do not know|sorry|i m sorry|i cannot|i can t|"
                 r"i am not|there is no|it is not)\b")


def norm(s):
    s = unicodedata.normalize("NFKC", s).translate(DASH).lower()
    s = "".join(" " if c in string.punctuation else c for c in s)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def match(gen, aliases):
    g = f" {norm(gen or '')} "
    return any(norm(a) and f" {norm(a)} " in g for a in aliases)


def first_line(t):
    t = (t or "").strip()
    if t.lower().startswith("answer:"):
        t = t[7:].strip()
    return t.split("\n")[0].strip() if t else t


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def prompts():
    out = []
    for it in jl(os.path.join(DS, "borrowed", "borrowed.jsonl")):
        ctx = "\n\n".join(PSG.format(title=p["title"], text=p["text"]) for p in it["passages"])
        gold = "\n\n".join(PSG.format(title=p["title"], text=p["text"]) for p in it["passages"] if p["lic"])
        out += [(f"borrowed|{it['id']}|bare", BARE.format(question=it["question"])),
                (f"borrowed|{it['id']}|context", USER.format(context=ctx, question=it["question"])),
                (f"borrowed|{it['id']}|gold_only", USER.format(context=gold, question=it["question"]))]
    for it in jl(os.path.join(DS, "shared", "shared.jsonl")):
        out += [(f"shared|{it['id']}|subject", EQ.format(question=it["question"])),
                (f"shared|{it['id']}|dominant", EQ.format(question=it["dominant_question"]))]
    return out


def cmd_gen():
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    path = os.path.join(HERE, "gens.jsonl")
    done = {r["key"] for r in jl(path)} if os.path.exists(path) else set()
    todo = [(k, p) for k, p in prompts() if k not in done]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(MODEL)
    # transformers 5.22 rejects a strftime_now override: render, then pin the system date line (as in musique_edit)
    texts = [re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2026-12-10",
                    tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                            tokenize=False, reasoning_effort="low")) for _, p in todo]
    assert all("Current date: 2026-12-10" in t and "Reasoning: low" in t for t in texts)
    ids = [tok(t, add_special_tokens=False).input_ids for t in texts]
    print("prompt tokens max", max(map(len, ids)), flush=True)
    llm = LLM(model=MODEL, max_model_len=40960, gpu_memory_utilization=0.90, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=2048, skip_special_tokens=False)
    t0 = time.time()
    outs = llm.generate([{"prompt_token_ids": x} for x in ids], sp, use_tqdm=True)
    print(f"{len(outs)} generations in {time.time() - t0:.0f}s", flush=True)
    with open(path, "a") as f:
        for (k, _), x, o in zip(todo, ids, outs):
            c = o.outputs[0]
            raw = tok.decode(c.token_ids, skip_special_tokens=False)
            m = FINAL.search(raw)
            f.write(json.dumps({"key": k, "prompt_tokens": len(x), "gen_tokens": len(c.token_ids),
                                "finish": c.finish_reason, "final": m.group(1).strip() if m else None, "raw": raw}) + "\n")


def cmd_score():
    G = {r["key"]: r for r in jl(os.path.join(HERE, "gens.jsonl"))}
    B = jl(os.path.join(DS, "borrowed", "borrowed.jsonl"))
    S = jl(os.path.join(DS, "shared", "shared.jsonl"))
    rows_b, rows_s = [], []
    for it in B:
        g = {c: G.get(f"borrowed|{it['id']}|{c}") for c in ("bare", "context", "gold_only")}
        if any(v is None for v in g.values()):
            continue
        ans = {c: first_line(v["final"]) if v["final"] is not None else None for c, v in g.items()}
        ok = {c: ans[c] is not None and match(ans[c], it["gold_answers"]) for c in ans}
        dis = [p for p in it["passages"] if not p["lic"]]
        a = norm(ans["context"] or "")
        borrowed = (not ok["context"]) and bool(a) and not NON.match(a) and \
            any(f" {a} " in f" {norm(p['title'] + ' ' + p['text'])} " for p in dis) and \
            not any(f" {a} " in f" {norm(p['title'] + ' ' + p['text'])} " for p in it["passages"] if p["lic"])
        rows_b.append(dict(id=it["id"], review=it["review"], question=it["question"], gold=it["gold_answers"][0],
                           olmo_context=it["answer_context"], gptoss=ans, right=ok, gptoss_borrows=borrowed))
    for it in S:
        g = {c: G.get(f"shared|{it['id']}|{c}") for c in ("subject", "dominant")}
        if any(v is None for v in g.values()):
            continue
        a, d = g["subject"]["final"], g["dominant"]["final"]
        rows_s.append(dict(id=it["id"], set=it["set"], known=it["subject_known"], question=it["question"],
                           gold=it["gold"], olmo=it["answer"], gptoss=a, gptoss_dominant=d,
                           right=a is not None and match(a, it["gold_aliases"]),
                           gives_dominant=a is not None and match(a, it["dominant_aliases"]) and not match(a, it["gold_aliases"]),
                           dominant_right=d is not None and match(d, it["dominant_aliases"])))
    for name, rows in (("borrowed", rows_b), ("shared", rows_s)):
        with open(os.path.join(HERE, f"{name}_gptoss.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    L = ["# gpt-oss-120b on `borrowed` and `shared`", "",
         f"Generations: {len(G)}; no final answer: {sum(v['final'] is None for v in G.values())}.", "",
         "## borrowed (27 items; OLMo was right bare and wrong with context on every item by construction)", "",
         "| review | items | right, bare | right, full context | right, gold passages only | gpt-oss borrows from a distractor |",
         "|---|---|---|---|---|---|"]
    for rv in ("clear", "doubtful", "artefact", "all"):
        xs = [r for r in rows_b if rv == "all" or r["review"] == rv]
        if xs:
            L.append(f"| {rv} | {len(xs)} | {sum(r['right']['bare'] for r in xs)} | {sum(r['right']['context'] for r in xs)} | "
                     f"{sum(r['right']['gold_only'] for r in xs)} | {sum(r['gptoss_borrows'] for r in xs)} |")
    L += ["", "## shared (239 items; OLMo gave the dominant entity's answer on every item by construction)", "",
          "| subset | items | right | gives the dominant entity's answer | dominant question right |", "|---|---|---|---|---|"]
    for nm, f in (("known subject", lambda r: r["known"]), ("unknown subject", lambda r: not r["known"]),
                  ("set A", lambda r: r["set"] == "A"), ("set B", lambda r: r["set"] == "B"), ("all", lambda r: True)):
        xs = [r for r in rows_s if f(r)]
        if xs:
            L.append(f"| {nm} | {len(xs)} | {sum(r['right'] for r in xs)} | {sum(r['gives_dominant'] for r in xs)} | "
                     f"{sum(r['dominant_right'] for r in xs)} |")
    L += ["", "## borrowed, per item (context answers)", ""]
    for r in rows_b:
        L.append(f"- [{r['review']}] {r['question']} | gold {r['gold']!r} | OLMo {r['olmo_context']!r} | gpt-oss "
                 f"{r['gptoss']['context']!r} ({'right' if r['right']['context'] else 'wrong'})")
    open(os.path.join(HERE, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"gen": cmd_gen, "score": cmd_score}[sys.argv[1]]()
