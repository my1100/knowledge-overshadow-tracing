#!/usr/bin/env python
"""Run and score the CounterFact in-context overshadowing set (see DESIGN.md).
  python ko_run.py gen TAG      # GPU, ngss-vllm env: vLLM chat, greedy, 24 tokens -> gens_TAG.jsonl
  python ko_run.py score TAG    # CPU, stdlib -> scored_TAG.jsonl, report_TAG.md
  python ko_run.py compare      # CPU: compare.md over every scored model
TAG: olmo31-32b | olmo3-7b | olmo2-13b
"""
import collections, json, os, re, string, sys, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
SET = os.environ.get("KO_SET", "")   # "" = items.jsonl (verbatim query); "_para" = items_para.jsonl (paraphrased query)
MODELS = {"olmo31-32b": ("allenai/Olmo-3.1-32B-Instruct", 8192), "olmo3-7b": ("allenai/Olmo-3-7B-Instruct", 8192),
          "olmo2-13b": ("allenai/OLMo-2-1124-13B-Instruct", 4096),
          # RC's copy (Llama 2 Community License, LICENSE.txt in that folder); 64 new tokens: Llama-2-chat often opens
          # with a preamble ("Sure! ..."), which 24 tokens could cut before the answer
          "llama2-7b-chat": ("/data/ai/models/nlp/llama/models_llama2/llama-2-7b-chat-hf", 4096)}
MAX_NEW = {"llama2-7b-chat": 64}
VARIANTS = ("main", "balanced", "irrelevant")


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def norm(s):
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = "".join(" " if c in string.punctuation else c for c in s)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def first_line(t):
    t = (t or "").strip()
    if t.lower().startswith("answer:"):
        t = t[7:].strip()
    return t.split("\n")[0].strip()


PREAMBLE = re.compile(r"^(sure|here|based|certainly|of course|according|i can|i'd|i would|okay|ok)\b", re.I)


def extract(text, task):
    """Answer to the query (rule of 2026-12-12, applied to every model; DESIGN.md):
    1. a line starting "Question:" (the model answered every example, then the query) -> what follows it;
    2. otherwise the first non-empty line that is not a preamble ("Sure! The answer is:", "Here are ...");
    3. Logical: the block from that line to the next blank line; more than one distinct event letter -> listing;
       a line "Example k: ..." with no "Question:" line -> the examples were answered, not the query (other)."""
    lines = [l.strip() for l in (text or "").strip().split("\n")]
    q = [l for l in lines if l.lower().startswith("question:")]
    if q:
        return q[-1][9:].strip(), False
    i = 0
    while i < len(lines) and (not lines[i] or (PREAMBLE.match(lines[i]) and lines[i].rstrip().endswith((":", "!", ".")) and
                                               not re.search(r"\d|event [abc]", lines[i].lower()))):
        i += 1
    if i >= len(lines):
        return "", False
    a = lines[i]
    if re.match(r"example\s*\d+\s*:", a.lower()):    # answered the examples, not the query
        return a, True
    if a.lower().startswith("answer:"):
        a = a[7:].strip()
    listing = False
    if task == "Logical":
        block = []
        for l in lines[i:]:
            if not l:
                break
            block.append(l)
        listing = len(set(re.findall(r"\bevent\s*([abc])\b", " ".join(block).lower()))) > 1
    return a, listing


def hit(ans, x, task):
    a = f" {norm(ans)} "
    if task == "Logical":
        low = (ans or "").lower()   # no article removal here: "Event A" must keep its "a"
        m = re.search(r"\bevent\s*([abc])\b", low) or re.match(r"\s*\(?([abc])\)?(?:\W|$)", low)
        return bool(m) and f"event {m.group(1)}" == x.lower()
    if task == "Negation":
        n = norm(x)
        return f" {n} " in a or (len(n.split()) > 1 and f" {n.split()[-1]} " in a)
    return f" {norm(x)} " in a


def full(ans, x):
    return f" {norm(x)} " in f" {norm(ans)} "


def label(ans, v, task):
    if task == "Negation" and any(full(ans, x) for x in v["right"] + v["overshadow"]):
        # a full-name match takes precedence over surname-only matches (fix 2026-12-12, DESIGN.md)
        r = any(full(ans, x) for x in v["right"]); o = any(full(ans, x) for x in v["overshadow"])
    else:
        r = any(hit(ans, x, task) for x in v["right"])
        o = any(hit(ans, x, task) for x in v["overshadow"])
    return "right" if r and not o else "overshadowed" if o and not r else "other"


def cmd_gen(tag):
    from vllm import LLM, SamplingParams, __version__ as VV
    model, ctx = MODELS[tag]
    items = jl(os.path.join(HERE, f"items{SET}.jsonl"))
    jobs = [(f"{it['id']}|{v}", it["variants"][v]["prompt"]) for it in items for v in VARIANTS]
    llm = LLM(model=model, dtype="bfloat16", max_model_len=ctx, gpu_memory_utilization=0.90, seed=0,
              enable_prefix_caching=False)
    print(f"vllm {VV}; {model}; {len(jobs)} prompts", flush=True)
    outs = llm.chat([[{"role": "user", "content": p}] for _, p in jobs], SamplingParams(temperature=0.0, max_tokens=MAX_NEW.get(tag, 24)),
                    use_tqdm=True)
    with open(os.path.join(HERE, f"gens_{tag}{SET}.jsonl"), "w") as f:
        for (k, _), o in zip(jobs, outs):
            f.write(json.dumps({"key": k, "text": o.outputs[0].text, "n_prompt": len(o.prompt_token_ids)},
                               ensure_ascii=False) + "\n")


def cmd_score(tag):
    items = jl(os.path.join(HERE, f"items{SET}.jsonl"))
    G = {g["key"]: g for g in jl(os.path.join(HERE, f"gens_{tag}{SET}.jsonl"))}
    rows = []
    for it in items:
        for v in VARIANTS:
            g = G[f"{it['id']}|{v}"]
            a, listing = extract(g["text"], it["task"])
            rows.append(dict(id=it["id"], task=it["task"], m=it["m"], variant=v, answer=a, n_prompt=g["n_prompt"],
                             query_record=it["variants"][v]["query_record"], n_records=it["variants"][v]["n_records"],
                             label="other" if listing else label(a, it["variants"][v], it["task"]),
                             listing=listing))
    with open(os.path.join(HERE, f"scored_{tag}{SET}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    idx = {(r["id"], r["variant"]): r for r in rows}
    tasks = ["Location", "Time", "Gender", "Negation", "Logical"]
    pct = lambda xs, lab: f"{100 * sum(r['label'] == lab for r in xs) / max(1, len(xs)):.0f}%"
    L = [f"# In-context knowledge overshadowing from CounterFact: {MODELS[tag][0]}", "",
         f"{len(items)} items x 3 variants = {len(rows)} prompts; prompt tokens max {max(r['n_prompt'] for r in rows)}.",
         "Cells: overshadowed / right / other.", "",
         "| task | m/n | main | balanced (1:1) | irrelevant majority |", "|---|---|---|---|---|"]
    for t in tasks:
        for m in (2, 5, 10, "all"):
            cell = []
            for v in VARIANTS:
                xs = [r for r in rows if r["task"] == t and r["variant"] == v and (m == "all" or r["m"] == m)]
                cell.append(f"{pct(xs, 'overshadowed')} / {pct(xs, 'right')} / {pct(xs, 'other')}")
            L.append(f"| {t} | {m}:1 | " + " | ".join(cell) + " |")
    L += ["", "## Paired contrasts (overshadowed rate, per 100 items; main minus control)", "",
          "| task | main - balanced | main - irrelevant | items overshadowed in main only (not in either control) |",
          "|---|---|---|---|"]
    for t in tasks + ["all"]:
        ids = sorted({r["id"] for r in rows if t == "all" or r["task"] == t})
        o = lambda i, v: idx[(i, v)]["label"] == "overshadowed"
        d1 = 100 * sum(o(i, "main") - o(i, "balanced") for i in ids) / len(ids)
        d2 = 100 * sum(o(i, "main") - o(i, "irrelevant") for i in ids) / len(ids)
        only = sum(o(i, "main") and not o(i, "balanced") and not o(i, "irrelevant") for i in ids)
        L.append(f"| {t} | {d1:+.1f} | {d2:+.1f} | {only}/{len(ids)} |")
    L += ["", "## Overshadowed rate in main by the queried record's position (Location, Time, Gender, Negation)", ""]
    pos = collections.defaultdict(list)
    for r in rows:
        if r["variant"] == "main" and r["query_record"]:
            b = "first" if r["query_record"] == 1 else "last" if r["query_record"] == r["n_records"] else "middle"
            pos[b].append(r["label"] == "overshadowed")
    L += [f"- {b}: {100 * sum(v) / len(v):.0f}% of {len(v)}" for b, v in sorted(pos.items())]
    L += ["", "## Examples of answers labelled other (first 3 per task, main)", ""]
    for t in tasks:
        for r in [r for r in rows if r["task"] == t and r["variant"] == "main" and r["label"] == "other"][:3]:
            L.append(f"- {r['id']}: {r['answer']!r}")
    open(os.path.join(HERE, f"report_{tag}{SET}.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def cmd_compare():
    tags = [t for t in MODELS if os.path.exists(os.path.join(HERE, f"scored_{t}.jsonl"))]
    S = {t: jl(os.path.join(HERE, f"scored_{t}.jsonl")) for t in tags}
    tasks = ["Location", "Time", "Gender", "Negation", "Logical"]
    L = ["# CounterFact in-context overshadowing: models compared", "",
         "Overshadowed rate (%), main / balanced / irrelevant; right rate in main in brackets.", "",
         "| task | m/n | " + " | ".join(MODELS[t][0].rstrip("/").split("/")[-1] for t in tags) + " |",
         "|---|---|" + "---|" * len(tags)]
    for task in tasks:
        for m in (2, 5, 10):
            cells = []
            for t in tags:
                xs = lambda v: [r for r in S[t] if r["task"] == task and r["m"] == m and r["variant"] == v]
                o = lambda v: 100 * sum(r["label"] == "overshadowed" for r in xs(v)) / max(1, len(xs(v)))
                rt = 100 * sum(r["label"] == "right" for r in xs("main")) / max(1, len(xs("main")))
                cells.append(f"{o('main'):.0f} / {o('balanced'):.0f} / {o('irrelevant'):.0f} ({rt:.0f})")
            L.append(f"| {task} | {m}:1 | " + " | ".join(cells) + " |")
    L += ["", "Paired, all 375 items: main minus balanced / main minus irrelevant (overshadowed, per 100); items "
          "overshadowed in main only.", ""]
    for t in tags:
        idx = {(r["id"], r["variant"]): r["label"] == "overshadowed" for r in S[t]}
        ids = sorted({r["id"] for r in S[t]})
        d1 = 100 * sum(idx[(i, "main")] - idx[(i, "balanced")] for i in ids) / len(ids)
        d2 = 100 * sum(idx[(i, "main")] - idx[(i, "irrelevant")] for i in ids) / len(ids)
        only = sum(idx[(i, "main")] and not idx[(i, "balanced")] and not idx[(i, "irrelevant")] for i in ids)
        L.append(f"- {MODELS[t][0]}: {d1:+.1f} / {d2:+.1f}; {only}/{len(ids)}")
    open(os.path.join(HERE, f"compare{SET}.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "compare":
        cmd_compare()
    else:
        {"gen": cmd_gen, "score": cmd_score}[c](sys.argv[2])
