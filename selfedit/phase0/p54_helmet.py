"""Direction 6 step 0: HELMET long-context RAG pilot for OLMo-3.1-32B-Instruct (PREREG_M3SQ.md "Direction 6").
Data: HELMET (Yen et al. 2025, MIT) KILT RAG files, NQ dev and PopQA, in /blue/.../helmet_src/data/kilt.

  build : python p54_helmet.py build   (CPU)  pilot items (parts 0-1 of 5), prompts at 8K (k50) and 32K (k220) + bare + gold-only
  gen   : python p54_helmet.py gen     (GPU, vLLM)  greedy answers of every prompt
  score : python p54_helmet.py score   (CPU)  categories, counts, decision rule -> out_helmet/report_pilot.md

Split (fixed before any generation): part = md5("helmet:" + dataset + ":" + question) % 5. Parts 0-1 = pilot / dev,
parts 2-4 reserved. One gold depth per question, chosen by md5 among HELMET's six depths.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODEL = "allenai/Olmo-3.1-32B-Instruct"
DATA = "/blue/schroedern/mariey.upenn/helmet_src/data/kilt"
OUT = "out_helmet"
FILES = {"nq": "nq-dev-multikilt_1000_{k}_dep6.jsonl", "popqa": "popqa_test_1000_{k}_dep6.jsonl"}
LENS = {"8k": "k50", "32k": "k220"}
HSET = os.environ.get("HSET", "dev")          # dev = pilot parts 0-1; test = parts 2-4 (Direction 7)
PILOT_PARTS = (0, 1) if HSET == "dev" else (2, 3, 4)
SUF = "" if HSET == "dev" else "_" + HSET
USER = ("Use the given documents to write a concise and short answer to the question. Write your answer in the following "
        "format:\nAnswer: [answer]\n\n{context}\n\nQuestion: {question}")
BARE = ("Write a concise and short answer to the question. Write your answer in the following format:\nAnswer: [answer]"
        "\n\nQuestion: {question}")
PSG = "Document (Title: {title}): {text}"


def h(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def read_jsonl(p):
    with open(p) as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def pid(c):
    return str(c.get("psg_id", c.get("id")))


def licensed(ds, r):
    """Gold units: NQ = the inserted gold passage (no retriever score) + any retrieved passage that is a KILT positive;
    PopQA = the one passage HELMET marks has_answer."""
    if ds == "nq":
        pos = {str(p["psg_id"]) for p in r["positive_ctxs"]}
        return [("score" not in c) or pid(c) in pos for c in r["ctxs"]]
    return [bool(c.get("has_answer")) for c in r["ctxs"]]


def answers_of(ds, r):
    if ds == "popqa":
        pa = r["possible_answers"]
        return json.loads(pa) if isinstance(pa, str) else pa
    return list(r["answers"])


def cmd_build(a):
    os.makedirs(OUT, exist_ok=True)
    items = []
    for ds, pat in FILES.items():
        for L, k in LENS.items():
            for r in read_jsonl(f"{DATA}/{pat.format(k=k)}"):
                q = r["question"]
                if h(f"helmet:{ds}:{q}") % 5 not in PILOT_PARTS:
                    continue
                # depth slot 0..5 (the last slot is 0.98 at k50 and 0.995 at k220); keep the slot chosen for the question
                if min(5, round(r["depth"] * 5)) != h(f"depth:{ds}:{q}") % 6:
                    continue
                lic = licensed(ds, r)
                items.append({"qid": f"{ds}:{h(ds + q) % 10**10}", "ds": ds, "len": L, "question": q,
                              "answers": answers_of(ds, r), "depth": r["depth"], "s_pop": r.get("s_pop"),
                              "units": [{"title": c["title"], "text": c["text"], "lic": l} for c, l in zip(r["ctxs"], lic)]})
    # one row per (question, length); drop duplicate questions inside a file
    seen, out = set(), []
    for it in items:
        key = (it["qid"], it["len"])
        if key not in seen:
            seen.add(key)
            out.append(it)
    with open(f"{OUT}/items{SUF}.jsonl", "w") as f:
        for it in out:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    c = Counter((it["ds"], it["len"]) for it in out)
    print("items", dict(c), "| licensed units per item", Counter(sum(u["lic"] for u in it["units"]) for it in out).most_common(6))


def prompts(it):
    ctx = "\n\n".join(PSG.format(**u) for u in it["units"])
    gold = "\n\n".join(PSG.format(**u) for u in it["units"] if u["lic"])
    return {"ctx": USER.format(context=ctx, question=it["question"]),
            "gold": USER.format(context=gold, question=it["question"])}


def cmd_gen(a):
    from vllm import LLM, SamplingParams, __version__ as VV
    items = list(read_jsonl(f"{OUT}/items{SUF}.jsonl"))
    jobs = []                                    # (key, prompt)
    bare_done = set()
    for it in items:
        p = prompts(it)
        jobs.append((f"{it['qid']}|{it['len']}|ctx", p["ctx"]))
        if it["len"] == "8k":
            jobs.append((f"{it['qid']}|gold", p["gold"]))
        if it["qid"] not in bare_done:
            bare_done.add(it["qid"])
            jobs.append((f"{it['qid']}|bare", BARE.format(question=it["question"])))
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=65536, gpu_memory_utilization=0.90, seed=0,
              enable_prefix_caching=False)
    print(f"vllm {VV}; {len(jobs)} prompts", flush=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=20)
    outs = llm.chat([[{"role": "user", "content": p}] for _, p in jobs], sp, use_tqdm=True)
    with open(f"{OUT}/gens{SUF}.jsonl", "w") as f:
        for (k, _), o in zip(jobs, outs):
            f.write(json.dumps({"key": k, "text": o.outputs[0].text, "n_prompt": len(o.prompt_token_ids)},
                               ensure_ascii=False) + "\n")
    print("done", flush=True)


def parse(t):
    from common import first_line
    t = t.strip()
    if t.lower().startswith("answer:"):
        t = t[7:].strip()
    return first_line(t)


def cmd_score(a):
    from common import alias_match, is_non_answer, normalize
    items = list(read_jsonl(f"{OUT}/items{SUF}.jsonl"))
    G = {g["key"]: g for g in read_jsonl(f"{OUT}/gens{SUF}.jsonl")}
    P = print
    P("# Direction 6 step 0: HELMET RAG pilot (OLMo-3.1-32B-Instruct, greedy, 0-shot, chat template)\n")
    nq = sorted({it["qid"] for it in items})
    P(f"- pilot questions: {len(nq)} (" + ", ".join(f"{d} {len({i['qid'] for i in items if i['ds'] == d})}" for d in FILES) + ")")
    for L in LENS:
        n = [G[f"{it['qid']}|{L}|ctx"]["n_prompt"] for it in items if it["len"] == L]
        P(f"- {L} prompt tokens (OLMo): median {sorted(n)[len(n)//2]}, max {max(n)}")
    rows = []
    for it in items:
        bare = parse(G[f"{it['qid']}|bare"]["text"])
        ctx = parse(G[f"{it['qid']}|{it['len']}|ctx"]["text"])
        gold = parse(G[f"{it['qid']}|gold"]["text"]) if f"{it['qid']}|gold" in G else None
        A = it["answers"]
        br, cr = alias_match(bare, A), alias_match(ctx, A)
        gr = alias_match(gold, A) if gold is not None else None
        na = normalize(ctx)
        in_dist = bool(na) and any(f" {na} " in f" {normalize(u['title'] + ' ' + u['text'])} " for u in it["units"] if not u["lic"])
        in_gold = bool(na) and any(f" {na} " in f" {normalize(u['title'] + ' ' + u['text'])} " for u in it["units"] if u["lic"])
        wrong = not cr and not is_non_answer(ctx)
        if br and not cr:
            cat = "borrowed" if wrong and in_dist and not in_gold else "known, lost (other)"
        elif not br and cr:
            cat = "needs context"
        elif br and cr:
            cat = "right both"
        else:
            cat = "wrong both"
        rows.append({**{k: it[k] for k in ("qid", "ds", "len", "question", "answers", "depth", "s_pop")},
                     "bare": bare, "ctx": ctx, "gold": gold, "bare_right": br, "ctx_right": cr, "gold_right": gr,
                     "in_dist": in_dist, "in_gold": in_gold, "cat": cat})
    with open(f"{OUT}/scored{SUF}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    P("\n## Accuracy (alias containment)\n")
    P("| dataset | bare | gold only | 8K context | 32K context |\n|---|---|---|---|---|")
    for d in list(FILES) + ["all"]:
        R = [r for r in rows if d == "all" or r["ds"] == d]
        r8 = [r for r in R if r["len"] == "8k"]
        r32 = [r for r in R if r["len"] == "32k"]
        pct = lambda xs, k: f"{sum(x[k] for x in xs)}/{len(xs)} ({100*sum(x[k] for x in xs)/max(1,len(xs)):.1f}%)"
        P(f"| {d} | {pct(r8, 'bare_right')} | {pct(r8, 'gold_right')} | {pct(r8, 'ctx_right')} | {pct(r32, 'ctx_right')} |")
    P("\n## Categories (per question and length)\n")
    cats = ["borrowed", "known, lost (other)", "needs context", "right both", "wrong both"]
    P("| dataset | length | n | " + " | ".join(cats) + " |\n|---|---|---|" + "---|" * len(cats))
    res = {}
    for d in list(FILES) + ["all"]:
        for L in LENS:
            R = [r for r in rows if (d == "all" or r["ds"] == d) and r["len"] == L]
            c = Counter(r["cat"] for r in R)
            res[(d, L)] = (c, len(R))
            P(f"| {d} | {L} | {len(R)} | " + " | ".join(f"{c[k]} ({100*c[k]/max(1,len(R)):.1f}%)" for k in cats) + " |")
    P("\n## Decision rule (pre-registered)\n")
    best = None
    for L in LENS:
        c, n = res[("all", L)]
        b, nc = c["borrowed"] / n, c["needs context"] / n
        v = "GO" if b >= 0.08 and nc >= 0.08 else "THIN" if b >= 0.03 else "NO-GO"
        P(f"- {L}: borrowed {100*b:.1f}%, needs context {100*nc:.1f}% -> **{v}**")
        best = v if best is None or ["NO-GO", "THIN", "GO"].index(v) > ["NO-GO", "THIN", "GO"].index(best) else best
    P(f"\n**Pilot verdict: {best}**")
    P("\n## Borrowed examples (first 30, for inspection)\n")
    P("| ds | len | question | gold | bare | with context |\n|---|---|---|---|---|---|")
    for r in [r for r in rows if r["cat"] == "borrowed"][:30]:
        P(f"| {r['ds']} | {r['len']} | {r['question']} | {r['answers'][0]} | {r['bare']} | {r['ctx']} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "gen", "score"])
    a = ap.parse_args()
    {"build": cmd_build, "gen": cmd_gen, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
