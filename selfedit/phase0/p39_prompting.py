"""Cheap prompting baselines on OLMo-3.1-32B (PREREG_M3SQ.md "Cheap prompting baselines: instruction, question order,
reasoning", 2026-12-04): ideas 30-32 of the 2026-12-04 idea review, on the 2061 dev prompts of out_olmo32_dev.

  build  : python p39_prompting.py build    (CPU, no model, seconds)   -> out_prompting/prompts.jsonl
  run    : python p39_prompting.py run      (one GPU, vLLM env)        -> out_prompting/gen.jsonl  (resumable)
  report : python p39_prompting.py report   (CPU, selfedit env)        -> stdout (out_prompting/report.md)
"""
import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

MODEL = "allenai/Olmo-3.1-32B-Instruct"
SRC = "out_olmo32_dev"
OUT = "out_prompting"
INSTR = "Answer with only the answer, no explanation."
NOTE = ("The message may mention entities other than the one the question asks about. Use what the message says only "
        "if it is about the entity the question asks about; otherwise answer from your own knowledge of that entity.")
ONESENT = ('First write one sentence of reasoning. Then, on a new line, write "Answer:" followed by only the answer.')
COT = ('Think step by step. Then, on a final line, write "Answer:" followed by only the answer.')
SHORT, ONE, LONG = 16, 128, 1024
PRIMARY = ["instr", "qfirst", "qrepeat", "onesent", "cot"]
ARMS = ["draft"] + PRIMARY + ["instr_cot"]
REASON = {"onesent", "cot", "instr_cot"}
# words before a period that do not end a sentence: titles, common abbreviations; single capitals are initials
ABBR = {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "mt", "ft", "vs", "no", "co", "inc", "ltd", "prof", "gen", "col",
        "lt", "sgt", "capt", "rev", "hon", "u.s", "u.k", "d.c", "e.g", "i.e", "etc", "vol", "pt", "ave", "blvd"}


def split_question(u):
    """(context, question sentence), gold-free: the last sentence of the user message."""
    end = u.rstrip()
    stop = end.rfind("?", 0, len(end) - 1) if end.endswith("?") else -1
    cut = None
    for m in re.finditer(r"[.!?]\s+", end):
        if m.end() >= len(end) or m.start() <= stop:
            continue
        w = re.findall(r"[\w.]+$", end[: m.start()])
        w = w[0].lower() if w else ""
        if w in ABBR or re.fullmatch(r"[a-z]", w) or re.fullmatch(r"(?:[a-z]\.)+[a-z]", w):
            continue
        cut = m
    if cut is None:
        return "", end
    return end[: cut.start() + 1].strip(), end[cut.end():].strip()


def arm_content(arm, u):
    ctx, q = split_question(u)
    if arm == "draft":
        return f"{u}\n\n{INSTR}"
    if arm == "instr":
        return f"{u}\n\n{NOTE}\n\n{INSTR}"
    if arm == "qfirst":
        return f"{q} {ctx}\n\n{INSTR}" if ctx else f"{u}\n\n{INSTR}"
    if arm == "qrepeat":
        return f"{u}\n\nThe question again: {q}\n\n{INSTR}"
    if arm == "onesent":
        return f"{u}\n\n{ONESENT}"
    if arm == "cot":
        return f"{u}\n\n{COT}"
    if arm == "instr_cot":
        return f"{u}\n\n{NOTE}\n\n{COT}"
    raise ValueError(arm)


def read_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def cmd_build(a):
    items = read_jsonl(f"{SRC}/items.jsonl")
    rows, seen = [], set()
    for it in items:
        for arm in ARMS:
            mt = LONG if arm in ("cot", "instr_cot") else ONE if arm == "onesent" else SHORT
            rows.append({"qid": it["qid"], "arm": arm, "content": arm_content(arm, it["user"]), "max_tokens": mt})
        q = it["question"]
        if q not in seen:
            seen.add(q)
            rows.append({"qid": "bare:" + q, "arm": "bare", "content": f"{q}\n\n{INSTR}", "max_tokens": SHORT})
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/prompts.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # split check (reads the gold question only here, never in an arm)
    n = Counter()
    bad = []
    for it in items:
        ctx, q = split_question(it["user"])
        fam = "in-question" if it["family"] == "inq_clause" else "with context"
        n[fam, "total"] += 1
        n[fam, "has ctx"] += bool(ctx)
        if fam == "with context":
            okq = q == it["question"]
            n[fam, "q equals PopQA question"] += okq
            if not okq and len(bad) < 12:
                bad.append((it["user"], q))
    print(f"{len(rows)} prompts -> {OUT}/prompts.jsonl; per arm {dict(Counter(r['arm'] for r in rows))}")
    for k in sorted(n):
        print(f"  {k}: {n[k]}")
    for u, q in bad:
        print(f"  split differs: {u!r} -> {q!r}")
    r0 = random.Random(0).sample(items, 2)
    for it in r0:
        for arm in ("qfirst", "qrepeat", "instr"):
            print(f"\n--- {arm}:\n{arm_content(arm, it['user'])}")


def cmd_run(a):
    from vllm import LLM, SamplingParams, __version__ as VV
    rows = read_jsonl(a.prompts)[: a.limit or None]
    done = set()
    if os.path.exists(a.out):
        done = {(r["qid"], r["arm"]) for r in read_jsonl(a.out)}
    todo = [r for r in rows if (r["qid"], r["arm"]) not in done]
    print(f"[prompting] {len(rows)} prompts, {len(todo)} to do; vllm {VV}", flush=True)
    if not todo:
        return
    t0 = time.time()
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.90, seed=0)
    print(f"[prompting] model loaded in {time.time() - t0:.0f}s", flush=True)
    by = defaultdict(list)
    for r in todo:
        by[r["arm"]].append(r)
    with open(a.out, "a") as f:
        for arm in ["bare"] + ARMS:
            rs = by.get(arm, [])
            if not rs:
                continue
            t1 = time.time()
            sp = SamplingParams(temperature=0.0, max_tokens=rs[0]["max_tokens"])
            outs = llm.chat([[{"role": "user", "content": r["content"]}] for r in rs], sp, use_tqdm=False)
            for r, o in zip(rs, outs):
                c = o.outputs[0]
                f.write(json.dumps({"qid": r["qid"], "arm": arm, "text": c.text, "n_tok": len(c.token_ids),
                                    "finish": c.finish_reason, "n_prompt_tok": len(o.prompt_token_ids)},
                                   ensure_ascii=False) + "\n")
            f.flush()
            ntok = sum(len(o.outputs[0].token_ids) for o in outs)
            print(f"  {arm}: {len(rs)} prompts, {ntok} tokens, {time.time() - t1:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------------------ report
def parse(arm, text):
    """(answer, parsed): short arms keep the first line; reasoning arms the text after the last 'Answer:'."""
    from common import first_line
    if arm not in REASON:
        return first_line(text), True
    ms = list(re.finditer(r"answer\s*[:：]\s*", text, flags=re.I))
    if ms:
        ans = first_line(text[ms[-1].end():])
        ok = True
    else:
        lines = [l for l in text.strip().split("\n") if l.strip()]
        ans, ok = (lines[-1].strip() if lines else ""), False
    ans = re.sub(r"[*_`]+", "", ans).strip().rstrip(".").strip()
    return ans, ok


def wilson(k, n, z=1.96):
    if not n:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)


def cmd_report(a):
    sys.path.insert(0, ".")
    sys.path.insert(0, "posthoc")
    from common import alias_match, is_non_answer, normalize
    from m4fix import rule
    ok = lambda t, al: bool(t) and alias_match(t, al)
    I = {x["qid"]: x for x in read_jsonl(f"{SRC}/items.jsonl")}
    G = defaultdict(dict)
    for g in read_jsonl(f"{OUT}/gen.jsonl"):
        G[g["qid"]][g["arm"]] = g
    rec = {}
    for pat in ("results", "baseline"):
        import glob
        for fn in sorted(glob.glob(f"{SRC}/{pat}.jsonl.shard*")):
            for l in open(fn):
                x = json.loads(l)
                rec.setdefault(x["qid"], {}).update({pat: x})
    rows = []
    for q, it in I.items():
        g = G.get(q, {})
        if any(arm not in g for arm in ARMS) or "bare:" + it["question"] not in G:
            continue
        r = {"qid": q, "it": it, "al": it["aliases"], "pal": it.get("p_aliases") or []}
        r["ans"], r["parsed"], r["ntok"], r["trunc"] = {}, {}, {}, {}
        for arm in ARMS:
            r["ans"][arm], r["parsed"][arm] = parse(arm, g[arm]["text"])
            r["ntok"][arm], r["trunc"][arm] = g[arm]["n_tok"], g[arm]["finish"] == "length"
        r["raw"] = {arm: g[arm]["text"] for arm in REASON}
        bare = parse("bare", G["bare:" + it["question"]]["bare"]["text"])[0]
        d = r["ans"]["draft"]
        r["known"] = ok(bare, r["al"])
        r["c0"] = ok(d, r["al"])
        borrow = (lambda t, pal=r["pal"], al=r["al"]:  # bind this row's aliases (r is reassigned by the loop)
                  bool(t) and alias_match(t, pal) and not ok(t, al) and not is_non_answer(t))
        r["borrow"] = borrow
        if it["kind"] == "context":
            r["cat"] = "implied" if it["cond"] == "I" else f"stated {it['cond']}"
        elif it["family"] == "MIXED_DEV":
            r["cat"] = "mixed right" if r["c0"] else "mixed overshadowed" if borrow(d) else "mixed other wrong"
        else:
            r["cat"] = ("unknown target" if not r["known"] else "overshadowed" if borrow(d) else
                        "right" if r["c0"] else "other wrong")
        rr = rec.get(q, {})
        r["rec_draft"] = rr.get("results", {}).get("orig")
        if "results" in rr and "baseline" in rr:
            R = rr["results"]
            R["user"] = it["user"]
            r["ref"] = {"M3-SQ-W": R["M3W"], "rewrite": rr["baseline"]["baseline"],
                        "M4-fixed": rr["baseline"]["baseline"] if rule(R, it["user"], "AB") else R["orig"]}
        rows.append(r)
    P = print
    n_all = len(I)
    same = sum(normalize(r["ans"]["draft"]) == normalize(r["rec_draft"] or "") for r in rows if r["rec_draft"] is not None)
    nrec = sum(r["rec_draft"] is not None for r in rows)
    P("# Cheap prompting baselines on OLMo-3.1-32B-Instruct (dev, exploratory)\n")
    P(f"- {len(rows)} of {n_all} prompts complete; categories (this run's draft and bare answers): "
      f"{dict(Counter(r['cat'] for r in rows))}")
    P(f"- check: vLLM draft equals the recorded HF draft on {same}/{nrec} ({100 * same / max(1, nrec):.1f}%; needs >= 97%)")
    arms = ARMS[1:]
    cats = lambda c: [r for r in rows if r["cat"] == c]
    right_of = lambda c: [r for r in cats(c) if r["c0"]]
    fx = lambda r, arm: ok(r["ans"][arm], r["al"])
    bk = lambda r, arm: not ok(r["ans"][arm], r["al"])
    ov, mov = cats("overshadowed"), cats("mixed overshadowed")
    table = [("overshadowed: fixed", ov, fx), ("overshadowed: still the partner's answer", ov,
                                               lambda r, arm: r["borrow"](r["ans"][arm])),
             ("right: broken", right_of("right"), bk), ("stated B: broken", right_of("stated B"), bk),
             ("stated E: broken", right_of("stated E"), bk), ("implied: broken", right_of("implied"), bk),
             ("mixed right: broken", cats("mixed right"), bk), ("mixed overshadowed: fixed", mov, fx),
             ("other wrong, known: fixed", cats("other wrong"), fx),
             ("unknown target: answer changed", cats("unknown target"),
              lambda r, arm: normalize(r["ans"][arm]) != normalize(r["ans"]["draft"])),
             ("new borrowing (draft not the partner's answer)", [r for r in rows if not r["borrow"](r["ans"]["draft"])
                                                                and r["pal"]],
              lambda r, arm: r["borrow"](r["ans"][arm])),
             ("non-answer", rows, lambda r, arm: is_non_answer(r["ans"][arm]) and not ok(r["ans"][arm], r["al"]))]
    P("\n## Results per arm (counts; rates with Wilson 95% CI in the next table)\n")
    P("| row | n | " + " | ".join(arms) + " |\n|" + "---|" * (len(arms) + 2))
    res = {}
    for lab, xs, f in table:
        res[lab] = {arm: sum(f(r, arm) for r in xs) for arm in arms}, len(xs)
        P(f"| {lab} | {len(xs)} | " + " | ".join(str(res[lab][0][arm]) for arm in arms) + " |")
    P("\n| rate, % (95% CI) | " + " | ".join(arms) + " |\n|" + "---|" * (len(arms) + 1))
    for lab in ("overshadowed: fixed", "overshadowed: still the partner's answer", "right: broken", "stated B: broken",
                "stated E: broken", "implied: broken", "mixed right: broken"):
        c, n = res[lab]
        cell = lambda k: f"{100 * k / n:.1f} ({100 * wilson(k, n)[0]:.1f}-{100 * wilson(k, n)[1]:.1f})" if n else "-"
        P(f"| {lab} | " + " | ".join(cell(c[arm]) for arm in arms) + " |")
    # net per 100 known-target distractor pairs, cluster bootstrap over targets
    kn = [r for r in rows if r["cat"] in ("overshadowed", "right", "other wrong")]
    rng = random.Random(20261204)
    byt = defaultdict(list)
    for r in kn:
        byt[r["it"]["target"]].append(r)
    tg = sorted(byt)
    net = lambda xs, arm: 100 * (sum((not r["c0"]) and fx(r, arm) for r in xs) -
                                 sum(r["c0"] and bk(r, arm) for r in xs)) / max(1, len(xs))
    P(f"\n## Net per 100 known-target distractor pairs (n = {len(kn)}, {len(tg)} targets; 2,000 cluster bootstrap)\n")
    P("| arm | net | 95% CI | fixed / broken |\n|---|---|---|---|")
    for arm in arms:
        bs = []
        for _ in range(2000):
            xs = [r for t in (rng.choice(tg) for _ in tg) for r in byt[t]]
            bs.append(net(xs, arm))
        bs.sort()
        P(f"| {arm} | {net(kn, arm):+.2f} | {bs[50]:+.2f} to {bs[1949]:+.2f} | "
          f"{sum((not r['c0']) and fx(r, arm) for r in kn)} / {sum(r['c0'] and bk(r, arm) for r in kn)} |")
    # cost and parsing
    P("\n## Cost and parsing\n\n| arm | mean generated tokens | truncated | no 'Answer:' line |\n|---|---|---|---|")
    for arm in ARMS:
        P(f"| {arm} | {sum(r['ntok'][arm] for r in rows) / len(rows):.1f} | {sum(r['trunc'][arm] for r in rows)} | "
          f"{sum(not r['parsed'][arm] for r in rows) if arm in REASON else '-'} |")
    # reference arms from the records (recorded labels may differ slightly from this run's)
    ref = [r for r in rows if "ref" in r]
    P("\n## Reference: recorded arms on this run's labels\n\n| row | n | M3-SQ-W | rewrite | M4-fixed |\n|---|---|---|---|---|")
    for lab, xs, f in table[:8]:
        xs = [r for r in xs if "ref" in r]
        P(f"| {lab} | {len(xs)} | " + " | ".join(str(sum(f({**r, 'ans': r['ref']}, k) for r in xs))
                                                for k in ("M3-SQ-W", "rewrite", "M4-fixed")) + " |")
    # outcomes
    P("\n## Pre-registered outcomes\n")
    verdicts = {}
    for arm in PRIMARY:
        fixr = res["overshadowed: fixed"][0][arm] / max(1, len(ov))
        br = {k: res[k][0][arm] / max(1, res[k][1]) for k in
              ("right: broken", "stated B: broken", "stated E: broken", "implied: broken")}
        safe2 = all(br[k] <= 0.02 for k in ("right: broken", "stated B: broken", "stated E: broken")) and \
            br["implied: broken"] <= 0.051
        if fixr >= 0.40 and safe2:
            v = "SUFFICES"
        elif fixr < 0.15 or any(b > 0.05 for b in br.values()):
            v = "SURVIVES"
        else:
            v = "IN BETWEEN"
        verdicts[arm] = v
        P(f"- `{arm}`: fixes {100 * fixr:.1f}% of overshadowed; breaks right {100 * br['right: broken']:.1f}%, "
          f"B {100 * br['stated B: broken']:.1f}%, E {100 * br['stated E: broken']:.1f}%, "
          f"implied {100 * br['implied: broken']:.1f}% -> {v}")
    if any(v == "SUFFICES" for v in verdicts.values()):
        out = "PROMPTING SUFFICES"
    elif all(v == "SURVIVES" for v in verdicts.values()):
        out = "OVERSHADOWING SURVIVES PROMPTING"
    else:
        out = "IN BETWEEN"
    P(f"\n**Overall: {out}.**")
    k_still = res["overshadowed: still the partner's answer"][0]["cot"]
    nb_k, nb_n = res["new borrowing (draft not the partner's answer)"]
    pc = k_still / max(1, len(ov))
    lo, hi = wilson(k_still, len(ov))
    cv = "PERSISTS UNDER COT" if pc >= 0.5 else "COT MOSTLY REMOVES IT" if pc <= 0.2 else "IN BETWEEN"
    P(f"\n**CoT:** {k_still}/{len(ov)} overshadowed prompts ({100 * pc:.1f}%, CI {100 * lo:.1f}-{100 * hi:.1f}) still "
      f"give the partner's answer under `cot` -> {cv}; new borrowing under `cot`: {nb_k['cot']}/{nb_n}.")
    # descriptive: does the reasoning mention the partner on overshadowed prompts?
    men = sum(normalize(r["it"]["partner"]) in normalize(r["raw"]["cot"]) for r in ov)
    P(f"- `cot` reasoning names the partner on {men}/{len(ov)} overshadowed prompts.")
    # examples
    P("\n## Examples (overshadowed prompts)\n")
    for r in random.Random(1).sample(ov, min(8, len(ov))):
        P(f"- {r['it']['user']!r}: draft {r['ans']['draft']!r}; " +
          "; ".join(f"{arm} {r['ans'][arm]!r}" for arm in arms))
    cot_still = [r for r in ov if r["borrow"](r["ans"]["cot"])]
    P("\n### `cot` reasoning that still borrows (first 4)\n")
    for r in cot_still[:4]:
        P(f"- {r['it']['user']!r}\n\n  ```\n  " + r["raw"]["cot"].strip().replace("\n", "\n  ")[:1200] + "\n  ```")
    with open(f"{OUT}/answers.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"qid": r["qid"], "cat": r["cat"], "known": r["known"], "ans": r["ans"],
                                "parsed": r["parsed"]}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("build")
    b = sp.add_parser("run")
    b.add_argument("--prompts", default=f"{OUT}/prompts.jsonl")
    b.add_argument("--out", default=f"{OUT}/gen.jsonl")
    b.add_argument("--model", default=MODEL)
    b.add_argument("--limit", type=int, default=0)
    sp.add_parser("report")
    a = ap.parse_args()
    {"build": cmd_build, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
