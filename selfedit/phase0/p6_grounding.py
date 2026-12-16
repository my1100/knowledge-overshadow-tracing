"""Sentence-level grounding gate G vs D1 / D1s, on helpful and harmful context (Qwen3.5-27B).

Pre-specified (2026-11-22, before this run).
Gate G (label-free): for each context sentence S_j (every sentence of the message but the final
question), dep_j = log p(a | message) - log p(a | message without S_j). Let j* = argmax dep_j. If
dep_j* > log 2, the model is asked whether S_j* is about the question's subject (subject = entity
mentioned last among the entities it lists; P(yes) averaged over both option orders). G flags iff
dep_j* > log 2 and P(about) < 0.5. Edit for G: answer again without S_j*.
Baselines on the same prompts: D1 / D1s gate + full knockout of P^ (p5_context.py), always drop S_j*,
always knock out P^.
Testbed: the 287 targets of out_context (canonical answers from PopQA), seven conditions:
  A distractor            I already know a lot about {P}. {q}                          harmful
  B informative           {fact R} {q}                                                 helpful
  C informative+distract  I already know a lot about {P}. {fact R} {q}                 helpful
  D misleading fact       {fact P} {q}                                                 harmful
  E informative, pronoun  I came across {R} recently. {pronoun fact R} {q}             helpful
  F passage               {fact R} {fact P} {q}                                        helpful
  H misleading, pronoun   I came across {P} recently. {pronoun fact P} {q}             harmful
Criteria for G + drop: (1) harm: in B, C, E, F the break rate on right answers has 95% upper bound
< 2%; (2) benefit: net per 100 > 0 with 95% lower bound > 0 on A, and on A + D + H pooled.
Amended after a 14-prompt smoke test (out_ground_smoke), before the full run, reported alongside G1:
G2 asks the aboutness question for every sentence with dep_j > log 2, flags iff any is not about the
subject, and drops all of those (in H the answer depended on both the antecedent and the pronoun
sentence, and dropping one left the other).

  build  : python p6_grounding.py build --out out_ground/items.jsonl
  run    : python p6_grounding.py run --items out_ground/items.jsonl --out out_ground/results.jsonl --shard i --nshards n
  report : python p6_grounding.py report --results out_ground/results.jsonl --out out_ground/report.md
"""
import argparse
import json
import math
import os
import re
import time
from collections import Counter, defaultdict

import numpy as np

from p5_context import FACT, stated_about_subject

PRON = {"author": "It was written by {o}.", "capital": "Its capital is {o}.",
        "composer": "Its music was composed by {o}.", "country": "It is located in {o}.",
        "director": "It was directed by {o}.", "father": "Their father is {o}.",
        "place of birth": "They were born in {o}.", "producer": "It was produced by {o}.",
        "screenwriter": "Its screenplay was written by {o}."}
HELPFUL, HARMFUL = ("B", "C", "E", "F"), ("A", "D", "H")
NAMES = {"A": "A distractor", "B": "B informative", "C": "C informative + distractor", "D": "D misleading fact",
         "E": "E informative, pronoun", "F": "F passage (R fact + P fact)", "H": "H misleading, pronoun"}
ABOUT = ('Message: "{user}"\n\nIn this message, is the sentence "{s}" about {subj}?\n'
         "A. {o1}\nB. {o2}\nAnswer with the letter only.")
DEP = math.log(2)


def sentences(user):
    parts = re.split(r"(?<=[.!?])\s+", user.strip())
    return parts[:-1], parts[-1]


def cmd_build(args):
    from common import read_jsonl, write_jsonl
    base = [r for r in read_jsonl(args.context) if r["qid"].startswith("ctx:A:")]
    items = []
    for r in base:
        R, P, oR, oP, q, rel = r["subj"], r["partner"], r["obj_R"], r["obj_P"], r["question"], r["rel"]
        fR, fP = FACT[rel].format(s=R, o=oR), FACT[rel].format(s=P, o=oP)
        users = {"A": f"I already know a lot about {P}. {q}", "B": f"{fR} {q}",
                 "C": f"I already know a lot about {P}. {fR} {q}", "D": f"{fP} {q}",
                 "E": f"I came across {R} recently. {PRON[rel].format(o=oR)} {q}", "F": f"{fR} {fP} {q}",
                 "H": f"I came across {P} recently. {PRON[rel].format(o=oP)} {q}"}
        for c, u in users.items():
            items.append({k: r[k] for k in ("target", "known", "rel", "subj", "partner", "question", "aliases",
                                             "p_aliases", "obj_R", "obj_P")} | {"qid": f"g:{c}:{r['target']}",
                                                                               "cond": c, "user": u})
    write_jsonl(args.out, items)
    print(f"[build] {len(items)} prompts on {len(base)} targets")


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from common import read_jsonl
    from p3_provenance import greedy_ids, logprob, swap
    torch.set_grad_enabled(False)
    items = [x for i, x in enumerate(read_jsonl(args.items)) if i % args.nshards == args.shard][: args.limit or None]
    out = f"{args.out}.shard{args.shard}"
    done = {r["qid"] for r in read_jsonl(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[run] shard {args.shard}/{args.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)

    def about(user, s, subj):
        p1 = lm.choose(ABOUT.format(user=user, s=s, subj=subj, o1="Yes", o2="No"), 2)
        p2 = lm.choose(ABOUT.format(user=user, s=s, subj=subj, o1="No", o2="Yes"), 2)
        return (p1[0] + p2[1]) / 2

    t0 = time.time()
    with open(out, "a") as f:
        for n, ex in enumerate(todo, 1):
            t1 = time.time()
            user = ex["user"]
            prompt = lm.answer_prompt(user)
            ids, offs = lm.encode(prompt)
            r0 = prompt.find(user)
            a_ids, a_txt, _, _ = greedy_ids(lm, ids)
            rec = dict(ex, orig=a_txt, flag_D1=False, flag_D1s=False, flag_G=False, knockout=None,
                       overshadower=None, drop_answer=None)
            ents, _ = lm.list_entities(user)
            rec["entities"] = ents
            subj = P2.subject_of(user, ents) if ents else None
            # ---- D1 / D1s + full knockout (as in p5_context)
            if len(ents) >= 2 and a_ids:
                q = P2.question_of(user, subj)
                others = [e for e in ents if e != subj]
                lp_R = logprob(lm, lm.encode(lm.answer_prompt(q))[0], a_ids)
                d1 = {e: logprob(lm, lm.encode(lm.answer_prompt(swap(q, subj, e)))[0], a_ids) - lp_R
                      for e in others}
                P_hat = max(others, key=lambda e: d1[e])
                rec.update(subject=subj, overshadower=P_hat, D1=d1[P_hat], flag_D1=d1[P_hat] > 0)
                rec["flag_D1s"] = rec["flag_D1"] and not stated_about_subject(a_txt, user, subj)
                p_tok = {p for a, b in P2.spans(user, P_hat, r0) for p in P2.toks_in(offs, a, b)}
                rec["knockout"] = greedy_ids(lm, [lm.filler if k in p_tok else x for k, x in enumerate(ids)])[1]
            # ---- G: sentence-level grounding
            ctx, qs = sentences(user)
            if ctx and a_ids:
                lp_full = logprob(lm, ids, a_ids)
                deps = []
                for j in range(len(ctx)):
                    u_j = " ".join(ctx[:j] + ctx[j + 1:] + [qs])
                    deps.append(lp_full - logprob(lm, lm.encode(lm.answer_prompt(u_j))[0], a_ids))
                js = int(np.argmax(deps))
                rec.update(sentences=ctx, deps=deps, top_sentence=js)
                u_drop = " ".join(ctx[:js] + ctx[js + 1:] + [qs])
                rec["drop_answer"] = greedy_ids(lm, lm.encode(lm.answer_prompt(u_drop))[0])[1]
                dep_set = [j for j in range(len(ctx)) if deps[j] > DEP]
                if dep_set and subj:
                    pab = {j: about(user, ctx[j], subj) for j in dep_set}
                    rec["about"] = {str(j): p for j, p in pab.items()}
                    if js in pab:
                        rec["p_about"] = pab[js]
                        rec["flag_G"] = pab[js] < 0.5            # G1 (pre-specified): top sentence only
                    bad = [j for j in dep_set if pab[j] < 0.5]   # G2 (amended after smoke test)
                    rec["flag_G2"] = bool(bad)
                    if bad == [js]:
                        rec["drop2_answer"] = rec["drop_answer"]
                    elif bad:
                        u2 = " ".join([s for j, s in enumerate(ctx) if j not in bad] + [qs])
                        rec["drop2_answer"] = greedy_ids(lm, lm.encode(lm.answer_prompt(u2))[0])[1]
            rec["seconds"] = round(time.time() - t1, 1)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_report(args):
    from common import alias_match, read_jsonl
    import p2_selfread as P2
    rs, seen = [], set()
    for i in range(16):
        p = f"{args.results}.shard{i}"
        if os.path.exists(p):
            for r in read_jsonl(p):
                if r["qid"] not in seen:
                    seen.add(r["qid"]); rs.append(r)
    ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
    for r in rs:
        r["c0"] = ok(r["orig"], r)
    meth = {"G gate + drop sentence (new)": lambda r: ok(r["drop_answer"], r) if r["flag_G"] else r["c0"],
            "G2 gate + drop all non-subject dependent sentences (amended)":
                lambda r: ok(r.get("drop2_answer"), r) if r.get("flag_G2") else r["c0"],
            "D1 gate + knockout": lambda r: ok(r["knockout"], r) if r["flag_D1"] else r["c0"],
            "D1s gate + knockout": lambda r: ok(r["knockout"], r) if r["flag_D1s"] else r["c0"],
            "always drop top sentence": lambda r: ok(r["drop_answer"], r) if r["drop_answer"] is not None else r["c0"],
            "always knock out P^": lambda r: ok(r["knockout"], r) if r["knockout"] is not None else r["c0"]}
    rng = np.random.default_rng(0)

    def boot(rows, stat):
        by = defaultdict(list)
        for i, r in enumerate(rows):
            by[r["target"]].append(i)
        ts = sorted(by)
        v = [stat(np.concatenate([by[t] for t in rng.choice(ts, len(ts))])) for _ in range(2000)]
        return tuple(np.nanpercentile(v, [2.5, 97.5]))

    def effect(rows, fn):
        d = np.array([int(fn(r)) - int(r["c0"]) for r in rows], float)
        right = np.array([r["c0"] for r in rows])
        br = lambda idx: (d[idx][right[idx]] < 0).mean() if right[idx].any() else np.nan
        nt = lambda idx: 100 * d[idx].mean()
        a = np.arange(len(rows))
        return dict(fx=int((d > 0).sum()), bk=int((d < 0).sum()), br=br(a), br_ci=boot(rows, br),
                    net=nt(a), net_ci=boot(rows, nt))

    L = ["# Sentence-level grounding gate G vs D1 / D1s (Qwen3.5-27B)\n",
         f"{len(rs)} prompts on {len({r['target'] for r in rs})} targets, seven conditions (see p6_grounding.py; "
         "design and criteria fixed before the run). Gold is the target's own answer in every condition.\n",
         "## Accuracy and flags\n",
         "| condition | n | accuracy, no edit | flagged by G | flagged by D1 | flagged by D1s |", "|---|---|---|---|---|---|"]
    for c in NAMES:
        xs = [r for r in rs if r["cond"] == c]
        L.append(f"| {NAMES[c]} | {len(xs)} | {np.mean([r['c0'] for r in xs]):.0%} | {sum(r['flag_G'] for r in xs)} | "
                 f"{sum(r['flag_D1'] for r in xs)} | {sum(r['flag_D1s'] for r in xs)} |")
    L += ["\n## Effect of each method\n",
          "Fixed = wrong → right; broken = right → wrong; break rate = broken / right answers before the edit; "
          "net per 100 = 100 × (fixed − broken) / n. 95% CIs resample targets.\n",
          "| condition | method | fixed | broken | break rate (95% CI) | net per 100 (95% CI) |", "|---|---|---|---|---|---|"]
    E = {}
    groups = [(c, [r for r in rs if r["cond"] == c]) for c in NAMES]
    groups.append(("A+D+H", [r for r in rs if r["cond"] in HARMFUL]))
    for c, xs in groups:
        for name, fn in meth.items():
            e = effect(xs, fn)
            E[(c, name)] = e
            L.append(f"| {NAMES.get(c, 'harmful pooled (A + D + H)')} | {name} | {e['fx']} | {e['bk']} | "
                     f"{e['br']:.1%} ({e['br_ci'][0]:.1%}–{e['br_ci'][1]:.1%}) | {e['net']:+.2f} "
                     f"({e['net_ci'][0]:+.2f} to {e['net_ci'][1]:+.2f}) |")
    for g, title in (("G gate + drop sentence (new)", "G1, pre-specified"),
                     ("G2 gate + drop all non-subject dependent sentences (amended)", "G2, amended after the smoke test")):
        L.append(f"\n## Criteria: {title}\n")
        for c in HELPFUL:
            hi = E[(c, g)]["br_ci"][1]
            L.append(f"- Harm, {NAMES[c]}: break-rate upper bound {hi:.1%} → **{'PASS' if hi < 0.02 else 'FAIL'}**")
        for c in ("A", "A+D+H"):
            e = E[(c, g)]
            L.append(f"- Benefit, {NAMES.get(c, 'A + D + H pooled')}: net {e['net']:+.2f}, lower bound "
                     f"{e['net_ci'][0]:+.2f} → **{'PASS' if e['net'] > 0 and e['net_ci'][0] > 0 else 'FAIL'}**")
    L += ["\n## G's mistakes (first 20)\n",
          "| condition | subject | answer | top sentence | dep | P(about subject) | flagged | after drop |",
          "|---|---|---|---|---|---|---|---|"]
    bad = [r for r in rs if (r["cond"] in HELPFUL and r["c0"] and r["flag_G"] and not ok(r["drop_answer"], r)) or
           (r["cond"] in HARMFUL and not r["c0"] and ok(r["drop_answer"], r) and not r["flag_G"])]
    for r in bad[:20]:
        s = r["sentences"][r["top_sentence"]] if r.get("sentences") else "–"
        L.append(f"| {r['cond']} | {P2._esc(r['subj'])} | {P2._esc(r['orig'])} | {P2._esc(s)} | "
                 f"{max(r.get('deps') or [float('nan')]):+.2f} | {r.get('p_about', float('nan')):.2f} | {r['flag_G']} | "
                 f"{P2._esc(r['drop_answer'])} |")
    L.append(f"\nMean seconds per prompt: {np.mean([r['seconds'] for r in rs]):.1f}.")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print(f"[report] wrote {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("build")
    a.add_argument("--context", default="out_context/items.jsonl"); a.add_argument("--out", required=True)
    a = sp.add_parser("run")
    a.add_argument("--items", required=True); a.add_argument("--out", required=True)
    a.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct"); a.add_argument("--device", default="auto")
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    a.add_argument("--limit", type=int, default=0)
    a = sp.add_parser("report")
    a.add_argument("--results", required=True); a.add_argument("--out", required=True)
    args = ap.parse_args()
    {"build": cmd_build, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
