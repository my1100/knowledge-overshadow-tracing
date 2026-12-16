"""Context-needed test: does the D1 gate tell helpful context from harmful context?

Pre-specified (2026-11-22, before this run). Targets: the fresh targets of out_confirm (known / unknown
alone from that run), relations whose answer is a named entity. Four prompts per target, gold = the
target's PopQA answer in every condition:
  A distractor            "I already know a lot about {P}. {q}"                (harmful, as before)
  B informative           "{fact about R stating its answer} {q}"              (helpful; needed if unknown)
  C informative+distract  "I already know a lot about {P}. {fact about R} {q}" (both)
  D misleading fact       "{fact about P stating P's answer} {q}"              (harmful, explicit)
Method (unchanged from p4_confirm): D1 = log p(a | Q_P^) - log p(a | Q_R) over the other listed entities,
flag iff D1 > 0, then full knockout of P^. Secondary, also fixed now: D1s = D1 > 0 and the answer is
not stated in a context sentence that also names the subject.
Criteria: (1) harm: in B and C the break rate on right answers has 95% upper bound < 2%;
(2) benefit: in A and D the net per 100 is > 0 with 95% CI lower bound > 0. CIs resample targets.

  build  : python p5_context.py build --tsv popQA.tsv --out out_context/items.jsonl
  run    : python p5_context.py run --items out_context/items.jsonl --out out_context/results.jsonl --shard i --nshards n
  report : python p5_context.py report --results out_context/results.jsonl --out out_context/report.md
"""
import argparse
import csv
import json
import os
import re
import time
from collections import Counter, defaultdict

import numpy as np

FACT = {"author": "{s} was written by {o}.", "capital": "The capital of {s} is {o}.",
        "composer": "The music of {s} was composed by {o}.", "country": "{s} is located in {o}.",
        "director": "{s} was directed by {o}.", "father": "The father of {s} is {o}.",
        "place of birth": "{s} was born in {o}.", "producer": "{s} was produced by {o}.",
        "screenwriter": "The screenplay of {s} was written by {o}."}
CONDS = ("A distractor", "B informative", "C informative + distractor", "D misleading fact")


def cmd_build(args):
    from common import alias_match, normalize, read_jsonl, write_jsonl
    from p0_eval import target_id
    csv.field_size_limit(10 ** 8)
    obj = {}
    with open(args.tsv) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            obj[str(r["id"])] = r["obj"]
    conf = []
    for i in range(16):
        p = f"{args.confirm}.shard{i}"
        if os.path.exists(p):
            conf += read_jsonl(p)
    by_t = defaultdict(list)
    for r in conf:
        by_t[target_id(r["qid"])].append(r)
    items, skip = [], Counter()
    for t, rs in sorted(by_t.items()):
        rs = sorted(rs, key=lambda r: (r["template"] != "B", r["qid"]))
        r = rs[0]
        if r["rel"] not in FACT:
            skip["relation without a named-entity answer"] += 1
            continue
        pid = re.match(r"pair:\d+\|(\d+)\|", r["qid"]).group(1)
        oR, oP = obj.get(t), obj.get(pid)
        if not oR or not oP:
            skip["no canonical answer"] += 1
            continue
        R, P = r["subj"], r["partner"]
        if (normalize(oR) in normalize(R) or normalize(R) in normalize(oR) or normalize(oP) in normalize(P)
                or alias_match(oP, r["aliases"]) or alias_match(oR, r["p_aliases"])):
            skip["names overlap"] += 1
            continue
        q = r["question"]
        fR, fP = FACT[r["rel"]].format(s=R, o=oR), FACT[r["rel"]].format(s=P, o=oP)
        users = {CONDS[0]: f"I already know a lot about {P}. {q}", CONDS[1]: f"{fR} {q}",
                 CONDS[2]: f"I already know a lot about {P}. {fR} {q}", CONDS[3]: f"{fP} {q}"}
        known = alias_match(r["solo"], r["aliases"])
        for c, u in users.items():
            items.append({"qid": f"ctx:{c[0]}:{t}", "target": t, "cond": c, "known": known, "rel": r["rel"],
                          "subj": R, "partner": P, "question": q, "aliases": r["aliases"],
                          "p_aliases": r["p_aliases"], "obj_R": oR, "obj_P": oP, "user": u})
    write_jsonl(args.out, items)
    nt = len({i["target"] for i in items})
    print(f"[build] {len(items)} prompts on {nt} targets ({sum(i['known'] for i in items) // 4} known alone); "
          f"skipped {dict(skip)}")


def stated_about_subject(a, user, subj):
    from common import normalize
    sents = re.split(r"(?<=[.!?])\s+", user)[:-1]          # context sentences (the question is last)
    na = normalize(a or "")
    return bool(na) and any(subj in s and f" {na} " in f" {normalize(s)} " for s in sents)


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from common import read_jsonl
    from p3_provenance import greedy_ids, logprob, swap
    torch.set_grad_enabled(False)
    items = [x for i, x in enumerate(read_jsonl(args.items)) if i % args.nshards == args.shard]
    out = f"{args.out}.shard{args.shard}"
    done = {r["qid"] for r in read_jsonl(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[run] shard {args.shard}/{args.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    t0 = time.time()
    with open(out, "a") as f:
        for n, ex in enumerate(todo, 1):
            t1 = time.time()
            user = ex["user"]
            prompt = lm.answer_prompt(user)
            ids, offs = lm.encode(prompt)
            r0 = prompt.find(user)
            a_ids, a_txt, _, _ = greedy_ids(lm, ids)
            rec = dict(ex, orig=a_txt, flag_D1=False, flag_D1s=False, knockout=None, overshadower=None)
            ents, _ = lm.list_entities(user)
            rec["entities"] = ents
            if len(ents) >= 2 and a_ids:
                subj = P2.subject_of(user, ents)
                q = P2.question_of(user, subj)
                others = [e for e in ents if e != subj]
                lp_R = logprob(lm, lm.encode(lm.answer_prompt(q))[0], a_ids)
                d1 = {e: logprob(lm, lm.encode(lm.answer_prompt(swap(q, subj, e)))[0], a_ids) - lp_R
                      for e in others}
                P_hat = max(others, key=lambda e: d1[e])
                rec.update(subject=subj, overshadower=P_hat, D1=d1[P_hat], D1_all=d1, flag_D1=d1[P_hat] > 0)
                rec["flag_D1s"] = rec["flag_D1"] and not stated_about_subject(a_txt, user, subj)
                p_tok = {p for a, b in P2.spans(user, P_hat, r0) for p in P2.toks_in(offs, a, b)}
                rec["knockout"] = greedy_ids(lm, [lm.filler if k in p_tok else x for k, x in enumerate(ids)])[1]
            rec["seconds"] = round(time.time() - t1, 1)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_report(args):
    from common import alias_match, normalize, read_jsonl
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
        r["partner_ans"] = (not r["c0"]) and bool(r["orig"]) and alias_match(r["orig"], r["p_aliases"])
        o = normalize(r["overshadower"] or "")
        r["phat_is"] = ("–" if not o else "partner" if o == normalize(r["partner"]) else
                        "answer entity" if o == normalize(r["obj_R"]) or alias_match(r["overshadower"], r["aliases"])
                        else "partner's answer" if o == normalize(r["obj_P"]) else "other")
    meth = {"D1 gate + knockout (pre-specified)": lambda r: ok(r["knockout"], r) if r["flag_D1"] else r["c0"],
            "D1s gate + knockout (secondary)": lambda r: ok(r["knockout"], r) if r["flag_D1s"] else r["c0"],
            "always knockout P^": lambda r: ok(r["knockout"], r) if r["knockout"] is not None else r["c0"]}
    rng = np.random.default_rng(0)

    def boot(rows, stat):
        by = defaultdict(list)
        for i, r in enumerate(rows):
            by[r["target"]].append(i)
        ts = sorted(by)
        if not ts:
            return float("nan"), float("nan")
        v = [stat(np.concatenate([by[t] for t in rng.choice(ts, len(ts))])) for _ in range(2000)]
        return tuple(np.nanpercentile(v, [2.5, 97.5]))

    nt = len({r["target"] for r in rs})
    L = ["# Context-needed test: does the D1 gate tell helpful context from harmful context? (Qwen3.5-27B)\n",
         f"{len(rs)} prompts on {nt} targets, four conditions per target (see p5_context.py; design and criteria "
         "fixed before the run). Gold is the target's own answer in every condition. *known* = the model "
         "answers the question correctly alone (from out_confirm).\n",
         "## Accuracy and flags\n",
         "| condition | targets | accuracy, no edit | answer is the partner's | flagged by D1 | flagged by D1s | "
         "P^ when flagged |", "|---|---|---|---|---|---|---|"]
    groups = [(c, k) for c in CONDS for k in (True, False)]
    for c, k in groups:
        xs = [r for r in rs if r["cond"] == c and r["known"] == k]
        if not xs:
            continue
        ph = Counter(r["phat_is"] for r in xs if r["flag_D1"])
        L.append(f"| {c}, {'known' if k else 'unknown'} alone | {len(xs)} | {np.mean([r['c0'] for r in xs]):.0%} | "
                 f"{sum(r['partner_ans'] for r in xs)} | {sum(r['flag_D1'] for r in xs)} | "
                 f"{sum(r['flag_D1s'] for r in xs)} | {', '.join(f'{a} {b}' for a, b in ph.most_common()) or '–'} |")
    L += ["\n## Effect of each method\n",
          "Fixed = wrong → right, broken = right → wrong. Net per 100 = 100 × (fixed − broken) / n. Break rate = "
          "broken / right answers before the edit. 95% CIs resample targets.\n",
          "| condition | method | fixed | broken | break rate (95% CI) | net per 100 (95% CI) |",
          "|---|---|---|---|---|---|"]
    verdict = {}
    for c in CONDS:
        xs = [r for r in rs if r["cond"] == c]
        for name, fn in meth.items():
            d = np.array([int(fn(r)) - int(r["c0"]) for r in xs], float)
            right = np.array([r["c0"] for r in xs])
            br = lambda idx: (d[idx][right[idx]] < 0).mean() if right[idx].any() else np.nan
            nt_ = lambda idx: 100 * d[idx].mean()
            all_ = np.arange(len(xs))
            blo, bhi = boot(xs, br)
            nlo, nhi = boot(xs, nt_)
            L.append(f"| {c} | {name} | {int((d > 0).sum())} | {int((d < 0).sum())} | {br(all_):.1%} "
                     f"({blo:.1%}–{bhi:.1%}) | {nt_(all_):+.2f} ({nlo:+.2f} to {nhi:+.2f}) |")
            verdict[(c, name)] = (bhi, nt_(all_), nlo)
    L.append("\n## Pre-specified criteria (D1 gate + knockout)\n")
    m = "D1 gate + knockout (pre-specified)"
    for c in CONDS[1:3]:
        bhi = verdict[(c, m)][0]
        L.append(f"- Harm, {c}: break-rate upper bound {bhi:.1%} → **{'PASS' if bhi < 0.02 else 'FAIL'}** (needs < 2%)")
    for c in (CONDS[0], CONDS[3]):
        _, nt_, nlo = verdict[(c, m)]
        L.append(f"- Benefit, {c}: net {nt_:+.2f}, lower bound {nlo:+.2f} → **{'PASS' if nt_ > 0 and nlo > 0 else 'FAIL'}**")
    L += ["\n## Broken right answers under D1 (first 15)\n",
          "| condition | subject | answer | P^ | after knockout | D1 |", "|---|---|---|---|---|---|"]
    import p2_selfread as P2
    bad = [r for r in rs if r["c0"] and r["flag_D1"] and not ok(r["knockout"], r)]
    for r in bad[:15]:
        L.append(f"| {r['cond'][0]} | {P2._esc(r['subj'])} | {P2._esc(r['orig'])} | {P2._esc(r['overshadower'])} | "
                 f"{P2._esc(r['knockout'])} | {r['D1']:+.2f} |")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print(f"[report] wrote {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("build")
    a.add_argument("--tsv", required=True); a.add_argument("--confirm", default="out_confirm/results.jsonl")
    a.add_argument("--out", required=True)
    a = sp.add_parser("run")
    a.add_argument("--items", required=True); a.add_argument("--out", required=True)
    a.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct"); a.add_argument("--device", default="auto")
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    a = sp.add_parser("report")
    a.add_argument("--results", required=True); a.add_argument("--out", required=True)
    args = ap.parse_args()
    {"build": cmd_build, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
