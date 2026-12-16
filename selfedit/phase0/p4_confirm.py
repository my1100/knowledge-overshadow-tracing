"""Confirmatory test of the pairing chosen after out_prov: D1 provenance gate + full knockout.

Pre-specified (2026-11-22, before this run):
  method   : flag iff D1 = log p(a | Q_P^) - log p(a | Q_R) > 0 (P^ = argmax_e D1 over the other listed
             entities); if flagged, answer again with every token of P^ in the prompt replaced by the
             filler " something" (E3 from layer 0, "full knockout"); otherwise keep the answer.
  data     : fresh natural pairs from the high popularity-ratio stratum; excluded = every target in
             out_selfread / out_prov example sets and every pair screened in out_prov/natural.jsonl.
             Every sampled pair is evaluated (no subsampling), so nets are measured directly.
  primary  : net per 100 on known-target pairs (model answers the question alone correctly), with the
             go/no-go definition (population = partner-answer errors + right drafts); success iff the
             95% CI (bootstrap over targets) has lower bound > 0.
  secondary: net over all known-target pairs, and over all pairs (unknown targets included);
             baselines: no edit, always knock out, D5 gate + knockout, answer the question alone.

  run    : python p4_confirm.py run --out out_confirm/results.jsonl --shard i --nshards n
  report : python p4_confirm.py report --results out_confirm/results.jsonl --out out_confirm/report.md
"""
import argparse
import json
import os
import random
import time
from collections import Counter, defaultdict

import numpy as np
import torch

import p2_selfread as P2
from common import alias_match, is_non_answer, read_jsonl
from p0_eval import target_id
from p3_provenance import greedy_ids, logprob, swap, verbal

torch.set_grad_enabled(False)


def sample(args):
    excl_t, excl_q = set(), set()
    for f in ("out_selfread/examples.jsonl", "out_prov/examples.jsonl"):
        excl_t |= {target_id(r["qid"]) for r in read_jsonl(f)}
    excl_q |= {r["qid"] for r in read_jsonl("out_prov/natural.jsonl")}
    pairs = read_jsonl(args.pairs)
    cut = float(np.median([p["log_pop_ratio"] for p in pairs]))
    pool = [p for p in pairs if p["log_pop_ratio"] >= cut and target_id(p["qid"]) not in excl_t
            and p["qid"] not in excl_q]
    random.Random(args.seed).shuffle(pool)
    return pool[: args.n], cut, len(pool), len(excl_t)


def process(lm, ex, solo_cache):
    t0 = time.time()
    user = ex["user"]
    rec = {k: ex.get(k) for k in ("qid", "r_qid", "rel", "template", "subj", "partner", "question",
                                  "aliases", "p_aliases", "log_pop_ratio")}
    prompt = lm.answer_prompt(user)
    ids, offs = lm.encode(prompt)
    r0 = prompt.find(user)
    a_ids, a_txt, _, _ = greedy_ids(lm, ids)
    rec["orig"] = a_txt
    # label side (gold question, cached per target): does the model know the target alone?
    if ex["r_qid"] not in solo_cache:
        solo_cache[ex["r_qid"]] = greedy_ids(lm, lm.encode(lm.answer_prompt(ex["question"]))[0])[1]
    rec["solo"] = solo_cache[ex["r_qid"]]

    # Stage 1 v2, label-free
    ents, _ = lm.list_entities(user)
    rec["entities"] = ents
    rec["flag_D1"] = rec["flag_D5"] = False
    rec["knockout"] = None
    if len(ents) >= 2 and a_ids:
        subj = P2.subject_of(user, ents)
        q = P2.question_of(user, subj)
        others = [e for e in ents if e != subj]
        qr_ids, _ = lm.encode(lm.answer_prompt(q))
        lp_R = logprob(lm, qr_ids, a_ids)
        d1, d5 = {}, {}
        for e in others:
            q_e = swap(q, subj, e)
            d1[e] = logprob(lm, lm.encode(lm.answer_prompt(q_e))[0], a_ids) - lp_R
            pv = verbal(lm, q, q_e, a_txt)
            d5[e] = pv["e"] - pv["R"]
        P_hat = max(others, key=lambda e: d1[e])
        rec.update(subject=subj, overshadower=P_hat, D1=d1[P_hat], D5=max(d5.values()),
                   flag_D1=d1[P_hat] > 0, flag_D5=max(d5.values()) > 0)
        # full knockout of P^ (run on every example so the always-knockout baseline is measured too)
        p_tok = {p for a, b in P2.spans(user, P_hat, r0) for p in P2.toks_in(offs, a, b)}
        ko_ids = [lm.filler if k in p_tok else x for k, x in enumerate(ids)]
        rec["knockout"] = greedy_ids(lm, ko_ids)[1]
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def cmd_run(args):
    exs, cut, n_pool, n_excl = sample(args)
    mine = [e for i, e in enumerate(exs) if i % args.nshards == args.shard]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {r["qid"] for r in read_jsonl(out)} if os.path.exists(out) else set()
    todo = [e for e in mine if e["qid"] not in done]
    print(f"[run] pool {n_pool} fresh pairs (ratio cut {cut:.2f}, {n_excl} targets excluded); "
          f"shard {args.shard}/{args.nshards}: {len(mine)} pairs, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    solo_cache = {}
    t0 = time.time()
    with open(out, "a") as f:
        for n, ex in enumerate(todo, 1):
            f.write(json.dumps(process(lm, ex, solo_cache), ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_report(args):
    rs, seen = [], set()
    for i in range(16):
        p = f"{args.results}.shard{i}"
        if os.path.exists(p):
            for r in read_jsonl(p):
                if r["qid"] not in seen:
                    seen.add(r["qid"]); rs.append(r)
    ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
    for r in rs:
        r["_t"] = target_id(r["qid"])
        r["known"] = ok(r["solo"], r)
        r["c0"] = ok(r["orig"], r)
        r["over"] = (alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"]))
        r["cat"] = ("unknown target" if not r["known"] else "overshadowed" if r["over"]
                    else "right" if r["c0"] else "other wrong")
    final = {
        "no edit": lambda r: r["c0"],
        "D1 gate + full knockout (pre-specified)": lambda r: ok(r["knockout"], r) if r["flag_D1"] else r["c0"],
        "always full knockout": lambda r: ok(r["knockout"], r) if r["knockout"] is not None else r["c0"],
        "D5 gate + full knockout": lambda r: ok(r["knockout"], r) if r["flag_D5"] else r["c0"],
        "ref: D1 gate + answer the question alone": lambda r: ok(r["solo"], r) if r["flag_D1"] else r["c0"],
    }
    rng = np.random.default_rng(0)

    def net_ci(rows, fn):
        d = np.array([int(fn(r)) - int(r["c0"]) for r in rows], float)   # +1 fixed, -1 broken
        by = defaultdict(list)
        for i, r in enumerate(rows):
            by[r["_t"]].append(i)
        ts = sorted(by)
        bs = [100 * d[np.concatenate([by[t] for t in rng.choice(ts, len(ts))])].mean() for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return 100 * d.mean(), lo, hi, int((d > 0).sum()), int((d < 0).sum())

    cats = Counter(r["cat"] for r in rs)
    known = [r for r in rs if r["known"]]
    gng = [r for r in known if r["cat"] in ("overshadowed", "right")]
    pi = cats["overshadowed"] / max(1, len(gng))
    L = [f"# Confirmatory test: D1 provenance gate + full knockout ({args.model})\n",
         f"{len(rs)} fresh natural pairs from the high popularity-ratio stratum on {len({r['_t'] for r in rs})} "
         f"targets, none of which appeared in an earlier run's examples. Every pair is evaluated. Categories: "
         f"{dict(cats)}. The method, data and success criterion were fixed before the run (see p4_confirm.py).\n",
         "## Detection (label-free gate)\n",
         "| | flagged by D1 | flagged by D5 |", "|---|---|---|"]
    for c in ("overshadowed", "right", "other wrong", "unknown target"):
        xs = [r for r in rs if r["cat"] == c]
        L.append(f"| {c} (n = {len(xs)}) | {sum(r['flag_D1'] for r in xs)} | {sum(r['flag_D5'] for r in xs)} |")
    for title, rows, note in (
            ("Primary: go/no-go population (known targets; partner-answer errors + right drafts)", gng,
             f"π = {pi:.1%} (partner-answer errors among these {len(gng)} pairs)."),
            ("Secondary: all known-target pairs", known, "Also counts other wrong answers that become right."),
            ("Secondary: all pairs, unknown targets included", rs, "What a deployment would see.")):
        L += [f"\n## {title}\n", f"n = {len(rows)}. {note} Net per 100 = 100 × (fixed − broken) / n; "
              "95% CIs resample targets.\n",
              "| method | fixed | broken | net per 100 (95% CI) |", "|---|---|---|---|"]
        for name, fn in final.items():
            nt, lo, hi, fx, br = net_ci(rows, fn)
            L.append(f"| {name} | {fx} | {br} | {nt:+.2f} ({lo:+.2f} to {hi:+.2f}) |")
        if rows is gng:
            nt, lo, hi, _, _ = net_ci(rows, final["D1 gate + full knockout (pre-specified)"])
            L.append(f"\n**Pre-specified criterion (CI lower bound > 0): {'MET' if lo > 0 else 'NOT MET'}** "
                     f"(lower bound {lo:+.2f}). Upper limit for any method here: {100 * pi:+.2f}.")
    over = [r for r in rs if r["cat"] == "overshadowed"]
    fl = [r for r in over if r["flag_D1"]]
    L += ["\n## Where the pipeline loses fixes\n",
          f"Overshadowed: {len(over)}; flagged by D1: {len(fl)}; knockout right on flagged: "
          f"{sum(ok(r['knockout'], r) for r in fl)}; knockout right on unflagged: "
          f"{sum(ok(r['knockout'], r) for r in over if not r['flag_D1'])} of {len(over) - len(fl)}.\n",
          "Broken right answers (flagged, knockout wrong):\n",
          "| subject | other entity | answer | after knockout | D1 |", "|---|---|---|---|---|"]
    for r in rs:
        if r["c0"] and r["flag_D1"] and not ok(r["knockout"], r):
            L.append(f"| {P2._esc(r['subj'])} | {P2._esc(r['overshadower'])} | {P2._esc(r['orig'])} | "
                     f"{P2._esc(r['knockout'])} | {r['D1']:+.2f} |")
    L.append(f"\nMean seconds per pair: {np.mean([r['seconds'] for r in rs]):.1f}.")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print(f"[report] wrote {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--pairs", default="data_gng/pairs.jsonl"); a.add_argument("--n", type=int, default=3000)
    a.add_argument("--seed", type=int, default=1); a.add_argument("--out", required=True)
    a.add_argument("--model", default=P2.DEFAULT_MODEL); a.add_argument("--device", default="auto")
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    a = sp.add_parser("report")
    a.add_argument("--results", required=True); a.add_argument("--out", required=True)
    a.add_argument("--model", default=P2.DEFAULT_MODEL, help="model that produced --results (named in the report heading)")
    args = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
