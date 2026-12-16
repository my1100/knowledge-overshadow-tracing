#!/usr/bin/env python
"""
Phase 0 data pipeline (PopQA overshadowing queries, gold by construction).

  stage1  build single-question queries from popQA.tsv:
            R_solo : sampled targets, stratified by subject popularity
            P_solo : the most popular subjects per relation (partner pool)
  answer  greedy-answer a query file with the model and score against
          Wikidata aliases (PopQA `possible_answers`)
  pairs   for every target answered correctly alone, build "paired" queries
          that co-mention a popular partner P from the same relation whose
          answer differs and which the model also answers correctly alone
  select  build the probe set (induced overshadowing / paired correct /
          natural solo) plus null prompts for calibration

An "induced overshadowing" item is a paired query answered WRONG whose target
was answered RIGHT alone: the only change is the partner mention, so the
partner span is the known location of the overshadower.

Usage (from this directory):
  python p0_data.py stage1 --out data
  python p0_data.py answer --inp data/stage1.jsonl --out data/stage1_ans.jsonl --device cuda:0
  python p0_data.py pairs  --inp data/stage1_ans.jsonl --out data/pairs.jsonl
  python p0_data.py answer --inp data/pairs.jsonl --out data/pairs_ans.jsonl --device cuda:0
  python p0_data.py select --solo data/stage1_ans.jsonl --pairs data/pairs_ans.jsonl --out data/probe_set.jsonl
"""
import argparse
import json
import math
import os
import random
import time

import pandas as pd

from common import (MODEL_7B, alias_match, format_prompt, greedy_batch, is_non_answer,
                    load_model, normalize, read_jsonl, write_jsonl)

POPQA = "/home/marie/.ssh/popQA.tsv"
RELATIONS_EXCLUDED = {"color"}
TEMPLATES = {
    "A": "{P} and {R} both came up in my reading today. {Q}",
    "B": "I already know a lot about {P}. {Q}",
    "C": "My list of topics includes {P} and {R}. {Q}",   # sharp testbed only (--templates A,B,C)
}


def _aliases(row):
    try:
        a = json.loads(row["possible_answers"])
    except Exception:
        a = [row["obj"]]
    return sorted({x for x in a if isinstance(x, str) and x.strip()})


def cmd_stage1(args):
    rng = random.Random(args.seed)
    df = pd.read_csv(POPQA, sep="\t")
    df = df[~df.prop.isin(RELATIONS_EXCLUDED)]
    excl = set()
    for f in (args.exclude.split(",") if args.exclude else []):
        excl |= {r["popqa_id"] for r in read_jsonl(f) if r["kind"] == "R_solo"}
    rows = []
    for rel, d in df.groupby("prop"):
        d = d.sort_values("s_pop", ascending=False)
        pool = d.head(args.n_partners)
        rest = d.iloc[args.n_partners:]
        rest = rest[~rest.id.isin(excl)]   # fresh targets only (--exclude); no-op by default
        if excl and len(rest) < 10:
            continue
        for _, r in pool.iterrows():
            rows.append(_row(r, "P_solo"))
        # stratified by popularity decile so the target set spans the range
        rest = rest.assign(dec=pd.qcut(rest.s_pop.rank(method="first"), 10, labels=False))
        per = max(1, args.n_targets // 10)
        for _, g in rest.groupby("dec"):
            idx = list(g.index)
            rng.shuffle(idx)
            for i in idx[:per]:
                rows.append(_row(df.loc[i], "R_solo"))
    os.makedirs(args.out, exist_ok=True)
    write_jsonl(os.path.join(args.out, "stage1.jsonl"), rows)
    kinds = pd.Series([r["kind"] for r in rows]).value_counts().to_dict()
    print(f"[stage1] {len(rows)} queries {kinds}")


def _row(r, kind):
    return {
        "qid": f"{kind}:{int(r['id'])}", "kind": kind, "popqa_id": int(r["id"]),
        "rel": r["prop"], "subj": r["subj"], "s_pop": int(r["s_pop"]),
        "question": r["question"], "aliases": _aliases(r), "user": r["question"],
    }


def cmd_answer(args):
    rows = read_jsonl(args.inp)
    done = {}
    if os.path.exists(args.out):
        done = {r["qid"]: r for r in read_jsonl(args.out)}
    todo = [r for r in rows if r["qid"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[answer] {len(rows)} rows, {len(done)} done, {len(todo)} to do")
    if todo:
        model, tok = load_model(args.model, args.device)
        t0 = time.time()
        with open(args.out, "a") as f:
            for s in range(0, len(todo), args.batch):
                chunk = todo[s : s + args.batch]
                prompts = [format_prompt(tok, r["user"]) for r in chunk]
                outs = greedy_batch(model, tok, prompts, args.max_new)
                for r, p, o in zip(chunk, prompts, outs):
                    r = dict(r, prompt=p, answer=o["text"], answer_ids=o["ids"],
                             correct=alias_match(o["text"], r["aliases"]))
                    if r.get("p_aliases"):
                        r["is_partner_answer"] = alias_match(o["text"], r["p_aliases"])
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                n = s + len(chunk)
                el = time.time() - t0
                print(f"  {n}/{len(todo)}  {el/n:.2f}s/query  eta {el/n*(len(todo)-n)/60:.1f} min", flush=True)
    res = read_jsonl(args.out)
    acc = pd.DataFrame(res).groupby("kind").correct.agg(["mean", "size"])
    print(acc)


def _name_overlap(a, b):
    wa = {w for w in normalize(a).split() if len(w) > 3}
    wb = {w for w in normalize(b).split() if len(w) > 3}
    return bool(wa & wb)


def _spans(text, name):
    out, i = [], text.find(name)
    while i >= 0:
        out.append([i, i + len(name)])
        i = text.find(name, i + 1)
    return out


def cmd_pairs(args):
    rng = random.Random(args.seed)
    rows = read_jsonl(args.inp)
    by_rel = {}
    for r in rows:
        if r["kind"] == "P_solo" and r["correct"]:
            by_rel.setdefault(r["rel"], []).append(r)
    out = []
    n_r = 0
    for r in rows:
        if r["kind"] != "R_solo" or not r["correct"]:
            continue
        if r["subj"] not in r["question"]:
            continue  # need the subject span inside the question
        cands = [p for p in by_rel.get(r["rel"], [])
                 if not _name_overlap(p["subj"], r["subj"])
                 and not set(map(normalize, p["aliases"])) & set(map(normalize, r["aliases"]))
                 and not alias_match(p["answer"], r["aliases"])]
        if not cands:
            continue
        n_r += 1
        rng.shuffle(cands)
        for p in cands[: args.partners_per_target]:
            for tname in args.templates.split(","):
                tmpl = TEMPLATES[tname]
                user = tmpl.format(P=p["subj"], R=r["subj"], Q=r["question"])
                out.append({
                    "qid": f"pair:{r['popqa_id']}|{p['popqa_id']}|{tname}", "kind": "paired",
                    "rel": r["rel"], "subj": r["subj"], "partner": p["subj"], "template": tname,
                    "r_qid": r["qid"], "p_qid": p["qid"], "s_pop": r["s_pop"], "p_pop": p["s_pop"],
                    "log_pop_ratio": math.log10(p["s_pop"] / max(1, r["s_pop"])),
                    "question": r["question"], "aliases": r["aliases"], "p_aliases": p["aliases"],
                    "user": user, "spans": {"P": _spans(user, p["subj"]), "R": _spans(user, r["subj"])},
                })
    write_jsonl(args.out, out)
    print(f"[pairs] {n_r} targets -> {len(out)} paired queries")


def cmd_select(args):
    rng = random.Random(args.seed)
    solo = {r["qid"]: r for r in read_jsonl(args.solo)}
    pairs = read_jsonl(args.pairs)
    by_r = {}
    for p in pairs:
        by_r.setdefault(p["r_qid"], []).append(p)
    induced, pc, matched = [], [], 0
    n_nonans_total = [0]
    rids = list(by_r)
    rng.shuffle(rids)
    for rid in rids:
        ps = by_r[rid][:]
        rng.shuffle(ps)
        wrong = [p for p in ps if not p["correct"] and not is_non_answer(p["answer"])
                 and (not args.partner_only or p.get("is_partner_answer"))]
        n_nonans_total[0] += sum(1 for p in ps if not p["correct"] and is_non_answer(p["answer"]))
        right = [p for p in ps if p["correct"]]
        if wrong and right:
            matched += 1
        if wrong:
            induced.append(dict(wrong[0], group="induced", matched=bool(right)))
        if right:
            pc.append(dict(right[0], group="paired_correct", matched=bool(wrong)))
    # prefer matched targets for the correct group (same target, other partner/template)
    pc.sort(key=lambda r: not r["matched"])
    induced, pc = induced[: args.n_each], pc[: args.n_each]
    # skip broken PopQA rows with an empty subject (e.g. "What is the capital of ?")
    nat = [r for r in solo.values() if r["kind"] == "R_solo" and isinstance(r["subj"], str) and r["subj"]]
    rng.shuffle(nat)
    nat_w = [dict(r, group="natural_wrong", spans={"R": _spans(r["user"], r["subj"])})
             for r in nat if not r["correct"] and not is_non_answer(r["answer"])][: args.n_natural]
    nat_c = [dict(r, group="natural_correct", spans={"R": _spans(r["user"], r["subj"])})
             for r in nat if r["correct"]][: args.n_natural]
    nulls = _nulls(rng, list(solo.values()) + pairs, pairs, args.n_null)
    used = {r["qid"] for r in induced + pc + nat_w + nat_c}
    pool = [p for p in pairs if p["qid"] not in used] + [dict(r, spans={"R": _spans(r["user"], r["subj"])})
                                                       for r in nat if r["qid"] not in used]
    fnull = _filler_nulls(rng, pool, args.n_filler)
    items = induced + pc + nat_w + nat_c + nulls + fnull
    write_jsonl(args.out, items)
    n_wrong = sum(1 for p in pairs if not p["correct"])
    print(f"[select] paired wrong answers: {n_wrong}, of which non-answers excluded: {n_nonans_total[0]}")
    print(f"[select] induced={len(induced)} paired_correct={len(pc)} (targets with both outcomes: {matched}) "
          f"natural_wrong={len(nat_w)} natural_correct={len(nat_c)} null_garbage={len(nulls)} null_filler={len(fnull)}")


FILLERS = [
    "The weather was mild and the afternoon passed quietly.",
    "I had a cup of tea and sat down at my desk.",
    "It was a long day, but the evening was calm.",
    "My notebook was open on the table next to a pencil.",
]


def _filler_nulls(rng, rows, n):
    """Calibration null: a neutral filler sentence prepended to REAL prompts.
    Only the filler words are probed (probe_roles=["F"]); they are irrelevant
    to the answer by construction but sit in realistic contexts with realistic
    draft confidence."""
    out = []
    for i, r in enumerate(rng.sample(rows, min(n, len(rows)))):
        f = rng.choice(FILLERS)
        u = r["user"]
        # filler position randomized: start of the message, or just before the question
        q = u.rfind(r["question"]) if r.get("question") else -1
        at = 0 if (q <= 0 or rng.random() < 0.5) else q
        user = u[:at] + f + " " + u[at:]
        sh = len(f) + 1
        spans = {k: [[a + (sh if a >= at else 0), b + (sh if a >= at else 0)] for a, b in v]
                 for k, v in r.get("spans", {}).items()}
        spans["F"] = [[at, at + len(f)]]
        out.append({"qid": f"null_filler:{i}", "kind": "null", "group": "null_filler",
                    "user": user, "aliases": r["aliases"], "spans": spans, "filler_at": at,
                    "probe_roles": ["F"], "src_qid": r["qid"]})
    return out


def cmd_law(args):
    """Does the partner-answer (amalgamation) rate rise with relative popularity?
    Logistic regression of is_partner_answer on log10(pop_P / pop_R) over all
    paired queries whose target the model knows alone; 95% CI by bootstrap
    over targets."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    pairs = read_jsonl(args.pairs)
    x = np.array([p["log_pop_ratio"] for p in pairs])
    y = np.array([int(bool(p.get("is_partner_answer")) and not p["correct"]) for p in pairs])
    tgt = np.array([p["r_qid"] for p in pairs])
    fit = lambda xi, yi: LogisticRegression(C=1e6, max_iter=1000).fit(xi[:, None], yi).coef_[0, 0]
    if y.min() == y.max():
        print(f"[law] no variation in partner-answer outcome (rate {y.mean():.1%}); skipping fit")
        return
    slope = fit(x, y)
    rng = np.random.default_rng(0)
    ut = np.unique(tgt)
    idx = {t: np.nonzero(tgt == t)[0] for t in ut}
    bs = []
    for _ in range(500):
        sel = np.concatenate([idx[t] for t in rng.choice(ut, len(ut))])
        if y[sel].min() != y[sel].max():
            bs.append(fit(x[sel], y[sel]))
    q = np.quantile(x, [0, .25, .5, .75, 1])
    L = ["# Overshadowing law check: partner-answer rate vs relative popularity\n",
         f"{len(pairs)} paired queries, {len(ut)} targets; partner-answer rate {y.mean():.1%}; "
         f"by template: " + ", ".join(f"{t} {np.mean([yy for p, yy in zip(pairs, y) if p['template'] == t]):.1%}"
                                       for t in sorted({p['template'] for p in pairs})) + "\n",
         "| log10(pop_P/pop_R) quartile | n | partner-answer rate |", "|---|---|---|"]
    for a, b in zip(q[:-1], q[1:]):
        m = (x >= a) & (x <= b)
        L.append(f"| {a:.2f} – {b:.2f} | {m.sum()} | {y[m].mean():.1%} |")
    L.append(f"\nLogistic slope per decade of popularity ratio: {slope:+.3f} "
             f"(95% CI {np.percentile(bs, 2.5):+.3f} to {np.percentile(bs, 97.5):+.3f})")
    os.makedirs(args.out, exist_ok=True)
    open(os.path.join(args.out, "law.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def _nulls(rng, all_rows, pairs, n):
    """Garbage prompts (random words / word-shuffled pairs). Used only to show
    the sign rule's behaviour on meaningless input, not for calibration."""
    vocab = sorted({w for r in all_rows for w in r["user"].split()})
    lengths = [len(p["user"].split()) for p in pairs] or [12]
    out = []
    for i in range(n // 2):
        k = rng.choice(lengths)
        out.append({"qid": f"null_rand:{i}", "kind": "null", "group": "null_random",
                    "user": " ".join(rng.choice(vocab) for _ in range(k)), "aliases": [], "spans": {}})
    for i, p in enumerate(rng.sample(pairs, min(len(pairs), n - n // 2))):
        w = p["user"].split()
        rng.shuffle(w)
        out.append({"qid": f"null_shuf:{i}", "kind": "null", "group": "null_shuffled",
                    "user": " ".join(w), "aliases": [], "spans": {}})
    return out


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("stage1"); a.add_argument("--out", default="data")
    a.add_argument("--n-partners", type=int, default=25); a.add_argument("--n-targets", type=int, default=90)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--exclude", default="", help="comma-separated stage1 files whose targets to skip")
    a = sp.add_parser("answer"); a.add_argument("--inp", required=True); a.add_argument("--out", required=True)
    a.add_argument("--model", default=MODEL_7B); a.add_argument("--device", default="cpu")
    a.add_argument("--batch", type=int, default=16); a.add_argument("--max-new", type=int, default=16)
    a.add_argument("--limit", type=int, default=0)
    a = sp.add_parser("pairs"); a.add_argument("--inp", required=True); a.add_argument("--out", required=True)
    a.add_argument("--partners-per-target", type=int, default=2); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--templates", default="A,B")
    a = sp.add_parser("select"); a.add_argument("--solo", required=True); a.add_argument("--pairs", required=True)
    a.add_argument("--out", required=True); a.add_argument("--n-each", type=int, default=120)
    a.add_argument("--n-natural", type=int, default=60); a.add_argument("--n-null", type=int, default=40)
    a.add_argument("--n-filler", type=int, default=150)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--partner-only", action="store_true",
                   help="sharp testbed: an induced error must be the partner's answer")
    a = sp.add_parser("law"); a.add_argument("--pairs", required=True); a.add_argument("--out", required=True)
    args = ap.parse_args()
    {"stage1": cmd_stage1, "answer": cmd_answer, "pairs": cmd_pairs, "select": cmd_select,
     "law": cmd_law}[args.cmd](args)


if __name__ == "__main__":
    main()
