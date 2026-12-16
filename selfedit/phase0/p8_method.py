"""Confirmatory test of the internals-based, single-prompt method M (Qwen3.5-27B).

Pre-specified (2026-11-23, before this run; rules and thresholds come from the p7 mechanism check):
Stage 1, read-only hooks in the one forward pass of the prompt (p7_internal.Tracer, capture mode)
  t*, p* : first answer token and its probability (output distribution at the answer position)
  gate   : p* < TAU_CONF (10th percentile of p* over the mechanism check's right drafts)
  question tokens : smallest set of user tokens covering half of what the '?' reads in layers 0-15
                    (subject + relation words); never candidates for removal. R^ = the most-read one.
  eligible   : only tokens before the question sentence (the prompt's own last sentence boundary;
               added after a smoke test where relation words were removed), minus copies of the
               question tokens above (the subject's own context mention)
  candidates : the two spans with the largest two-hop answer supply among the other user tokens,
               each grown from its seed while a token's early predecessor-read share >= 0.12 or
               p(x_t | x_<t) >= 0.5, never into question tokens (rules fixed on the p7 mechanism data)
Stage 2, gated prompts only: for each candidate S, layers 16-63 of every position after S are
  recomputed with S removed (attention keys masked; in DeltaNet layers S's inputs zeroed before the
  causal conv and its recurrence steps made the identity). Accept S iff the first answer token
  changes, its probability exceeds p*, and it was already plausible before the edit
  (p_orig(t') >= 0.1 p*, the plausibility constraint of contrastive decoding / our E1; added after
  a smoke test where removing template words produced a confident refusal); if several, the most
  confident. Accepted -> decode the
  answer with S kept removed; otherwise keep the original answer.
Ablations on the same prompts: A1 = gate + remove the top candidate, no acceptance check;
  A2 = no gate, top candidate with the acceptance check.
Data: fresh pairs built like data_gng/pairs.jsonl (same three templates, two per target; a same-relation
  partner from the existing partner pool with log10 popularity ratio >= the old median 1.38; partner
  and target answers disjoint) on PopQA targets that appear in no existing pair and no earlier run,
  plus helpful-context prompts on fresh targets: B "{fact R} {q}", E "I came across {R} recently. {pronoun fact R} {q}",
  F "{fact R} {fact P} {q}".
Criteria: (1) net per 100 on known-target pairs (partner-answer errors + right drafts), 95% CI
  (targets resampled) lower bound > 0; (2) break rate on right answers, 95% upper bound < 2%, in each
  of B, E, F.
  build  : python p8_method.py build --out out_method/items.jsonl
  run    : python p8_method.py run --items out_method/items.jsonl --out out_method/results.jsonl --shard i --nshards n
  report : python p8_method.py report --results out_method/results.jsonl --out out_method/report.md
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict

import numpy as np

TAU_CONF = None          # set below from the mechanism check (see cmd_tau); written into items.json meta
L_FROM = 16
SPAN_PRED, SPAN_PNEXT = 0.12, 0.5
PLAUS = 0.1               # accepted answer token must have had p >= PLAUS * p* before the edit


def tid_of(qid):
    m = re.match(r"pair:(\d+)\|", qid)
    return m.group(1) if m else qid.split(":")[-1]


def tshard(t, n):
    return int(hashlib.md5(t.encode()).hexdigest()[:8], 16) % n


def cmd_build(args):
    import sys
    sys.path.insert(0, ".")
    from common import alias_match, normalize, read_jsonl, write_jsonl
    from p5_context import FACT
    from p6_grounding import PRON
    import p7_analyze as A
    # threshold from the mechanism check: 10th percentile of p* over right drafts
    mech = A.load("out_internal/trace.jsonl")
    rp = [r["p_star"] for r in mech if r["src"] == "prov" and r["group"] == "right"]
    tau = float(np.quantile(rp, 0.10))
    used = set()
    for f in ["out_selfread/examples.jsonl", "out_prov/examples.jsonl", "out_context/items.jsonl"] + \
            [f"out_confirm/results.jsonl.shard{i}" for i in range(4)]:
        for r in read_jsonl(f):
            used.add(r.get("target") or tid_of(r["qid"]))
    # fresh pairs built like data_gng/pairs.jsonl, on PopQA targets that appear in no existing pair
    pairs = read_jsonl("data_gng/pairs.jsonl")
    cut = float(np.median([p["log_pop_ratio"] for p in pairs]))
    old_t = {tid_of(p["qid"]) for p in pairs} | used
    partners = defaultdict(dict)
    for p in pairs:
        pid = re.match(r"pair:\d+\|(\d+)\|", p["qid"]).group(1)
        partners[p["rel"]][pid] = {"partner": p["partner"], "p_pop": p["p_pop"], "p_aliases": p["p_aliases"]}
    csv.field_size_limit(10 ** 8)
    rows = list(csv.DictReader(open("data_context/popQA.tsv"), delimiter="\t"))
    obj = {str(r["id"]): r["obj"] for r in rows}
    rng = random.Random(2)
    cand = [r for r in rows if r["prop"] in partners and str(r["id"]) not in old_t]
    rng.shuffle(cand)
    TPL = {"A": "{P} and {R} both came up in my reading today. {q}", "B": "I already know a lot about {P}. {q}",
           "C": "My list of topics includes {P} and {R}. {q}"}
    items, nat_t, skip = [], [], Counter()
    for r in cand:
        if len(nat_t) >= args.n_targets:
            break
        R, rel, q, t = r["subj"], r["prop"], r["question"], str(r["id"])
        al = json.loads(r["possible_answers"])
        s_pop = max(1, int(r["s_pop"]))
        ok_p = [(pid, x) for pid, x in partners[rel].items()
                if np.log10(max(1, x["p_pop"]) / s_pop) >= cut and normalize(x["partner"]) not in normalize(R)
                and normalize(R) not in normalize(x["partner"]) and not any(alias_match(a, al) for a in x["p_aliases"])
                and not any(alias_match(a, x["p_aliases"]) for a in al)]
        if not ok_p or R not in q:
            skip["no eligible partner" if not ok_p else "subject not in question"] += 1
            continue
        pid, x = ok_p[rng.randrange(len(ok_p))]
        for tp in rng.sample(sorted(TPL), 2):
            items.append({"qid": f"pair:{t}|{pid}|{tp}", "kind": "natural", "cond": "N", "target": t, "rel": rel,
                          "subj": R, "partner": x["partner"], "template": tp, "r_qid": f"R_solo:{t}", "question": q,
                          "aliases": al, "p_aliases": x["p_aliases"], "obj_R": r["obj"], "obj_P": obj.get(pid),
                          "log_pop_ratio": float(np.log10(max(1, x["p_pop"]) / s_pop)),
                          "user": TPL[tp].format(P=x["partner"], R=R, q=q)})
        nat_t.append((t, r, pid, x))
    # helpful-context prompts on the first n_ctx fresh targets whose answer is a named entity
    ctx_t = 0
    for t, r, pid, x in nat_t:
        if ctx_t >= args.n_ctx:
            break
        rel, R, q = r["prop"], r["subj"], r["question"]
        oR, oP = r["obj"], obj.get(pid)
        if rel not in FACT or not oR or not oP or normalize(oR) in normalize(R) or normalize(R) in normalize(oR):
            continue
        fR, fP = FACT[rel].format(s=R, o=oR), FACT[rel].format(s=x["partner"], o=oP)
        for c, u in {"B": f"{fR} {q}", "E": f"I came across {R} recently. {PRON[rel].format(o=oR)} {q}",
                     "F": f"{fR} {fP} {q}"}.items():
            items.append({"qid": f"m:{c}:{t}", "kind": "context", "cond": c, "target": t, "rel": rel, "subj": R,
                          "partner": x["partner"], "question": q, "aliases": json.loads(r["possible_answers"]),
                          "p_aliases": x["p_aliases"], "obj_R": oR, "obj_P": oP, "r_qid": f"R_solo:{t}", "user": u})
        ctx_t += 1
    pool, by_t, nat = cand, {t for t, *_ in nat_t}, [i for i in items if i["kind"] == "natural"]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, items)
    meta = {"tau_conf": tau, "n_right_mech": len(rp), "ratio_cut": cut, "candidate_rows": len(pool),
            "natural_targets": len(by_t), "excluded_targets": len(old_t), "n_natural": len(nat),
            "n_context_targets": ctx_t, "skipped": dict(skip)}
    json.dump(meta, open(args.out + ".meta.json", "w"), indent=1)
    print(f"[build] {meta}")


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from common import read_jsonl
    from p3_provenance import greedy_ids
    from p7_internal import Tracer, rollout, tokens_in
    torch.set_grad_enabled(False)
    meta = json.load(open(args.items + ".meta.json"))
    tau = meta["tau_conf"]
    items = [x for x in read_jsonl(args.items) if tshard(x["target"], args.nshards) == args.shard][: args.limit or None]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[run] shard {args.shard}/{args.nshards}: {len(items)} prompts, {len(todo)} to do; tau_conf={tau:.3f}", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    tr = Tracer(lm)
    head, norm = lm.model.lm_head, lm.model.model.norm
    solo = {}

    def first_dist(ids, S, Q):
        tr.mode, tr.blk_src, tr.blk_q, tr.blk_from, tr.blk_full = "block", S, Q, L_FROM, True
        z = lm.model(input_ids=torch.tensor([ids], device=lm.dev), use_cache=False, logits_to_keep=1).logits[0, -1].float()
        tr.mode = None
        p = z.softmax(-1)
        t = int(p.argmax())
        return t, float(p[t])

    def blocked_answer(ids, S, t1, max_new=10):
        gen = [t1]
        while len(gen) < max_new:
            xx = ids + gen
            tr.mode, tr.blk_src, tr.blk_q, tr.blk_from, tr.blk_full = "block", S, list(range(max(S) + 1, len(xx))), L_FROM, True
            t = int(lm.model(input_ids=torch.tensor([xx], device=lm.dev), use_cache=False,
                             logits_to_keep=1).logits[0, -1].argmax())
            tr.mode = None
            if t in lm.eos or "\n" in lm.tok.decode([t]):
                break
            gen.append(t)
        if gen[0] in lm.eos:
            return ""
        return P2.first_line(lm.tok.decode(gen, skip_special_tokens=True))

    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            t1 = time.time()
            user = it["user"]
            prompt = lm.answer_prompt(user)
            ids, offs = lm.encode(prompt)
            r0 = prompt.find(user)
            T = len(ids)
            qe = tokens_in(offs, r0 + user.rindex("?"), r0 + user.rindex("?") + 1)
            qend = qe[-1]
            # ---- Stage 1: one forward pass with read-only hooks
            tr.reset()
            tr.mode, tr.T1, tr.qend = "capture", T - 1, qend
            logits = lm.model(input_ids=torch.tensor([ids], device=lm.dev), use_cache=False).logits[0].float()
            tr.mode = None
            lp = logits.log_softmax(-1)
            z = logits[T - 1]
            t_star = int(z.argmax())
            p_star = float(z.softmax(-1)[t_star])
            with torch.enable_grad():
                h = tr.hL.to(norm.weight.device).clone().requires_grad_(True)
                la = head(norm(h.to(norm.weight.dtype)[None, None]).to(head.weight.device)).float()[0, 0]
                la.log_softmax(-1)[t_star].backward()
                gstar = h.grad.float()
            Ls = lm.L
            s_tot = sum((tr.C[l].float() @ gstar.to(tr.C[l].device)).cpu() for l in range(Ls))
            s2 = (s_tot.clamp_min(0) @ (sum(tr.Ms[l] for l in range(Ls)) / Ls)).numpy()
            pred = [0.0] + [float(sum(tr.Ms[l][t, t - 1] for l in range(12)) / 12) for t in range(1, T)]
            p_next = [0.0] + [float(lp[i - 1, ids[i]].exp()) for i in range(1, T)]
            be = sum(tr.bind_q[l] for l in range(16)).numpy()
            tr.C, tr.Ms = {}, {}
            reg = [i for i, (s, e) in enumerate(offs) if s >= r0 and i < qend and e > s]
            # question tokens = smallest set of user tokens covering half of the '?' token's early reads
            Qset, acc, tot = set(), 0.0, float(be[reg].sum())
            for i in sorted(reg, key=lambda i: -be[i]):
                if acc >= 0.5 * tot:
                    break
                Qset.add(i); acc += float(be[i])
            Rh = (max(reg, key=lambda i: be[i]),)
            # only the context before the question sentence is eligible; copies of the question tokens the
            # '?' reads (the subject's own context mention) are protected
            ends = [i for i in reg if any(c in lm.tok.decode([ids[i]]) for c in ".!?")]
            qstart = max(ends) + 1 if ends else reg[0]
            qids = {ids[i] for i in Qset}
            free = [i for i in reg if i < qstart and i not in Qset and ids[i] not in qids]
            join = lambda t: pred[t] >= SPAN_PRED or p_next[t] >= SPAN_PNEXT
            cands, covered = [], set()
            for seed in sorted(free, key=lambda i: -s2[i]):
                if len(cands) == 2:
                    break
                if seed in covered:
                    continue
                sp = [seed]
                while sp[0] - 1 in free and sp[0] - 1 not in covered and join(sp[0]):
                    sp.insert(0, sp[0] - 1)
                while sp[-1] + 1 in free and sp[-1] + 1 not in covered and join(sp[-1] + 1):
                    sp.append(sp[-1] + 1)
                cands.append(sp)
                covered |= set(sp)
            gated = p_star < tau
            orig = greedy_ids(lm, ids)[1]
            rec = {k: it.get(k) for k in ("qid", "kind", "cond", "target", "r_qid", "rel", "subj", "partner",
                                          "question", "aliases", "p_aliases", "obj_R", "obj_P")}
            rec.update(orig=orig, t_star=lm.tok.decode([t_star]), p_star=round(p_star, 4), gated=gated,
                       subject_span=lm.tok.decode([ids[i] for i in Rh]),
                       candidates=[lm.tok.decode([ids[i] for i in s]) for s in cands], recomputes=0)
            # ---- Stage 2: candidate removals from layer 16 (gated: both; A2 needs the top one anyway)
            trials = []
            for k, S in enumerate(cands):
                if k == 1 and not gated:
                    break
                tt, pp = first_dist(ids, list(S), list(range(max(S) + 1, T)))
                rec["recomputes"] += 1
                p_orig_t = float(z.softmax(-1)[tt])
                trials.append({"span": rec["candidates"][k], "S": list(S), "t1": tt, "p1": pp, "p_orig_t1": p_orig_t,
                               "accept": tt != t_star and pp > p_star and p_orig_t >= PLAUS * p_star})
            rec["trials"] = [{k: v for k, v in x.items() if k != "S"} for x in trials]
            answers = {}

            def ans_for(x):
                key = (tuple(x["S"]), x["t1"])
                if key not in answers:
                    answers[key] = blocked_answer(ids, x["S"], x["t1"])
                return answers[key]
            acc = [x for x in trials if x["accept"]]
            rec["M"] = ans_for(max(acc, key=lambda x: x["p1"])) if gated and acc else orig
            rec["M_span"] = max(acc, key=lambda x: x["p1"])["span"] if gated and acc else None
            rec["A1"] = ans_for(trials[0]) if gated and trials else orig
            rec["A2"] = ans_for(trials[0]) if trials and trials[0]["accept"] else orig
            # label side only: does the model know the target alone? (gold question; cached per target)
            if it["kind"] == "natural":
                if it["r_qid"] not in solo:
                    solo[it["r_qid"]] = greedy_ids(lm, lm.encode(lm.answer_prompt(it["question"]))[0])[1]
                rec["solo"] = solo[it["r_qid"]]
            rec["seconds"] = round(time.time() - t1, 2)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_report(args):
    from common import alias_match, is_non_answer, normalize, read_jsonl
    import p2_selfread as P2
    rs, seen = [], set()
    for i in range(16):
        p = f"{args.results}.shard{i}"
        if os.path.exists(p):
            for r in read_jsonl(p):
                if r["qid"] not in seen:
                    seen.add(r["qid"]); rs.append(r)
    meta = json.load(open(args.items + ".meta.json"))
    ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
    for r in rs:
        r["c0"] = ok(r["orig"], r)
        if r["kind"] == "natural":
            r["known"] = ok(r["solo"], r)
            r["over"] = (alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"]))
            r["cat"] = ("unknown target" if not r["known"] else "overshadowed" if r["over"] else
                        "right" if r["c0"] else "other wrong")
        else:
            r["cat"] = f"context {r['cond']}"
    rng = np.random.default_rng(0)
    meth = {"M: gate + 2 candidates + acceptance (pre-specified)": "M",
            "A1: gate + top candidate, no acceptance": "A1", "A2: no gate, top candidate + acceptance": "A2"}

    def eff(rows, key):
        if not rows:
            nan = float("nan")
            return dict(fx=0, bk=0, net=nan, net_ci=(nan, nan), br=nan, br_ci=(nan, nan))
        d = np.array([int(ok(r[key], r)) - int(r["c0"]) for r in rows], float)
        right = np.array([r["c0"] for r in rows])
        by = defaultdict(list)
        for i, r in enumerate(rows):
            by[r["target"]].append(i)
        ts = sorted(by)
        nets, brs = [], []
        for _ in range(2000):
            idx = np.concatenate([by[t] for t in rng.choice(ts, len(ts))])
            nets.append(100 * d[idx].mean())
            rr = right[idx]
            brs.append((d[idx][rr] < 0).mean() if rr.any() else np.nan)
        return dict(fx=int((d > 0).sum()), bk=int((d < 0).sum()), net=100 * d.mean(),
                    net_ci=np.nanpercentile(nets, [2.5, 97.5]),
                    br=(d[right] < 0).mean() if right.any() else np.nan, br_ci=np.nanpercentile(brs, [2.5, 97.5]))

    cats = Counter(r["cat"] for r in rs)
    nat = [r for r in rs if r["kind"] == "natural"]
    known = [r for r in nat if r["known"]]
    gng = [r for r in known if r["cat"] in ("overshadowed", "right")]
    pi = cats["overshadowed"] / max(1, len(gng))
    L = ["# Confirmatory test: internals-based single-prompt method M (Qwen3.5-27B)\n",
         f"Fresh data: {len(nat)} natural high-ratio pairs on {len({r['target'] for r in nat})} targets used in no "
         f"earlier run, plus helpful-context prompts on {meta['n_context_targets']} fresh targets. Categories: "
         f"{dict(cats)}. Gate threshold p* < {meta['tau_conf']:.3f}. Design and criteria fixed before the run "
         "(see p8_method.py).\n",
         "## Stage 1 behaviour\n",
         "| group | n | gated (low confidence) | a removal accepted | accepted span is the partner |",
         "|---|---|---|---|---|"]
    for c in ("overshadowed", "right", "other wrong", "unknown target", "context B", "context E", "context F"):
        xs = [r for r in rs if r["cat"] == c]
        if not xs:
            continue
        acc = [r for r in xs if r["M_span"]]
        isp = sum(bool(r["M_span"]) and normalize(r["M_span"]) == normalize(r["partner"]) for r in acc)
        L.append(f"| {c} | {len(xs)} | {sum(r['gated'] for r in xs)} | {len(acc)} | {isp}/{len(acc)} |")
    for title, rows, note in (
            ("Primary: known-target pairs (partner-answer errors + right drafts)", gng, f"π = {pi:.1%}."),
            ("Secondary: all known-target pairs", known, ""),
            ("Secondary: all natural pairs, unknown targets included", nat, "")):
        L += [f"\n## {title}\n", f"n = {len(rows)}. {note} Net per 100 = 100 × (fixed − broken) / n; 95% CIs resample targets.\n",
              "| method | fixed | broken | net per 100 (95% CI) |", "|---|---|---|---|"]
        for name, key in meth.items():
            e = eff(rows, key)
            L.append(f"| {name} | {e['fx']} | {e['bk']} | {e['net']:+.2f} ({e['net_ci'][0]:+.2f} to {e['net_ci'][1]:+.2f}) |")
        if rows is gng:
            e = eff(rows, "M")
            L.append(f"\n**Criterion 1 (CI lower bound > 0): {'MET' if e['net_ci'][0] > 0 else 'NOT MET'}** "
                     f"(lower bound {e['net_ci'][0]:+.2f}; upper limit for any method {100 * pi:+.2f}).")
    L += ["\n## Helpful context: does M break right answers?\n",
          "| condition | method | right before | broken | break rate (95% CI) |", "|---|---|---|---|---|"]
    verdict = []
    for c in ("B", "E", "F"):
        xs = [r for r in rs if r["cat"] == f"context {c}"]
        for name, key in meth.items():
            e = eff(xs, key)
            L.append(f"| {c} | {name} | {sum(r['c0'] for r in xs)} | {e['bk']} | {e['br']:.1%} ({e['br_ci'][0]:.1%}–{e['br_ci'][1]:.1%}) |")
            if key == "M":
                verdict.append((c, e["br_ci"][1]))
    L.append("")
    for c, hi in verdict:
        L.append(f"- **Criterion 2, condition {c}: break-rate upper bound {hi:.1%} → {'PASS' if hi < 0.02 else 'FAIL'}**")
    g = [r for r in rs]
    L += ["\n## Compute\n",
          f"Gated: {sum(r['gated'] for r in g)}/{len(g)} prompts ({np.mean([r['gated'] for r in g]):.0%}). "
          f"Mean partial recomputes per prompt for M: {np.mean([min(len(r['trials']), 2) if r['gated'] else 0 for r in g]):.2f} "
          "(each = layers 16-63 of the positions after the removed span; this implementation reruns the full "
          f"forward, so wall time overstates it). Mean wall seconds per prompt: {np.mean([r['seconds'] for r in g]):.1f}.\n",
          "## Broken right answers under M (first 15)\n",
          "| group | subject | answer | removed span | new answer |", "|---|---|---|---|---|"]
    for r in [r for r in rs if r["c0"] and not ok(r["M"], r)][:15]:
        L.append(f"| {r['cat']} | {P2._esc(r['subj'])} | {P2._esc(r['orig'])} | {P2._esc(r['M_span'])} | {P2._esc(r['M'])} |")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print(f"[report] wrote {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("build")
    a.add_argument("--out", required=True); a.add_argument("--n-targets", type=int, default=1500)
    a.add_argument("--n-ctx", type=int, default=250)
    a = sp.add_parser("run")
    a.add_argument("--items", required=True); a.add_argument("--out", required=True)
    a.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct"); a.add_argument("--device", default="auto")
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    a.add_argument("--limit", type=int, default=0)
    a = sp.add_parser("report")
    a.add_argument("--results", required=True); a.add_argument("--items", required=True)
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    {"build": cmd_build, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
