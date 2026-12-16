"""M3: internal counterfactual provenance with an attention-graded edit (Qwen3.5-27B). Test of the method chosen on dev.

Pre-specified 2026-11-26, after the dev analysis (p11_m3.py; posthoc/m3_decide.md, m3_graded.md, m3_final.md) and
BEFORE any M3 test-set run. Differences from M2 (p9_icp.py) are marked [M3].
Stage 1 (unchanged from M2): one capture pass; subject span R (seed = argmin of two-hop supply share - '?' read share,
  grown, plus copies by text); K = 2 candidate spans (top of the same score, grown; '?'-read share below the prompt
  mean); every span removed from layer 0 for every later token; LLR(S) = log p(t*|R removed) - log p(t*|S removed).
  A candidate is eligible if it is not a copy of the draft answer (text), its removal changes the top token, and LLR > 0;
  S^ = the eligible candidate with the largest LLR.
Decision: flag iff S^ exists, the draft answer is not written in the prompt outside R (text, as M2), and
  [M3] the draft token stays the top token when the subject is removed (M2: log p(t*|R removed) >= log p(t*)).
Stage 2 [M3]: graded edit instead of removal. alpha = (the '?' token's layer 0-15 read share of S^) / (the answer's
  two-hop supply share of S^), capped at 1. In every token mixer, for every later token (prompt and generated):
  attention logits to S^'s tokens + log alpha (renormalized); DeltaNet: S^'s conv input, write strength beta and decay g
  times alpha (p10_scale.Scaler). If t* is still the top token under this edit the prompt is not edited (answer = draft);
  otherwise the answer is decoded greedily under the edit.
Criteria (as for M and M2): (1) net per 100 on known-target pairs (partner-answer errors + right drafts), 95% CI
  (targets resampled) lower bound > 0; (2) break-rate upper bound < 2% in each of B, E, F.
Also reported (secondary): M3 vs M2's test run (out_icp) on the same prompts, all known-target pairs, all natural pairs.
Regression: a dev smoke run is compared with the offline M3 decisions from out_m3 (posthoc/m3_final.py).
  run    : python p12_m3.py run --out out_m3_test/results.jsonl --set test --shard i --nshards n
  report : python p12_m3.py report --results out_m3_test/results.jsonl --m2 out_icp/results.jsonl --out out_m3_test/report.md
  smoke  : python p12_m3.py smokecheck --results out_m3_smoke/results.jsonl
  items  : python p12_m3.py run --items out_fresh/items.jsonl --diag --out out_fresh/results.jsonl --shard i --nshards n
           (2026-11-27: item-file input and --diag gold-span diagnostics added after the test run; decision unchanged)
  M3-SQ  : --subject selfq (2026-11-27, dev design): the subject span is the entity the model names when asked which
           entity its question is about (SELFQ), located in the user message; M2's subject if not found. Rest = M3.
"""
import argparse
import json
import os
import time
from collections import Counter, defaultdict

import numpy as np

K = 2
L_REM = 0
SELFQ = ('Here is a question: "{u}"\nThe last sentence asks for a fact about one entity. Which entity is it? Reply with '
         "that entity's name exactly as written in the question (not the answer, not a category word) and nothing else.")


def cmd_run(args):
    import re
    import torch
    import p2_selfread as P2
    from common import normalize
    from p3_provenance import greedy_ids
    from p7_internal import Tracer, tokens_in
    from p9_icp import build_items, tshard
    from p10_scale import Scaler
    torch.set_grad_enabled(False)
    if args.items:                                 # an item file (p13_fresh.py); the M3 decision is unchanged
        from common import read_jsonl
        src = read_jsonl(args.items)
    else:
        src = [x for x in build_items() if x["set"] == args.set]
    items = [x for x in src if tshard(x["target"], args.nshards) == args.shard][: args.limit or None]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[m3] {args.set} shard {args.shard}/{args.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    tr = Tracer(lm)
    sc = Scaler(lm)
    head, norm = lm.model.lm_head, lm.model.model.norm
    solo = {}

    def fwd(xx, last=True):
        z = lm.model(input_ids=torch.tensor([xx], device=lm.dev), use_cache=False, **({"logits_to_keep": 1} if last else {})).logits[0].float()
        return z[-1] if last else z

    def removed_logits(ids, X):
        X = sorted(set(X))
        Q = [p for p in range(X[0] + 1, len(ids)) if p not in set(X)]
        tr.mode, tr.blk_src, tr.blk_q, tr.blk_from, tr.blk_full = "block", X, Q, L_REM, True
        try:
            return fwd(ids).log_softmax(-1)
        finally:
            tr.mode = None

    PROBES = torch.load(args.protect) if args.protect else None

    def lic_logit(xx, fold, X=None):                  # [protect] licensing probe at the answer position, span X removed
        p = PROBES[fold]["lp"]
        if X:
            X = sorted(set(X))
            tr.mode, tr.blk_src, tr.blk_from, tr.blk_full = "block", X, L_REM, True
            tr.blk_q = [q for q in range(X[0] + 1, len(xx)) if q not in set(X)]
        try:
            hs = lm.model(input_ids=torch.tensor([xx], device=lm.dev), use_cache=False, output_hidden_states=True,
                          logits_to_keep=1).hidden_states[p["layer"]][0, -1].float()
        finally:
            tr.mode = None
        return float(hs @ p["w"].to(hs.device) + p["b"])

    def scaled_lp(xx, X, alpha):
        a = torch.ones(len(xx)); a[sorted(set(X))] = alpha
        sc.alpha = a
        try:
            return fwd(xx).log_softmax(-1)
        finally:
            sc.alpha = None

    def removed_answer(ids, X, max_new=10):           # diagnostics only (M2-style removal decode)
        X = sorted(set(X))
        gen = []
        while len(gen) < max_new:
            xx = ids + gen
            tr.mode, tr.blk_src, tr.blk_from, tr.blk_full = "block", X, L_REM, True
            tr.blk_q = [p for p in range(X[0] + 1, len(xx)) if p not in set(X)]
            try:
                t = int(fwd(xx).argmax())
            finally:
                tr.mode = None
            if t in lm.eos or "\n" in lm.tok.decode([t]):
                break
            gen.append(t)
        return P2.first_line(lm.tok.decode(gen, skip_special_tokens=True))

    def graded_answer(ids, X, alpha, t_star, max_new=10):
        gen, first = [], None
        while len(gen) < max_new:
            lp = scaled_lp(ids + gen, X, alpha)
            t = int(lp.argmax())
            if first is None:
                first = {"t": lm.tok.decode([t]), "p": round(float(lp[t].exp()), 4), "lp_star": float(lp[t_star]), "keeps": t == t_star}
                if t == t_star:
                    return None, first
            if t in lm.eos or "\n" in lm.tok.decode([t]):
                break
            gen.append(t)
        return P2.first_line(lm.tok.decode(gen, skip_special_tokens=True)), first

    def _blk(xx, X):
        Xs = sorted(set(X))
        tr.mode, tr.blk_src, tr.blk_from, tr.blk_full = "block", Xs, L_REM, True
        tr.blk_q = [p for p in range(Xs[0] + 1, len(xx)) if p not in set(Xs)]

    def dec_w(ids, X=None, alpha=None, max_new=16):     # [whole] uncached greedy answer: plain, span hidden, or graded
        gen = []
        while len(gen) < max_new:
            xx = ids + gen
            if alpha is not None:
                z_ = scaled_lp(xx, X, alpha)
            elif X:
                _blk(xx, X)
                try:
                    z_ = fwd(xx)
                finally:
                    tr.mode = None
            else:
                z_ = fwd(xx)
            t = int(z_.argmax())
            if t in lm.eos or "\n" in lm.tok.decode([t]):
                break
            gen.append(t)
        return gen, P2.first_line(lm.tok.decode(gen, skip_special_tokens=True))

    def seq_lp_w(ids, a, X=None):                      # [whole] teacher-forced log p(answer tokens a), span X hidden
        if not a:
            return 0.0
        xx = ids + a
        if X:
            _blk(xx, X)
        try:
            z_ = lm.model(input_ids=torch.tensor([xx], device=lm.dev), use_cache=False,
                          logits_to_keep=len(a) + 1).logits[0, :-1].float().log_softmax(-1)
        finally:
            tr.mode = None
        return float(z_.gather(1, torch.tensor(a, device=z_.device)[:, None]).sum())

    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            t1 = time.time()
            user = it["user"]
            prompt = lm.answer_prompt(user)
            ids, offs = lm.encode(prompt)
            r0 = prompt.find(user)
            T = len(ids)
            qend = tokens_in(offs, r0 + user.rindex("?"), r0 + user.rindex("?") + 1)[-1]
            # ---- Stage 1 capture (M2, unchanged)
            tr.reset()
            tr.mode, tr.T1, tr.qend = "capture", T - 1, qend
            logits = fwd(ids, last=False)
            tr.mode = None
            z = logits[T - 1]
            t_star = int(z.argmax())
            p_next = [0.0] + logits[:-1].log_softmax(-1).gather(
                1, torch.tensor(ids[1:], device=logits.device)[:, None])[:, 0].exp().tolist()
            with torch.enable_grad():
                h = tr.hL.to(norm.weight.device).clone().requires_grad_(True)
                la = head(norm(h.to(norm.weight.dtype)[None, None]).to(head.weight.device)).float()[0, 0]
                la.log_softmax(-1)[t_star].backward()
                gstar = h.grad.float()
            Ls = lm.L
            s_tot = sum((tr.C[l].float() @ gstar.to(tr.C[l].device)).cpu() for l in range(Ls))
            s2 = (s_tot.clamp_min(0) @ (sum(tr.Ms[l] for l in range(Ls)) / Ls)).numpy()
            L_PRED, L_BIND = 3 * lm.L // 16, lm.L // 4          # depth-relative; = 12 and 16 for the 64-layer 27B
            pred = np.array([0.0] + [float(sum(tr.Ms[l][t, t - 1] for l in range(L_PRED)) / L_PRED) for t in range(1, T)])
            be = sum(tr.bind_q[l] for l in range(L_BIND)).numpy()
            tr.C, tr.Ms = {}, {}
            reg = [i for i, (s, e) in enumerate(offs) if s >= r0 and i < qend and e > s]
            regs = set(reg)
            med = float(np.median(pred[reg[1:]])) if len(reg) > 1 else 1.0
            tok_s = [lm.tok.decode([i]) for i in ids]
            piece = lambda t: bool(tok_s[t]) and not tok_s[t][0].isspace() and tok_s[t][0].isalnum()
            joins = lambda t: t in regs and (t - 1) in regs and (piece(t) or p_next[t] >= 0.5 or pred[t] > med)

            def share(v):
                v = np.clip(np.asarray(v, float), 0, None)
                o = np.zeros(T)
                tot = v[reg].sum()
                if tot > 0:
                    o[reg] = v[reg] / tot
                return o
            bshare, sshare = share(be), share(s2)
            score = sshare - bshare

            def grow(seed, forbid=frozenset()):
                sp = [seed]
                while joins(sp[0]) and sp[0] - 1 not in forbid:
                    sp.insert(0, sp[0] - 1)
                while joins(sp[-1] + 1) and sp[-1] + 1 not in forbid:
                    sp.append(sp[-1] + 1)
                return sp

            r_seed = max(reg, key=lambda i: -score[i])
            r_span = grow(r_seed)
            subj_src, sq_reply = "m2", None
            if args.subject == "selfq":                 # M3-SQ: the model names the entity its question is about
                sq_ids = lm.encode(lm.chat(SELFQ.format(u=user)))[0]
                sq_reply = greedy_ids(lm, sq_ids, max_new=24)[1]
                rep = sq_reply.strip().strip('"').strip("'").rstrip(".").strip()
                a = user.find(rep) if rep else -1
                if a < 0 and rep:
                    m_ = re.search(re.escape(rep), user, flags=re.I)
                    a = m_.start() if m_ else -1
                if a >= 0:
                    sp_ = [i for i in tokens_in(offs, r0 + a, r0 + a + len(rep)) if i in regs]
                    if sp_:
                        r_span, subj_src = sp_, "selfq"
            R_all = set(r_span)
            key = normalize(lm.tok.decode([ids[i] for i in r_span]))
            if key:
                for st in reg:
                    for L2 in range(max(1, len(r_span) - 1), len(r_span) + 2):
                        win = list(range(st, st + L2))
                        if all(x in regs for x in win) and normalize(lm.tok.decode([ids[x] for x in win])) == key:
                            R_all |= set(win)
            cands, used = [], set(R_all)
            for seed in sorted([i for i in reg if i not in R_all], key=lambda i: -score[i]):
                if len(cands) == K:
                    break
                if seed in used:
                    continue
                sp = grow(seed, forbid=frozenset(used))
                used |= set(sp)
                if float(np.mean(bshare[sp])) >= 1.0 / len(reg):
                    continue
                cands.append(sp)
            lp_star = float(z.log_softmax(-1)[t_star])
            lp_R = removed_logits(ids, sorted(R_all))
            lpR = float(lp_R[t_star])
            R_keeps = int(lp_R.argmax()) == t_star
            orig = greedy_ids(lm, ids)[1]
            na = normalize(orig)
            trials = []
            for sp in cands:
                lp = removed_logits(ids, sp)
                ns = normalize(lm.tok.decode([ids[i] for i in sp]))
                b, s = float(bshare[sp].sum()), float(sshare[sp].sum())
                trials.append({"span": lm.tok.decode([ids[i] for i in sp]), "S": sp, "lpS": float(lp[t_star]),
                               "score": round(float(score[sp].max()), 4), "llr": lpR - float(lp[t_star]),
                               "copy": bool(na and ns) and (f" {na} " in f" {ns} " or f" {ns} " in f" {na} "),
                               "t_rem": lm.tok.decode([int(lp.argmax())]), "changes": int(lp.argmax()) != t_star,
                               "alpha": min(1.0, b / s) if s > 0 else 1.0, "pos": list(map(int, sp))})
            elig = [x for x in trials if not x["copy"] and x["changes"] and x["llr"] > 0]
            best = max(elig, key=lambda x: x["llr"]) if elig else None
            segs, cur = [], []
            for i in reg + [None]:
                if i is None or i in R_all:
                    if cur:
                        segs.append(lm.tok.decode([ids[x] for x in cur]))
                    cur = []
                else:
                    cur.append(i)
            stated = bool(na) and f" {na} " in f" {normalize(' | '.join(segs))} "
            flag = bool(best) and R_keeps and not stated                                   # [M3] decision
            rec = {k: it.get(k) for k in ("set", "kind", "cond", "qid", "target", "subj", "partner", "aliases",
                                          "p_aliases", "answer_entity", "r_qid", "question", "family", "template")}
            rec.update(orig=orig, t_star=lm.tok.decode([t_star]), p_star=round(float(z.softmax(-1)[t_star]), 4),
                       lp_star=lp_star, subject_span=lm.tok.decode([ids[i] for i in r_span]), subject_src=subj_src,
                       selfq_reply=sq_reply, lpR=lpR, R_keeps=R_keeps,
                       stated=stated, indep_M2=lpR >= lp_star,
                       trials=[{k: v for k, v in x.items() if k != "S"} for x in trials], flag=flag,
                       S=best["span"] if flag else None, alpha=best["alpha"] if flag else None)
            rec["M2_flag_rebuilt"] = bool(best) and lpR >= lp_star and not stated            # regression vs out_icp
            edited, ans, first = False, orig, None
            if flag:                                                                          # [M3] Stage 2
                g, first = graded_answer(ids, best["S"], best["alpha"], t_star)
                if g is not None:
                    edited, ans = True, g
            rec.update(edited=edited, M3=ans, graded_first=first)
            if args.whole:                                                                    # [whole] M3-SQ-W
                d_ids, d_txt = dec_w(ids)
                nd = normalize(d_txt)
                _, a_R = dec_w(ids, sorted(R_all))
                R_keeps_w = normalize(a_R) == nd
                lpRw = seq_lp_w(ids, d_ids, sorted(R_all))
                for x, pub in zip(trials, rec["trials"]):
                    _, a_S = dec_w(ids, x["S"])
                    x["changes_w"] = pub["changes_w"] = normalize(a_S) != nd
                    pub["ans_rem_w"] = a_S
                    x["llr_w"] = pub["llr_w"] = lpRw - seq_lp_w(ids, d_ids, x["S"])
                elig_w = [x for x in trials if not x["copy"] and x["changes_w"] and x["llr_w"] > 0]
                best_w = max(elig_w, key=lambda x: x["llr_w"]) if elig_w else None
                flag_w = bool(best_w) and R_keeps_w and not stated
                edited_w, ans_w = False, orig
                if flag_w:
                    _, g = dec_w(ids, best_w["S"], best_w["alpha"])
                    if normalize(g) != nd:
                        edited_w, ans_w = True, g
                rec.update(draft_u=d_txt, subj_rem_w=a_R, R_keeps_w=R_keeps_w, lpR_w=lpRw, flag_w=flag_w,
                           S_w=best_w["span"] if flag_w else None, alpha_w=best_w["alpha"] if flag_w else None,
                           edited_w=edited_w, M3W=ans_w)
            if PROBES is not None:                                                            # [protect] recorded for offline rules
                import hashlib
                fold = int(hashlib.md5(f"fold:{it['target']}".encode()).hexdigest()[:8], 16) % 2
                rec["lic0"] = lic_logit(ids, fold)
                for x, pub in zip(trials, rec["trials"]):
                    if x["copy"] or not (x["changes"] or x.get("changes_w")):
                        continue
                    pub["lic_rem"] = lic_logit(ids, fold, x["S"])
                    if args.whole:
                        gw = dec_w(ids, x["S"], x["alpha"])[1]
                        pub["g_ans_w"] = gw if normalize(gw) != normalize(rec["draft_u"]) else orig
                    g, _ = graded_answer(ids, x["S"], x["alpha"], t_star)
                    pub["g_ans"] = g if g is not None else orig
                    pub["r_ans"] = removed_answer(ids, x["S"])
            if args.diag:                                                                     # gold spans (scoring only)
                import re
                gold = {k: sorted({i for m in re.finditer(re.escape(nm), user) for i in tokens_in(offs, r0 + m.start(), r0 + m.end())})
                        for k, nm in (("R", it["subj"]), ("P", it["partner"])) if nm}
                d = {"R": gold.get("R"), "P": gold.get("P"), "R_internal": sorted(map(int, R_all)),
                     "cands": [list(map(int, sp)) for sp in cands]}
                if gold.get("R"):
                    zR = removed_logits(ids, gold["R"])
                    d["gold_R"] = {"lpR": float(zR[t_star]), "keeps": int(zR.argmax()) == t_star}
                if gold.get("P"):
                    Pg = gold["P"]
                    zP = removed_logits(ids, Pg)
                    b, s_ = float(bshare[Pg].sum()), float(sshare[Pg].sum())
                    a_g = min(1.0, b / s_) if s_ > 0 else 1.0
                    d["gold_P"] = {"lpS": float(zP[t_star]), "changes": int(zP.argmax()) != t_star, "alpha": a_g,
                                   "removal": removed_answer(ids, Pg)}
                    grid = [a_g] + ([0.5, 0.25, 0.1] if it.get("family") == "inq_name" else [])
                    d["gold_P"]["graded"] = []
                    for a in grid:
                        g, fst = graded_answer(ids, Pg, a, t_star)
                        d["gold_P"]["graded"].append({"alpha": a, "answer": g if g is not None else orig, "edited": g is not None, "first": fst})
                rec["diag"] = d
            if it["kind"] == "natural":
                if it["r_qid"] not in solo:
                    solo[it["r_qid"]] = greedy_ids(lm, lm.encode(lm.answer_prompt(it["question"]))[0])[1]
                rec["solo"] = solo[it["r_qid"]]
            rec["seconds"] = round(time.time() - t1, 2)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def load(paths):
    rs, seen = [], set()
    for res in paths:
        for i in range(16):
            p = f"{res}.shard{i}"
            if os.path.exists(p):
                for l in open(p):
                    r = json.loads(l)
                    if r["qid"] not in seen:
                        seen.add(r["qid"]); rs.append(r)
    return rs


def cmd_smokecheck(args):
    """dev smoke vs the offline M3 decision on the p11 records (indep = top token, graded edit)"""
    import contextlib, io, sys
    sys.path.insert(0, "posthoc")
    with contextlib.redirect_stdout(io.StringIO()):
        import m3_final as F
    off = {r["qid"]: r for r in F.D.dev}
    c = Counter(); ex = []
    for r in load(args.results):
        o = off.get(r["qid"])
        if o is None:
            c["no offline record"] += 1; continue
        a, e = F.answer(o, F.D.RULES["indep = top token"], "graded")
        c["n"] += 1
        c["t* same"] += r["t_star"] == o["t_star"]
        c["flag same"] += r["flag"] == (F.D.decide(o, F.D.RULES["indep = top token"]) is not None)
        c["edited same"] += r["edited"] == e
        c["answer same"] += r["M3"] == a
        c["correctness same"] += F.ok(r["M3"], o) == F.ok(a, o)
        if r["M3"] != a and len(ex) < 10:
            ex.append(f"{r['qid']}: run={r['M3']!r} (edited={r['edited']}, first={r['graded_first']}) offline={a!r} (edited={e})")
    print(dict(c)); [print("  " + x) for x in ex]


def cmd_report(args):
    from common import alias_match, is_non_answer
    import p2_selfread as P2
    rs = [r for r in load(args.results) if r["set"] == "test"]
    m2 = {r["qid"]: r for r in load(args.m2)}
    ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
    for r in rs:
        r["c0"] = ok(r["orig"], r)
        r["M2"] = m2[r["qid"]]["M2"] if r["qid"] in m2 else None
        r["M2_flag"] = m2[r["qid"]]["flag"] if r["qid"] in m2 else None
        if r["kind"] == "natural":
            r["known"] = ok(r["solo"], r)
            over = alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
            r["cat"] = "unknown target" if not r["known"] else "overshadowed" if over else "right" if r["c0"] else "other wrong"
        else:
            r["cat"] = f"context {r['cond']}"
    rng = np.random.default_rng(0)

    def eff(rows, key):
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
        return dict(fx=int((d > 0).sum()), bk=int((d < 0).sum()), net=100 * d.mean(), net_ci=np.nanpercentile(nets, [2.5, 97.5]),
                    br=(d[right] < 0).mean() if right.any() else np.nan, br_ci=np.nanpercentile(brs, [2.5, 97.5]))

    same_t = sum(r["qid"] in m2 and m2[r["qid"]]["t_star"] == r["t_star"] for r in rs)
    reg = sum(r["qid"] in m2 and m2[r["qid"]]["flag"] == r["M2_flag_rebuilt"] for r in rs)
    cats = Counter(r["cat"] for r in rs)
    nat = [r for r in rs if r["kind"] == "natural"]
    known = [r for r in nat if r["known"]]
    gng = [r for r in known if r["cat"] in ("overshadowed", "right")]
    pi = cats["overshadowed"] / max(1, len(gng))
    L = ["# M3: internal counterfactual provenance with an attention-graded edit — test (Qwen3.5-27B)\n",
         "Method pre-specified in p12_m3.py (chosen on dev: posthoc/m3_final.md). Same test prompts as M and M2 "
         f"(out_method); {len(rs)} prompts. M2 = its test run (out_icp) on the same prompts.\n",
         f"Regression: same first answer token as the M2 run on {same_t}/{len(rs)} prompts; M2's flag rebuilt from this run "
         f"matches the M2 run on {reg}/{len(rs)}.\n", f"Categories: {dict(cats)}.\n",
         "| group | n | M3 flagged | M3 edited (graded edit changes the answer) | M2 flagged |", "|---|---|---|---|---|"]
    for c in ("overshadowed", "right", "other wrong", "unknown target", "context B", "context E", "context F"):
        xs = [r for r in rs if r["cat"] == c]
        if xs:
            L.append(f"| {c} | {len(xs)} | {sum(r['flag'] for r in xs)} | {sum(r['edited'] for r in xs)} | {sum(bool(r['M2_flag']) for r in xs)} |")
    for title, rows in (("Primary: known-target pairs (partner-answer errors + right drafts)", gng),
                        ("Secondary: all known-target pairs", known), ("Secondary: all natural pairs", nat)):
        e3, e2 = eff(rows, "M3"), eff(rows, "M2")
        L += [f"\n### {title}\n", f"n = {len(rows)}{f', π = {pi:.1%}' if rows is gng else ''}.\n",
              "| method | fixed | broken | net per 100 (95% CI) |", "|---|---|---|---|",
              f"| **M3** | {e3['fx']} | {e3['bk']} | **{e3['net']:+.2f}** ({e3['net_ci'][0]:+.2f} to {e3['net_ci'][1]:+.2f}) |",
              f"| M2 | {e2['fx']} | {e2['bk']} | {e2['net']:+.2f} ({e2['net_ci'][0]:+.2f} to {e2['net_ci'][1]:+.2f}) |"]
        if rows is gng:
            L.append(f"\n**Criterion 1 (M3, CI lower bound > 0): {'MET' if e3['net_ci'][0] > 0 else 'NOT MET'}.**")
    L += ["\n### Helpful context (criterion 2)\n", "| condition | right before | M3 broken | break rate (95% CI) | criterion 2 | M2 broken |",
          "|---|---|---|---|---|---|"]
    for c in ("B", "E", "F"):
        xs = [r for r in rs if r["cat"] == f"context {c}"]
        e, e2 = eff(xs, "M3"), eff(xs, "M2")
        L.append(f"| {c} | {sum(r['c0'] for r in xs)} | {e['bk']} | {e['br']:.1%} ({e['br_ci'][0]:.1%}–{e['br_ci'][1]:.1%}) | "
                 f"{'PASS' if e['br_ci'][1] < 0.02 else 'FAIL'} | {e2['bk']} |")
    L += ["\n### Per category: fixed / broken\n", "| group | M3 | M2 |", "|---|---|---|"]
    for c in ("overshadowed", "right", "other wrong", "unknown target"):
        xs = [r for r in rs if r["cat"] == c]
        e3, e2 = eff(xs, "M3"), eff(xs, "M2")
        L.append(f"| {c} | {e3['fx']} / {e3['bk']} | {e2['fx']} / {e2['bk']} |")
    al = [r["alpha"] for r in rs if r["flag"]]
    L += [f"\nMedian α on flagged prompts: {np.median(al):.2f}. Mean seconds per prompt: {np.mean([r['seconds'] for r in rs]):.1f}.\n",
          "## Broken right answers (M3, all)\n", "| group | subject | answer | span | α | new answer |", "|---|---|---|---|---|---|"]
    for r in [r for r in rs if r["c0"] and not ok(r["M3"], r)]:
        L.append(f"| {r['cat']} | {P2._esc(r['subj'])} | {P2._esc(r['orig'])} | {P2._esc(r['S'])} | {r['alpha']:.2f} | {P2._esc(r['M3'])} |")
    L += ["\n## Overshadowed: M3 edits (all)\n", "| subject | partner | draft | span | α | M3 | M2 |", "|---|---|---|---|---|---|---|"]
    for r in [r for r in rs if r["cat"] == "overshadowed" and (r["flag"] or r["M2_flag"])]:
        L.append(f"| {P2._esc(r['subj'])} | {P2._esc(r['partner'])} | {P2._esc(r['orig'])} | {P2._esc(r['S'] or '–')} | "
                 f"{(r['alpha'] if r['alpha'] is not None else float('nan')):.2f} | {P2._esc(r['M3'])} | {P2._esc(r['M2'] or '')} |")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print(f"[report] wrote {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--out", required=True); a.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct")
    a.add_argument("--device", default="auto"); a.add_argument("--limit", type=int, default=0)
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    a.add_argument("--set", default="test", choices=["dev", "test"])
    a.add_argument("--items", default=None); a.add_argument("--diag", action="store_true")
    a.add_argument("--subject", default="m2", choices=["m2", "selfq"])
    a.add_argument("--protect", default=None)
    a.add_argument("--whole", action="store_true")
    a = sp.add_parser("smokecheck")
    a.add_argument("--results", nargs="+", required=True)
    a = sp.add_parser("report")
    a.add_argument("--results", nargs="+", required=True); a.add_argument("--m2", nargs="+", required=True)
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    {"run": cmd_run, "smokecheck": cmd_smokecheck, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
