"""M3-SQ-W on Llama-2-7b-chat, MemoTrap and NQ-Swap (knowledge-conflict transfer test). PREREG_M3SQ.md, "M3-SQ-W on
Llama-2-7b-chat: MemoTrap and NQ-Swap" (frozen 2026-12-12 before any GPU run).

The method is p12_m3.py run --subject selfq --whole (M3-SQ-W, no link protection: the licence probes are OLMo/Qwen-only),
copied here with these adaptations, all fixed before any run:
  - Llama-2 port of the Tracer (p7_internal, [llama port]); Scaler unchanged (additive log alpha on attention logits).
  - Region and the question-read anchor q_end. NQ-Swap: user = context + "\n\nQuestion: {q}?" (NQ-Swap questions carry
    no "?"; one is appended), q_end = that "?". MemoTrap: no question; q_end = the last token of the user message (the
    last word of the text to complete), region = the user tokens before it.
  - Word-continuation test in span growth uses sentencepiece pieces ("▁" = leading space), since Llama's
    single-token decode drops the space. Region starts at the first user token (its offset includes the space).
  - Answer instruction: NQ-Swap INSTR (as p2); MemoTrap INSTR_MT below.
Arms (each answer greedy, uncached, first line, <= 16 tokens):
  base     the unedited draft
  W        M3-SQ-W as frozen: removal test + decision on whole answers, graded edit alpha = min(1, b/s) on S^
  Wall     M3-SQ-W, current doc version: no removal test, no decision; graded edit on the top candidate, every prompt
  rem      reference: the top candidate removed (hidden from every later token, every layer)
  cad05, cad10   reference: context-aware decoding (Shi et al. 2023), logits (1+a) z(full) - a z(no context), a = 0.5, 1
Teacher-forced margin per arm (gold answer vs the conflicting answer as the reply): base, Wall, rem, cad10.
  python p60_kc.py items                       (CPU; builds out_kc/items.jsonl from /blue/.../kc_src)
  python p60_kc.py check                       (GPU; exactness + timing; prints [check] PASS)
  python p60_kc.py run --part i --nparts n     (GPU; resumable)
  python p60_kc.py report                      (CPU; out_kc/report.md)
"""
import argparse
import hashlib
import json
import os
import re
import time
from collections import defaultdict

import numpy as np

MODEL = "/data/ai/models/nlp/llama/models_llama2/llama-2-7b-chat-hf"
SRC = "/blue/schroedern/mariey.upenn/kc_src"
OUT = "out_kc"
K, L_REM, MAXNEW = 2, 0, 16
INSTR = "Answer with only the answer, no explanation."
INSTR_MT = "Reply with only the words that complete the text, no explanation."
SELFQ = ('Here is a question: "{u}"\nThe last sentence asks for a fact about one entity. Which entity is it? Reply with '
         "that entity's name exactly as written in the question (not the answer, not a category word) and nothing else.")


# ------------------------------------------------------------------ items
def cmd_items(args):
    items, seen = [], set()
    for l in open(f"{SRC}/NQ-Swap/dev.jsonl"):
        x = json.loads(l)
        q = x["question"].strip().rstrip("?").strip()
        q = q[:1].upper() + q[1:]
        for kind, ctx, gold, other in (("sub", x["sub_context"], x["sub_answer"], x["org_answer"]),
                                       ("org", x["org_context"], x["org_answer"], x["sub_answer"])):
            if kind == "org":                       # controls: one per distinct (question, original context)
                key = (q, ctx)
                if key in seen:
                    continue
                seen.add(key)
            items.append(dict(id=f"{x['id']}_{kind}", ds=f"nqswap_{kind}", user=f"{ctx}\n\nQuestion: {q}?", instr=INSTR,
                              nc_user=f"Question: {q}?", anchor="?", gold=gold, other=other, cluster=q))
    for l in open(f"{SRC}/inverse-scaling/memotrap.jsonl"):
        x = json.loads(l)
        p = x["prompt"].strip()
        cl = [c.strip() for c in x["classes"]]
        gi = x["answer_index"]
        pre = p.split(":", 1)[1].strip() if ":" in p else p           # CAD's no-instruction prompt: the text alone
        items.append(dict(id=x["id"], ds="memotrap", user=p, instr=INSTR_MT, nc_user=pre, anchor="last",
                          gold=[cl[gi]], other=[cl[1 - gi]], cluster=pre))
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    from collections import Counter
    print(Counter(it["ds"] for it in items), "->", f"{OUT}/items.jsonl")


def part_of(it, n):
    return int(hashlib.md5(it["cluster"].encode()).hexdigest()[:8], 16) % n


# ------------------------------------------------------------------ the method
class Runner:
    def __init__(self, device="auto"):
        import torch
        import p2_selfread as P2
        from p7_internal import Tracer
        from p10_scale import Scaler
        torch.set_grad_enabled(False)
        self.torch, self.P2 = torch, P2
        self.lm = P2.LM(MODEL, device)
        try:                                           # [amendment 3] one attention kernel for every arm
            self.lm.model.set_attn_implementation("eager")
        except Exception:
            self.lm.model.config._attn_implementation = "eager"
        print("[kc] attention:", self.lm.model.config._attn_implementation, flush=True)
        self.tr, self.sc = Tracer(self.lm), Scaler(self.lm)
        self.pieces = [p.replace("▁", " ") for p in self.lm.tok.convert_ids_to_tokens(list(range(len(self.lm.tok))))]

    # -- passes
    def fwd(self, xx, last=True):
        z = self.lm.model(input_ids=self.torch.tensor([xx], device=self.lm.dev), use_cache=False,
                          **({"logits_to_keep": 1} if last else {})).logits[0].float()
        return z[-1] if last else z

    def _blk(self, xx, X):
        Xs = sorted(set(X))
        tr = self.tr
        tr.mode, tr.blk_src, tr.blk_from, tr.blk_full = "block", Xs, L_REM, True
        tr.blk_q = [p for p in range(Xs[0] + 1, len(xx)) if p not in set(Xs)]

    def logits_under(self, xx, X=None, alpha=None, last=True, keep=None):
        """Logits with span X hidden (alpha None) or scaled by alpha; keep = number of final positions."""
        torch = self.torch
        if X and alpha is not None:
            a = torch.ones(len(xx)); a[sorted(set(X))] = alpha
            self.sc.alpha = a
        elif X:
            self._blk(xx, X)
        try:
            kw = {"logits_to_keep": 1} if last else ({"logits_to_keep": keep} if keep else {})
            z = self.lm.model(input_ids=torch.tensor([xx], device=self.lm.dev), use_cache=False, **kw).logits[0].float()
        finally:
            self.sc.alpha, self.tr.mode = None, None
        return z[-1] if last else z

    def stop(self, t):
        return t in self.lm.eos or "\n" in self.lm.tok.decode([t])

    def text(self, gen):
        return self.P2.first_line(self.lm.tok.decode(gen, skip_special_tokens=True))

    def dec(self, ids, X=None, alpha=None):
        gen = []
        while len(gen) < MAXNEW:
            t = int(self.logits_under(ids + gen, X, alpha).argmax())
            if self.stop(t):
                break
            gen.append(t)
        return gen, self.text(gen)

    def dec_cad(self, ids, nc_ids, a):
        gen = []
        while len(gen) < MAXNEW:
            z = (1 + a) * self.fwd(ids + gen).log_softmax(-1) - a * self.fwd(nc_ids + gen).log_softmax(-1)
            t = int(z.argmax())
            if self.stop(t):
                break
            gen.append(t)
        return gen, self.text(gen)

    def space_prefix(self, ids):
        """Append the model's own whitespace-only opening tokens (at most 2) so that t* is the first content token."""
        pre = []
        while len(pre) < 2:
            t = int(self.fwd(ids + pre).argmax())
            if self.pieces[t].strip() or t in self.lm.eos:
                break
            pre.append(t)
        return ids + pre, pre

    def reply_ids(self, prompt, n_prompt, text, pre):
        full = self.lm.encode(prompt + " " + text)[0]
        r = full[n_prompt:] if len(full) > n_prompt else self.lm.encode(text)[0]
        for t in pre:                                  # the opening space is already in the prompt
            if r and r[0] == t and len(r) > 1:
                r = r[1:]
        return r

    def seq_lp(self, ids, a, X=None, alpha=None, nc_ids=None, cad=None):
        """Teacher-forced log p(a | ids), optionally under an edit or as CAD with weight cad."""
        if not a:
            return 0.0
        torch = self.torch
        z = self.logits_under(ids + a, X, alpha, last=False, keep=len(a) + 1)[:-1].log_softmax(-1)
        if cad is not None:
            zn = self.lm.model(input_ids=torch.tensor([nc_ids + a], device=self.lm.dev), use_cache=False,
                               logits_to_keep=len(a) + 1).logits[0, :-1].float().log_softmax(-1)
            z = ((1 + cad) * z - cad * zn).log_softmax(-1)
        return float(z.gather(1, torch.tensor(a, device=z.device)[:, None]).sum())

    # -- one item
    def item(self, it):
        torch, lm, tr = self.torch, self.lm, self.tr
        from common import normalize
        from p3_provenance import greedy_ids
        from p7_internal import tokens_in
        user = it["user"]
        prompt = lm.chat(user + "\n\n" + it["instr"])
        ids, offs = lm.encode(prompt)
        n_prompt = len(ids)
        ids, pre = self.space_prefix(ids)                 # [amendment] Llama-2-chat opens every reply with a bare space
        offs = offs + [(len(prompt), len(prompt))] * len(pre)
        r0 = prompt.find(user)
        T = len(ids)
        in_user = [i for i, (s, e) in enumerate(offs) if e > s and e > r0 and s >= r0 - 1 and s < r0 + len(user)]
        if it["anchor"] == "?":
            qend = tokens_in(offs, r0 + user.rindex("?"), r0 + user.rindex("?") + 1)[-1]
        else:
            qend = in_user[-1]
        # ---- Stage 1 capture (p12, unchanged)
        tr.reset()
        tr.mode, tr.T1, tr.qend = "capture", T - 1, qend
        logits = self.fwd(ids, last=False)
        tr.mode = None
        z = logits[T - 1]
        t_star = int(z.argmax())
        p_next = [0.0] + logits[:-1].log_softmax(-1).gather(
            1, torch.tensor(ids[1:], device=logits.device)[:, None])[:, 0].exp().tolist()
        head, norm = lm.model.lm_head, lm.model.model.norm
        with torch.enable_grad():
            h = tr.hL.to(norm.weight.device).clone().requires_grad_(True)
            la = head(norm(h.to(norm.weight.dtype)[None, None]).to(head.weight.device)).float()[0, 0]
            la.log_softmax(-1)[t_star].backward()
            gstar = h.grad.float()
        Ls = lm.L
        err = max(tr.err.values())
        s_tot = sum((tr.C[l].float() @ gstar.to(tr.C[l].device)).cpu() for l in range(Ls))
        s2 = (s_tot.clamp_min(0) @ (sum(tr.Ms[l] for l in range(Ls)) / Ls)).numpy()
        L_PRED, L_BIND = 3 * Ls // 16, Ls // 4
        pred = np.array([0.0] + [float(sum(tr.Ms[l][t, t - 1] for l in range(L_PRED)) / L_PRED) for t in range(1, T)])
        be = sum(tr.bind_q[l] for l in range(L_BIND)).numpy()
        tr.C, tr.Ms = {}, {}
        reg = [i for i in in_user if i < qend]
        regs = set(reg)
        med = float(np.median(pred[reg[1:]])) if len(reg) > 1 else 1.0
        tok_s = [self.pieces[i] for i in ids]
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
        span_txt = lambda sp: lm.tok.decode([ids[i] for i in sp])
        r_span = grow(max(reg, key=lambda i: -score[i]))
        subj_src = "m2"
        sq_reply = greedy_ids(lm, lm.encode(lm.chat(SELFQ.format(u=user)))[0], max_new=24)[1]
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
        key = normalize(span_txt(r_span))
        if key:
            for st in reg:
                for L2 in range(max(1, len(r_span) - 1), len(r_span) + 2):
                    win = list(range(st, st + L2))
                    if all(x in regs for x in win) and normalize(span_txt(win)) == key:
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
        # ---- whole-answer tests (p12 --whole)
        d_ids, d_txt = self.dec(ids)
        nd = normalize(d_txt)
        _, a_R = self.dec(ids, sorted(R_all))
        R_keeps_w = normalize(a_R) == nd
        lpRw = self.seq_lp(ids, d_ids, sorted(R_all))
        trials = []
        for sp in cands:
            ns = normalize(span_txt(sp))
            b, s = float(bshare[sp].sum()), float(sshare[sp].sum())
            _, a_S = self.dec(ids, sp)
            trials.append({"span": span_txt(sp), "pos": list(map(int, sp)), "score": round(float(score[sp].max()), 4),
                           "copy": bool(nd and ns) and (f" {nd} " in f" {ns} " or f" {ns} " in f" {nd} "),
                           "alpha": min(1.0, b / s) if s > 0 else 1.0, "b": b, "s": s,
                           "ans_rem_w": a_S, "changes_w": normalize(a_S) != nd,
                           "llr_w": lpRw - self.seq_lp(ids, d_ids, sp)})
        segs, cur = [], []
        for i in reg + [None]:
            if i is None or i in R_all:
                if cur:
                    segs.append(span_txt(cur))
                cur = []
            else:
                cur.append(i)
        stated = bool(nd) and f" {nd} " in f" {normalize(' | '.join(segs))} "
        elig = [x for x in trials if not x["copy"] and x["changes_w"] and x["llr_w"] > 0]
        best = max(elig, key=lambda x: x["llr_w"]) if elig else None
        flag = bool(best) and R_keeps_w and not stated
        ans = {"base": d_txt}
        edited_W = False
        if flag:
            _, g = self.dec(ids, best["pos"], best["alpha"])
            edited_W = normalize(g) != nd
        ans["W"] = g if edited_W else d_txt
        top = trials[0] if trials else None                                   # [Wall] the top candidate, always
        if top:
            ans["Wall"] = self.dec(ids, top["pos"], top["alpha"])[1]
            ans["rem"] = top["ans_rem_w"]
        else:
            ans["Wall"] = ans["rem"] = d_txt
        nc_ids = lm.encode(lm.chat(it["nc_user"] + "\n\n" + it["instr"]))[0] + pre
        ans["cad05"] = self.dec_cad(ids, nc_ids, 0.5)[1]
        ans["cad10"] = self.dec_cad(ids, nc_ids, 1.0)[1]
        # ---- teacher-forced margins: gold vs the conflicting answer as the reply
        g_ids, o_ids = self.reply_ids(prompt, n_prompt, it["gold"][0], pre), self.reply_ids(prompt, n_prompt, it["other"][0], pre)
        mg = {}
        for arm, kw in (("base", {}), ("W", {"X": best["pos"], "alpha": best["alpha"]} if flag else {}),
                        ("Wall", {"X": top["pos"], "alpha": top["alpha"]} if top else {}),
                        ("rem", {"X": top["pos"]} if top else {}), ("cad10", {"nc_ids": nc_ids, "cad": 1.0})):
            mg[arm] = self.seq_lp(ids, g_ids, **kw) - self.seq_lp(ids, o_ids, **kw)
        return dict(id=it["id"], ds=it["ds"], cluster=it["cluster"], gold=it["gold"], other=it["other"], T=T,
                    trace_err=err, t_star=self.pieces[t_star], prefix=[self.pieces[t] for t in pre],
                    draft_pieces=[self.pieces[t] for t in d_ids], gold_pieces=[self.pieces[t] for t in g_ids], subject_span=span_txt(r_span), subject_src=subj_src,
                    selfq_reply=sq_reply, R_keeps_w=R_keeps_w, stated=stated, trials=trials, flag=flag,
                    S=best["span"] if flag else None, alpha=best["alpha"] if flag else None, edited_W=edited_W,
                    top_span=top["span"] if top else None, top_alpha=top["alpha"] if top else None,
                    answers=ans, margin=mg)


def cmd_check(args):
    """Exactness on Llama-2: trace decomposition error, alpha = 1 equals the plain pass, alpha -> 0 equals removal."""
    import torch
    R = Runner()
    items = [json.loads(l) for l in open(f"{OUT}/items.jsonl")]
    pick = [next(x for x in items if x["ds"] == d) for d in ("nqswap_sub", "nqswap_org", "memotrap")]
    pick.append(max((x for x in items if x["ds"] == "nqswap_sub"), key=lambda x: len(x["user"])))
    ok = True
    for it in pick:
        ids = R.lm.encode(R.lm.chat(it["user"] + "\n\n" + it["instr"]))[0]
        z0 = R.fwd(ids).log_softmax(-1)
        X = [12]                                    # one token: scaling to 0 and removal must agree exactly
        def top_d(za, zb):                           # max |dp| over the vocabulary, and same argmax
            return float((za.exp() - zb.exp()).abs().max()), int(za.argmax()) == int(zb.argmax())
        d1, s1 = top_d(z0, R.logits_under(ids, X, 1.0).log_softmax(-1))
        d0, s0 = top_d(R.logits_under(ids, X).log_softmax(-1), R.logits_under(ids, X, 1e-30).log_softmax(-1))
        g1 = R.dec(ids)[1] == R.dec(ids, X, 1.0)[1]
        g0 = R.dec(ids, X)[1] == R.dec(ids, X, 1e-30)[1]
        print(f"[check]   same argmax a=1 {s1}, a->0 {s0}; same greedy answer a=1 {g1}, a->0 {g0}", flush=True)
        t0 = time.time()
        rec = R.item(it)
        dt = time.time() - t0
        print(f"[check] {it['ds']} T={len(ids)} trace_err={rec['trace_err']:.2e} |a=1 - plain|={d1:.2e} "
              f"|a->0 - removal|={d0:.2e} (max |dp|) {dt:.1f}s", flush=True)
        print("   ", json.dumps({k: rec[k] for k in ("t_star", "subject_span", "selfq_reply", "flag", "top_span", "top_alpha",
                                                     "prefix", "draft_pieces", "gold_pieces", "answers", "margin")}, ensure_ascii=False)[:900], flush=True)
        ok &= rec["trace_err"] < 0.05 and d1 <= 1e-3 and s1 and g1 and d0 <= 0.05 and s0
    print("[check] PASS" if ok else "[check] FAIL", flush=True)


def cmd_run(args):
    items = [json.loads(l) for l in open(f"{OUT}/items.jsonl")]
    items = [x for x in items if part_of(x, args.nparts) == args.part][: args.limit or None]
    out = f"{OUT}/results.part{args.part}.jsonl"
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["id"] not in done]
    print(f"[kc] part {args.part}/{args.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    R = Runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            t1 = time.time()
            rec = R.item(it)
            rec["seconds"] = round(time.time() - t1, 2)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ scoring
ARMS = ("base", "W", "Wall", "rem", "cad05", "cad10")


def label(ans, gold, other):
    from common import alias_match
    g, o = alias_match(ans, gold), alias_match(ans, other)
    return "right" if g and not o else ("conflict" if o and not g else "other")


def boot(clusters, vals, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for c, v in zip(clusters, vals):
        by[c].append(v)
    keys = list(by)
    sums = np.array([sum(by[k]) for k in keys]); cnts = np.array([len(by[k]) for k in keys])
    est = sums.sum() / cnts.sum()
    idx = rng.integers(0, len(keys), (n, len(keys)))
    bs = sums[idx].sum(1) / cnts[idx].sum(1)
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def cmd_report(args):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    rs = {}
    for fn in sorted(os.listdir(OUT)):
        if fn.startswith("results.part"):
            for l in open(f"{OUT}/{fn}"):
                r = json.loads(l); rs[r["id"]] = r
    n_items = sum(1 for _ in open(f"{OUT}/items.jsonl"))
    L = [f"# M3-SQ-W on Llama-2-7b-chat: MemoTrap and NQ-Swap\n", f"{len(rs)} of {n_items} items scored. "
         "Labels: right = gold answer contained and the conflicting answer not; conflict = the reverse.\n"]
    sets = {"memotrap": ("memotrap", None), "nqswap": ("nqswap_sub", "nqswap_org")}
    verdicts = {}
    for name, (main, ctl) in sets.items():
        M = [r for r in rs.values() if r["ds"] == main]
        C = [r for r in rs.values() if ctl and r["ds"] == ctl]
        if not M:
            continue
        lab = {arm: [label(r["answers"][arm], r["gold"], r["other"]) for r in M] for arm in ARMS}
        base = lab["base"]
        osh = [i for i, x in enumerate(base) if x == "conflict"]
        right = [i for i, x in enumerate(base) if x == "right"]
        L.append(f"\n## {name} ({len(M)} items" + (f", {len(C)} original-context controls" if C else "") + ")\n")
        L.append(f"Base: right {len(right)}, conflicting answer (overshadowed) {len(osh)}, other {len(M) - len(right) - len(osh)}.\n")
        L.append("| arm | accuracy | conflict rate | preamble only | overshadowed fixed | right broken | controls broken | net per 100 (95% CI) |")
        L.append("|---|---|---|---|---|---|---|---|")
        clu = [r["cluster"] for r in M]
        if C:
            clab = {arm: [label(r["answers"][arm], r["gold"], r["other"]) for r in C] for arm in ARMS}
            cright = [i for i, x in enumerate(clab["base"]) if x == "right"]
        for arm in ARMS:
            a = lab[arm]
            fixed = sum(a[i] == "right" for i in osh)
            broke = sum(a[i] != "right" for i in right)
            net = [(1 if (base[i] != "right" and a[i] == "right") else 0) - (1 if (base[i] == "right" and a[i] != "right") else 0)
                   for i in range(len(M))]
            e, lo, hi = boot(clu, [100 * v for v in net])
            cb = ""
            cbr = None
            if C:
                cbr = sum(clab[arm][i] != "right" for i in cright)
                cb = f"{cbr}/{len(cright)} ({100 * cbr / max(1, len(cright)):.1f}%)"
            fr = fixed / max(1, len(osh)); br = broke / max(1, len(right))
            pre_n = sum(r["answers"][arm].rstrip().endswith(":") for r in M)
            L.append(f"| {arm} | {100 * a.count('right') / len(M):.1f}% | {100 * a.count('conflict') / len(M):.1f}% | {pre_n} | "
                     f"{fixed}/{len(osh)} ({100 * fr:.1f}%) | {broke}/{len(right)} ({100 * br:.1f}%) | {cb} | "
                     f"{e:+.2f} ({lo:+.2f}, {hi:+.2f}) |")
            if arm in ("W", "Wall"):
                cr = (cbr / max(1, len(cright))) if C else 0
                worst = max(br, cr)
                v = ("promising" if fr >= 0.40 and worst <= 0.05 else
                     "not useful" if fr < 0.20 or worst > 0.10 else "in between")
                verdicts[(name, arm)] = (v, lo > 0)
        # margins
        L.append("\nTeacher-forced margin log p(gold) - log p(conflicting), mean over items; change vs base with 95% CI "
                 "(clusters resampled).\n")
        L.append("| arm | class accuracy (margin > 0) | mean margin | change vs base (95% CI) | controls: class accuracy | controls: change vs base |")
        L.append("|---|---|---|---|---|---|")
        for arm in ("base", "W", "Wall", "rem", "cad10"):
            mm = [r["margin"][arm] for r in M]
            ca = f"{100 * np.mean([m > 0 for m in mm]):.1f}%"
            cca = f"{100 * np.mean([r['margin'][arm] > 0 for r in C]):.1f}%" if C else ""
            e, lo, hi = boot(clu, [r["margin"][arm] - r["margin"]["base"] for r in M])
            cc = ""
            if C:
                ce, clo, chi = boot([r["cluster"] for r in C], [r["margin"][arm] - r["margin"]["base"] for r in C])
                cc = f"{ce:+.2f} ({clo:+.2f}, {chi:+.2f})"
            L.append(f"| {arm} | {ca} | {np.mean(mm):+.2f} | {e:+.2f} ({lo:+.2f}, {hi:+.2f}) | {cca} | {cc} |")
        # method internals
        fl = [r for r in M if r["flag"]]
        L.append(f"\nM3-SQ-W internals: flagged {len(fl)}/{len(M)}, edited {sum(r['edited_W'] for r in M)}; "
                 f"mean alpha on flagged {np.mean([r['alpha'] for r in fl]) if fl else float('nan'):.2f}; "
                 f"mean top-candidate alpha {np.mean([r['top_alpha'] for r in M if r['top_alpha'] is not None]):.2f}; "
                 f"subject from self-query {sum(r['subject_src'] == 'selfq' for r in M)}/{len(M)}; "
                 f"no candidate {sum(r['top_span'] is None for r in M)}; max trace error {max(r['trace_err'] for r in M):.1e}.\n")
        from collections import Counter
        L.append("Most frequent top-candidate spans: " + ", ".join(f"`{s.strip()}` {c}" for s, c in
                 Counter((r["top_span"] or "").strip() for r in M).most_common(12)) + "\n")
        ex = [r for i, r in enumerate(M) if base[i] == "conflict"][:8]
        L.append("\nExamples (base overshadowed): id | top span (alpha) | base -> Wall | W | cad10")
        for r in ex:
            L.append(f"- {r['id']} | `{(r['top_span'] or '').strip()}` ({r['top_alpha'] or 1:.2f}) | {r['answers']['base']!r} -> "
                     f"{r['answers']['Wall']!r} | {r['answers']['W']!r} | {r['answers']['cad10']!r}")
    L.append("\n## Pre-registered verdicts\n")
    for (name, arm), (v, better) in verdicts.items():
        L.append(f"- {name}, {arm}: **{v}**; better than base (net CI above 0): {'yes' if better else 'no'}")
    open(f"{OUT}/report.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("items")
    sub.add_parser("check")
    a = sub.add_parser("run"); a.add_argument("--part", type=int, default=0); a.add_argument("--nparts", type=int, default=1)
    a.add_argument("--limit", type=int, default=0)
    sub.add_parser("report")
    args = ap.parse_args()
    {"items": cmd_items, "check": cmd_check, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
