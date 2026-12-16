"""M3 development run (dev sets only): M2 (p9_icp.py) Stage 1 with everything recorded that the candidate
improvements need, so decision rules and edits can be compared offline (posthoc/m3_decide.py).

Stage 1 capture, subject span and K=2 candidate spans are M2's, unchanged (regression: M2's decision and answer are
rebuilt exactly from the record). Added per prompt:
  subject removal   top token and its probability (independence as "the draft stays on top without the subject")
  every candidate   top token / probability after removal; if the top token changes: the answer decoded with the
                    span removed, with its first-token probability and mean token log-probability (acceptance:
                    is the edited answer at least as confident as the draft?)
  joint candidate   both candidates removed together (prompts where neither alone changes the answer)
  graded edit       (Phase 2) the span scaled by alpha instead of removed (p10_scale.Scaler; attention to it and its
                    DeltaNet writes times alpha), alpha in GRADED and alpha_att = the question's read share of the
                    span / the answer's read share of it ('?' layer 0-15 reads vs two-hop answer supply; <= 1):
                    top token, its probability and log p(t*)
  draft             mean token log-probability (teacher-forced)
Dev diagnostics as in M2 (gold subject / partner removal), plus the graded edit on the gold partner.
Sets: dev  = M2's dev (out_prov examples + out_ground B/E)
      dev2 = the D1 confirmatory pairs (out_confirm; natural distribution, incl. unknown targets). Their targets are
             disjoint from the M/M2 test set (out_method) and were never used for an internals method. All
             known-target pairs + a fixed 35% of unknown-target pairs.
The M/M2 test set is not read here.
  python p11_m3.py run --out out_m3/results.jsonl --set dev --shard i --nshards n
  python p11_m3.py graded --records out_m3/dev.jsonl --out out_m3/graded_dev.jsonl --set dev --shard i --nshards n
"""
import argparse
import hashlib
import json
import os
import re
import time

import numpy as np

K = 2
L_REM = 0
GRADED = (0.5, 0.25)
UNKNOWN_KEEP = 35


def h100(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % 100


def build_items():
    from common import alias_match, read_jsonl
    from p9_icp import build_items as b9, tid_of
    items = [x for x in b9() if x["set"] == "dev"]
    pairs = {r["qid"]: r for r in read_jsonl("data_gng/pairs.jsonl")}
    for s in range(8):
        p = f"out_confirm/results.jsonl.shard{s}"
        if not os.path.exists(p):
            continue
        for r in read_jsonl(p):
            known = bool(r["solo"]) and alias_match(r["solo"], r["aliases"])
            if not known and h100(r["qid"]) >= UNKNOWN_KEEP:
                continue
            e = pairs[r["qid"]]
            items.append({"set": "dev2", "kind": "natural", "cond": "N", "qid": r["qid"], "target": tid_of(r["qid"]),
                          "user": e["user"], "subj": r["subj"], "partner": r["partner"], "aliases": r["aliases"],
                          "p_aliases": r["p_aliases"], "answer_entity": None, "r_qid": r["r_qid"],
                          "question": r["question"], "solo": r["solo"], "known": known})
    return items


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from common import normalize
    from p3_provenance import greedy_ids
    from p7_internal import Tracer, tokens_in
    from p9_icp import tshard
    from p10_scale import Scaler
    torch.set_grad_enabled(False)
    items = [x for x in build_items() if x["set"] == args.set and tshard(x["target"], args.nshards) == args.shard][: args.limit or None]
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

    def removed_answer(ids, X, max_new=10):
        """M2's Stage 2 decode (span removed for every generated token) + first-token prob and mean token log-prob"""
        X = sorted(set(X))
        gen, lps = [], []
        while len(gen) < max_new:
            xx = ids + gen
            tr.mode, tr.blk_src, tr.blk_from, tr.blk_full = "block", X, L_REM, True
            tr.blk_q = [p for p in range(X[0] + 1, len(xx)) if p not in set(X)]
            try:
                lp = fwd(xx).log_softmax(-1)
            finally:
                tr.mode = None
            t = int(lp.argmax())
            if t in lm.eos or "\n" in lm.tok.decode([t]):
                break
            gen.append(t); lps.append(float(lp[t]))
        return {"answer": P2.first_line(lm.tok.decode(gen, skip_special_tokens=True)), "n_tok": len(gen),
                "lp_mean": float(np.mean(lps)) if lps else None, "lp_sum": float(np.sum(lps)) if lps else None}

    def scaled(ids, X, alpha, t_star):
        a = torch.ones(len(ids)); a[sorted(set(X))] = alpha
        sc.alpha = a
        try:
            lp = fwd(ids).log_softmax(-1)
        finally:
            sc.alpha = None
        t = int(lp.argmax())
        return {"alpha": round(float(alpha), 4), "t": lm.tok.decode([t]), "p": round(float(lp[t].exp()), 4), "lp_star": float(lp[t_star])}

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
            pred = np.array([0.0] + [float(sum(tr.Ms[l][t, t - 1] for l in range(12)) / 12) for t in range(1, T)])
            be = sum(tr.bind_q[l] for l in range(16)).numpy()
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
            ans_ids, orig = greedy_ids(lm, ids)[:2]
            na = normalize(orig)
            if ans_ids:                                        # draft confidence: mean token log-prob, teacher-forced
                lg = fwd(ids + ans_ids, last=False)[T - 1: T - 1 + len(ans_ids)].log_softmax(-1)
                orig_lps = lg.gather(1, torch.tensor(ans_ids, device=lg.device)[:, None])[:, 0].tolist()
            else:
                orig_lps = []

            def trial(sp, name, graded=True):
                lp = removed_logits(ids, sp)
                t = int(lp.argmax())
                ns = normalize(lm.tok.decode([ids[i] for i in sp]))
                copy = bool(na and ns) and (f" {na} " in f" {ns} " or f" {ns} " in f" {na} ")
                b, s = float(bshare[sp].sum()), float(sshare[sp].sum())
                x = {"name": name, "span": lm.tok.decode([ids[i] for i in sp]), "pos": list(map(int, sp)), "lpS": float(lp[t_star]),
                     "score": round(float(score[sp].max()), 4), "llr": lpR - float(lp[t_star]), "copy": copy,
                     "t_rem": lm.tok.decode([t]), "p_rem": round(float(lp[t].exp()), 4), "changes": t != t_star,
                     "bshare": round(b, 4), "sshare": round(s, 4)}
                if x["changes"]:
                    x.update(removed_answer(ids, sp))
                    if graded:
                        a_att = min(1.0, b / s) if s > 0 else 1.0
                        x["graded"] = [scaled(ids, sp, a, t_star) for a in GRADED] + [dict(scaled(ids, sp, a_att, t_star), att=True)]
                return x

            trials = [trial(sp, f"c{i}") for i, sp in enumerate(cands)]
            if len(cands) == 2:
                trials.append(trial(sorted(set(cands[0]) | set(cands[1])), "joint", graded=False))
            segs, cur = [], []
            for i in reg + [None]:
                if i is None or i in R_all:
                    if cur:
                        segs.append(lm.tok.decode([ids[x] for x in cur]))
                    cur = []
                else:
                    cur.append(i)
            rest = normalize(" | ".join(segs))
            stated = bool(na) and f" {na} " in f" {rest} "
            tR = int(lp_R.argmax())
            rec = {k: it.get(k) for k in ("set", "kind", "cond", "qid", "target", "subj", "partner", "aliases", "p_aliases",
                                          "answer_entity", "r_qid", "question", "solo", "known")}
            rec.update(orig=orig, t_star=lm.tok.decode([t_star]), p_star=round(float(z.softmax(-1)[t_star]), 4), lp_star=lp_star,
                       orig_lp_mean=float(np.mean(orig_lps)) if orig_lps else None, orig_n_tok=len(orig_lps),
                       subject_span=lm.tok.decode([ids[i] for i in r_span]), R_pos=sorted(map(int, R_all)), lpR=lpR,
                       tR=lm.tok.decode([tR]), pR=round(float(lp_R[tR].exp()), 4), R_keeps=tR == t_star,
                       stated=stated, indep=lpR >= lp_star, trials=trials, n_user=len(reg))
            if it["set"] == "dev":
                gold = {k: sorted({i for m in re.finditer(re.escape(nm), user)
                                   for i in tokens_in(offs, r0 + m.start(), r0 + m.end())})
                        for k, nm in (("R", it["subj"]), ("P", it["partner"]), ("ANS", it.get("answer_entity"))) if nm}
                rec["gold"] = gold
                if gold.get("R"):
                    zR = removed_logits(ids, gold["R"])
                    tg = int(zR.argmax())
                    rec["gold_R"] = {"lpR": float(zR[t_star]), "t": lm.tok.decode([tg]), "p": round(float(zR[tg].exp()), 4), "keeps": tg == t_star}
                if it["kind"] == "prov" and gold.get("R") and gold.get("P"):
                    lpR_save = lpR
                    lpR = rec["gold_R"]["lpR"]                  # oracle LLR uses the gold subject
                    rec["gold_P"] = trial(gold["P"], "gold_P")
                    lpR = lpR_save
            rec["seconds"] = round(time.time() - t1, 2)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_graded(args):
    """Phase 2 graded edit, decoded: every recorded trial whose alpha_att scaling changes the top token is decoded with
    that span scaled by alpha_att (p10_scale.Scaler; every generated token also sees the scaled span)."""
    import glob
    import torch
    import p2_selfread as P2
    from p9_icp import tshard
    from p10_scale import Scaler
    torch.set_grad_enabled(False)
    items = {x["qid"]: x for x in build_items() if x["set"] == args.set}
    recs = {}
    for f in sorted(glob.glob(f"{args.records}.shard*")):
        for l in open(f):
            r = json.loads(l); recs.setdefault(r["qid"], r)
    jobs = []
    for q, r in sorted(recs.items()):
        if tshard(r["target"], args.nshards) != args.shard:
            continue
        for x in r["trials"] + ([r["gold_P"]] if r.get("gold_P") else []):
            g = (x.get("graded") or [None] * 3)[2]
            if g and g["t"] != r["t_star"]:
                jobs.append((q, x["name"], x["pos"], g["alpha"], g["t"]))
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {(j["qid"], j["name"]) for j in map(json.loads, open(out))} if os.path.exists(out) else set()
    todo = [j for j in jobs if (j[0], j[1]) not in done]
    print(f"[graded] {args.set} shard {args.shard}/{args.nshards}: {len(jobs)} trials, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    sc = Scaler(lm)
    t0 = time.time()
    with open(out, "a") as f:
        for n, (q, name, pos, alpha, t_rec) in enumerate(todo, 1):
            ids = lm.encode(lm.answer_prompt(items[q]["user"]))[0]
            gen, lps = [], []
            while len(gen) < 10:
                xx = ids + gen
                a = torch.ones(len(xx)); a[pos] = alpha
                sc.alpha = a
                try:
                    lp = lm.model(input_ids=torch.tensor([xx], device=lm.dev), use_cache=False,
                                  logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
                finally:
                    sc.alpha = None
                t = int(lp.argmax())
                if t in lm.eos or "\n" in lm.tok.decode([t]):
                    break
                gen.append(t); lps.append(float(lp[t]))
            first = lm.tok.decode(gen[:1])
            f.write(json.dumps({"qid": q, "name": name, "alpha": alpha, "answer": P2.first_line(lm.tok.decode(gen, skip_special_tokens=True)),
                                "first": first, "first_matches_record": first == t_rec, "n_tok": len(gen),
                                "lp_mean": float(np.mean(lps)) if lps else None}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--out", required=True); a.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct")
    a.add_argument("--device", default="auto"); a.add_argument("--limit", type=int, default=0)
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    a.add_argument("--set", default="dev", choices=["dev", "dev2"])
    a = sp.add_parser("graded")
    a.add_argument("--records", required=True); a.add_argument("--out", required=True)
    a.add_argument("--set", default="dev", choices=["dev", "dev2"]); a.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct")
    a.add_argument("--device", default="auto"); a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    a = sp.add_parser("count")
    args = ap.parse_args()
    if args.cmd == "count":
        from collections import Counter
        its = build_items()
        print(Counter((x["set"], x["kind"], x.get("known")) for x in its))
        return
    {"run": cmd_run, "graded": cmd_graded}[args.cmd](args)


if __name__ == "__main__":
    main()
