"""Subject-span probe (dev and dev2 only): counterfactual evidence for choosing the subject span.

Motivation (posthoc/m3_loss.md, subj_look.md): with the gold subject M3 would fix 46/100 dev overshadowed prompts instead of
35; most losses are a wrong subject seed on a relation word (' sport', ' occupation'), which the question's '?' token reads
more than any single token of a long rare name. Read signals cannot tell them apart. Removal can: without the relation
word the model no longer knows what kind of answer is asked for; without the subject it still does.
Per prompt (M2 capture unchanged): units = maximal runs of user tokens under M2's join rule; probed spans = the 4 units the
'?' reads most (layer 0-15 read share summed over the unit), each also merged with its left and right neighbour unit,
M2's subject span (incl. copies), and the gold subject (scoring only). Each span is removed from layer 0 for every later
token (as M2) and recorded: log p(t*), top token, retention = probability the edited distribution puts on the clean
top-10 answer tokens, the span's read share b and answer-supply share s.
  python p14_subject.py probe --set dev --out out_subj/dev.jsonl --shard i --nshards n
"""
import argparse
import json
import os
import re
import time

import numpy as np

L_REM = 0


def cmd_probe(args):
    import torch
    import p2_selfread as P2
    from common import normalize
    from p7_internal import Tracer, tokens_in
    from p9_icp import tshard
    from p11_m3 import build_items
    torch.set_grad_enabled(False)
    items = [x for x in build_items() if x["set"] == args.set and tshard(x["target"], args.nshards) == args.shard][: args.limit or None]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[subj] {args.set} shard {args.shard}/{args.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    tr = Tracer(lm)
    head, norm = lm.model.lm_head, lm.model.model.norm

    def fwd(xx, last=True):
        z = lm.model(input_ids=torch.tensor([xx], device=lm.dev), use_cache=False, **({"logits_to_keep": 1} if last else {})).logits[0].float()
        return z[-1] if last else z

    def removed(ids, X):
        X = sorted(set(X))
        Q = [p for p in range(X[0] + 1, len(ids)) if p not in set(X)]
        tr.mode, tr.blk_src, tr.blk_q, tr.blk_from, tr.blk_full = "block", X, Q, L_REM, True
        try:
            return fwd(ids).log_softmax(-1)
        finally:
            tr.mode = None

    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            user = it["user"]
            prompt = lm.answer_prompt(user)
            ids, offs = lm.encode(prompt)
            r0 = prompt.find(user)
            T = len(ids)
            qend = tokens_in(offs, r0 + user.rindex("?"), r0 + user.rindex("?") + 1)[-1]
            tr.reset()
            tr.mode, tr.T1, tr.qend = "capture", T - 1, qend
            logits = fwd(ids, last=False)
            tr.mode = None
            z = logits[T - 1].log_softmax(-1)
            t_star = int(z.argmax())
            top10 = torch.topk(z, 10).indices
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
            bsh, ssh = share(be), share(s2)
            score = ssh - bsh
            U = []
            for t in reg:
                if U and U[-1][-1] == t - 1 and joins(t):
                    U[-1].append(t)
                else:
                    U.append([t])
            # M2's subject span (seed, growth, copies) exactly as p9/p12
            def grow(seed):
                sp = [seed]
                while joins(sp[0]):
                    sp.insert(0, sp[0] - 1)
                while joins(sp[-1] + 1):
                    sp.append(sp[-1] + 1)
                return sp
            r_span = grow(max(reg, key=lambda i: -score[i]))
            R_all = set(r_span)
            key = normalize(lm.tok.decode([ids[i] for i in r_span]))
            if key:
                for st in reg:
                    for L2 in range(max(1, len(r_span) - 1), len(r_span) + 2):
                        win = list(range(st, st + L2))
                        if all(x in regs for x in win) and normalize(lm.tok.decode([ids[x] for x in win])) == key:
                            R_all |= set(win)
            gold = sorted({i for m in re.finditer(re.escape(it["subj"]), user) for i in tokens_in(offs, r0 + m.start(), r0 + m.end())})
            top_u = sorted(range(len(U)), key=lambda k: -bsh[U[k]].sum())[:4]
            spans = []
            for k in top_u:
                spans.append(("unit", U[k]))
                if k > 0:
                    spans.append(("merge_l", U[k - 1] + U[k]))
                if k + 1 < len(U):
                    spans.append(("merge_r", U[k] + U[k + 1]))
            spans.append(("m2R", sorted(R_all)))
            if gold:
                spans.append(("gold", gold))
            seen, rec_sp = set(), []
            for kind, sp in spans:
                key_ = tuple(sorted(set(sp)))
                if key_ in seen:
                    rec_sp.append({"kind": kind, "pos": list(key_), "dup": True})
                    continue
                seen.add(key_)
                lp = removed(ids, sp)
                t = int(lp.argmax())
                rec_sp.append({"kind": kind, "pos": list(key_), "text": lm.tok.decode([ids[i] for i in key_]),
                               "lp_star": float(lp[t_star]), "top": lm.tok.decode([t]), "keeps": t == t_star,
                               "ret10": float(lp[top10].exp().sum()), "b": float(bsh[list(key_)].sum()),
                               "s": float(ssh[list(key_)].sum())})
            f.write(json.dumps({"qid": it["qid"], "set": it["set"], "cond": it["cond"], "t_star": lm.tok.decode([t_star]),
                                "lp_star": float(z[t_star]), "ret10_clean": float(z[top10].exp().sum()),
                                "units": U, "unit_b": [float(bsh[u].sum()) for u in U], "unit_s": [float(ssh[u].sum()) for u in U],
                                "gold_R": gold, "R_m2": sorted(map(int, R_all)), "spans": rec_sp,
                                "tokens": tok_s[reg[0]: qend + 1], "reg0": reg[0]}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("probe")
    a.add_argument("--out", required=True); a.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct")
    a.add_argument("--device", default="auto"); a.add_argument("--limit", type=int, default=0)
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    a.add_argument("--set", default="dev", choices=["dev", "dev2"])
    args = ap.parse_args()
    cmd_probe(args)


if __name__ == "__main__":
    main()
