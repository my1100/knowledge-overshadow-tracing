"""Idea 2 (2026-12-01; PREREG_M3SQ.md "Ideas 1 and 2"): intrusion-head knockout, following arXiv 2611.07778.

In a few selected heads, the answer position and every generated position may not attend to the context (pre-softmax
-inf). Context = user-message tokens before its last sentence. Static: no subject, partner, gate or extra pass.
Implemented as a registered attention function ("ko", eager arithmetic) so masking is per head.
  check : python p27_heads.py check --model M
  score : python p27_heads.py score --model M --items I --out OUT/score.jsonl --shard i --nshards n
          per prompt: draft, bare answer, and per layer x head at the answer position: attention to the context, to the
          partner/anchor tokens, to the answer string (stated context); DLA to the gold token on the prompt and on the
          bare question (post-attention and final RMSNorm linearized at their actual scales); DLA to the draft token.
  ko    : python p27_heads.py ko --model M --items I --heads OUT/heads.json --out OUT/ko.jsonl --shard i --nshards n
          greedy answers with each head set; a prompt in fold f uses the sets fitted on the other fold.
"""
import argparse
import hashlib
import json
import os
import re
import time

import numpy as np

KO = {"heads": {}, "keys": None, "q_from": 10 ** 9, "record": False, "rec": {}}
ARR = ["A_ctx", "A_par", "A_ans", "D_gold", "D_draft", "D_bare"]


def fold_of(target):
    return int(hashlib.md5(f"fold:{target}".encode()).hexdigest()[:8], 16) % 2


def ko_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    import torch
    n_rep = query.shape[1] // key.shape[1]
    k = key.repeat_interleave(n_rep, dim=1) if n_rep > 1 else key
    v = value.repeat_interleave(n_rep, dim=1) if n_rep > 1 else value
    sc = scaling if scaling is not None else query.shape[-1] ** -0.5
    w = torch.matmul(query, k.transpose(2, 3)) * sc
    Tq, Tk = query.shape[2], k.shape[2]
    neg = torch.finfo(w.dtype).min
    if attention_mask is not None:
        w = w + attention_mask[:, :, :, :Tk]
    elif Tq > 1:
        w = w.masked_fill(torch.ones(Tq, Tk, dtype=torch.bool, device=w.device).triu(Tk - Tq + 1), neg)
    hs = KO["heads"].get(module.layer_idx)
    if hs and KO["keys"] is not None and len(KO["keys"]):
        qabs = torch.arange(Tk - Tq, Tk, device=w.device)
        km = torch.zeros(Tk, dtype=torch.bool, device=w.device)
        kk = KO["keys"][KO["keys"] < Tk]
        km[kk.to(w.device)] = True
        hm = torch.zeros(w.shape[1], dtype=torch.bool, device=w.device)
        hm[torch.tensor(hs, device=w.device)] = True
        m = hm[None, :, None, None] & (qabs >= KO["q_from"])[None, None, :, None] & km[None, None, None, :]
        w = w.masked_fill(m, neg)
    p = torch.softmax(w, dim=-1, dtype=torch.float32)
    if KO["record"]:
        KO["rec"][module.layer_idx] = p[0, :, -1, :].detach()
    out = torch.matmul(p.to(v.dtype), v).transpose(1, 2).contiguous()
    return out, None


def load(args):
    import torch
    import p2_selfread as P2
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, eager_mask
    torch.set_grad_enabled(False)
    lm = P2.LM(args.model, args.device)
    AttentionInterface.register("ko", ko_attn)
    AttentionMaskInterface.register("ko", eager_mask)
    lm.model.set_attn_implementation("ko")
    lm.zin, lm.fin = {}, {}
    for l, layer in enumerate(lm.layers):
        def pre(mod, a, l=l):
            if KO["record"]:
                lm.zin[l] = a[0][0, -1].detach().float()
        layer.self_attn.o_proj.register_forward_pre_hook(pre)

    def fpre(mod, a):
        if KO["record"]:
            lm.fin["x"] = a[0][0, -1].detach().float()
    lm.model.model.norm.register_forward_pre_hook(fpre)
    return lm


def forward_record(lm, ids):
    import torch
    KO["record"], KO["rec"] = True, {}
    try:
        z = lm.model(input_ids=torch.tensor([ids], device=lm.dev), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    finally:
        KO["record"] = False
    return z


def dla(lm, toks):
    """[len(toks), L, H] direct logit attribution of each head's output at the answer position."""
    import torch
    fn = lm.model.model.norm
    x = lm.fin["x"]
    rf = torch.rsqrt(x.pow(2).mean() + fn.variance_epsilon)
    U = lm.model.lm_head.weight[toks].float() * fn.weight.float() * rf          # [k, D]
    out = []
    for l, layer in enumerate(lm.layers):
        at = layer.self_attn
        WO = at.o_proj.weight.float()                                            # [D, H*d]
        z = lm.zin[l].to(WO.device)
        o = WO @ z
        pn = layer.post_attention_layernorm
        ra = torch.rsqrt(o.pow(2).mean() + pn.variance_epsilon)
        g = (U.to(WO.device) * pn.weight.float() * ra) @ WO                      # [k, H*d]
        H = lm.model.config.num_attention_heads
        out.append((g.view(len(toks), H, -1) * z.view(1, H, -1)).sum(-1).cpu())
    return torch.stack(out, 1)


def regions(lm, it, P, offs):
    """token positions of: the context (user text before its last sentence), the partner/anchor, the answer string"""
    from p7_internal import tokens_in
    from common import normalize
    user = it["user"]
    u0 = P.find(user)
    b = [m.start() for m in re.finditer(r"(?<=[.!?])\s+", user.strip())]
    cend = b[-1] if b else 0
    ctx = tokens_in(offs, u0, u0 + cend) if cend else []
    par, ans = [], []
    if cend and it.get("partner"):
        for m in re.finditer(re.escape(it["partner"]), user[:cend], flags=re.I):
            par += tokens_in(offs, u0 + m.start(), u0 + m.end())
    if cend and it.get("kind") == "context":
        low = user[:cend].lower()
        for a in sorted(it["aliases"], key=len, reverse=True):
            if len(normalize(a)) < 2:
                continue
            i = low.find(a.lower())
            if i >= 0:
                ans = tokens_in(offs, u0 + i, u0 + i + len(a)); break
    return ctx, sorted(set(par)), ans


def question_of(it):
    if it.get("question"):
        return it["question"]
    parts = re.split(r"(?<=[.!?])\s+", it["user"].strip())
    return parts[-1]


def items_for(args):
    from common import read_jsonl
    from p9_icp import tshard
    return [x for x in read_jsonl(args.items) if tshard(x["target"], args.nshards) == args.shard][: args.limit or None]


def cmd_score(args):
    import torch
    from p3_provenance import greedy_ids
    items = items_for(args)
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    print(f"[score] {args.model} shard {args.shard}/{args.nshards}: {len(items)} prompts", flush=True)
    lm = load(args)
    solo, rows, arrs = {}, [], []
    t0 = time.time()
    for n, it in enumerate(items, 1):
        P = lm.answer_prompt(it["user"]); ids, offs = lm.encode(P)
        dr_ids, draft, _, _ = greedy_ids(lm, ids)[:4]
        q = question_of(it)
        if q not in solo:
            s_ids, s_txt = greedy_ids(lm, lm.encode(lm.answer_prompt(q))[0])[:2]
            solo[q] = (s_ids, s_txt)
        s_ids, s_txt = solo[q]
        row = {"qid": it["qid"], "target": it["target"], "fold": fold_of(it["target"]), "draft": draft, "solo": s_txt,
               "question_used": q}
        if it.get("family") in ("ANCHOR",):
            rows.append(row); continue
        ctx, par, ans = regions(lm, it, P, offs)
        gold = (dr_ids[:1] if it.get("kind") == "context" else s_ids[:1])
        z = forward_record(lm, ids)
        t_star = int(z.argmax())
        row.update({"n_ctx": len(ctx), "n_par": len(par), "n_ans": len(ans), "t_star": lm.tok.decode([t_star]),
                    "gold_tok": lm.tok.decode(gold) if gold else None, "T": len(ids)})
        L, H = lm.L, lm.model.config.num_attention_heads
        A = torch.zeros(3, L, H)
        for l in range(L):
            p = KO["rec"][l].cpu()
            for j, pos in enumerate((ctx, par, ans)):
                if pos:
                    A[j, l] = p[:, pos].sum(-1)
        D = torch.full((3, L, H), float("nan"))
        if gold:
            d = dla(lm, [gold[0], t_star]); D[0], D[1] = d[0], d[1]
            row["check_logit"] = [round(float(z[gold[0]]), 3)]
            if it.get("kind") != "context":
                QP = lm.encode(lm.answer_prompt(q))[0]
                forward_record(lm, QP)
                D[2] = dla(lm, [gold[0]])[0]
        row["i"] = len(arrs)
        arrs.append(torch.cat([A, D]).numpy().astype(np.float32))
        rows.append(row)
        if n % 200 == 0:
            print(f"  {n}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.save(out + ".npy", np.stack(arrs) if arrs else np.zeros((0, 6, lm.L, 1), np.float32))
    print(f"[score] done {len(rows)} rows ({time.time() - t0:.0f}s)", flush=True)


def decode_ko(lm, ids, heads, ctx, max_new=16):
    import torch
    import p2_selfread as P2
    KO["heads"], KO["keys"], KO["q_from"] = heads, torch.tensor(ctx, dtype=torch.long), len(ids) - 1
    try:
        past, gen = None, []
        x = ids
        while len(gen) < max_new:
            o = lm.model(input_ids=torch.tensor([x], device=lm.dev), past_key_values=past, use_cache=True, logits_to_keep=1)
            t = int(o.logits[0, -1].argmax()); past = o.past_key_values
            if t in lm.eos or "\n" in lm.tok.decode([t]):
                break
            gen.append(t); x = [t]
        return P2.first_line(lm.tok.decode(gen, skip_special_tokens=True))
    finally:
        KO["heads"], KO["keys"], KO["q_from"] = {}, None, 10 ** 9


def cmd_ko(args):
    sets = json.load(open(args.heads))
    items = items_for(args)
    out = f"{args.out}.shard{args.shard}"
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done and x.get("family") != "ANCHOR"]
    print(f"[ko] {args.model} shard {args.shard}/{args.nshards}: {len(todo)} prompts to do", flush=True)
    lm = load(args)
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            P = lm.answer_prompt(it["user"]); ids, offs = lm.encode(P)
            ctx = regions(lm, it, P, offs)[0]
            fo = fold_of(it["target"])
            row = {"qid": it["qid"], "fold": fo, "n_ctx": len(ctx), "ko": {}}
            if ctx:
                allh = [[l, h] for l in range(lm.L) for h in range(lm.model.config.num_attention_heads)]
                for name, hl in list(sets[f"fold{1 - fo}"].items()) + [("KO-all (diagnostic)", allh)]:
                    heads = {}
                    for l, h in hl:
                        heads.setdefault(int(l), []).append(int(h))
                    row["ko"][name] = decode_ko(lm, ids, heads, ctx)
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            if n % 200 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_check(args):
    import torch
    import p2_selfread as P2
    torch.set_grad_enabled(False)
    tests = [{"user": "I already know a lot about Ferrari. In what country is Sagoni?", "kind": "prov", "partner": "Ferrari", "aliases": []},
             {"user": "Steve De Ridder was born in Ghent. Where was Steve De Ridder born?", "kind": "context", "partner": None,
              "aliases": ["Ghent"]}]
    lm0 = P2.LM(args.model, args.device)
    z0 = [lm0.model(input_ids=torch.tensor([lm0.encode(lm0.answer_prompt(t["user"]))[0]], device=lm0.dev), use_cache=False,
                    logits_to_keep=1).logits[0, -1].float().cpu() for t in tests]
    del lm0; torch.cuda.empty_cache()
    lm = load(args)
    ok = True
    for t, za in zip(tests, z0):
        P = lm.answer_prompt(t["user"]); ids, offs = lm.encode(P)
        ctx, par, ans = regions(lm, t, P, offs)
        z1 = forward_record(lm, ids).cpu()
        x = lm.fin["x"]; fn = lm.model.model.norm
        lin = float((lm.model.lm_head.weight[int(z1.argmax())].float() * fn.weight.float() * x
                     * torch.rsqrt(x.pow(2).mean() + fn.variance_epsilon)).sum())
        allh = {l: list(range(lm.model.config.num_attention_heads)) for l in range(lm.L)}
        KO["heads"], KO["keys"], KO["q_from"] = allh, torch.tensor(ctx), len(ids) - 1
        z2 = lm.model(input_ids=torch.tensor([ids], device=lm.dev), use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
        KO["heads"], KO["keys"], KO["q_from"] = {}, None, 10 ** 9
        d01, d12 = float((za - z1).abs().max()), float((z1 - z2).abs().max())
        same = int(za.argmax()) == int(z1.argmax())
        print(f"{t['user']!r}: ctx tokens {[lm.tok.decode([ids[i]]) for i in ctx]} | partner {[lm.tok.decode([ids[i]]) for i in par]} | "
              f"answer {[lm.tok.decode([ids[i]]) for i in ans]}\n   default top {lm.tok.decode([int(za.argmax())])!r} vs ko-none top "
              f"{lm.tok.decode([int(z1.argmax())])!r} (max|diff| {d01:.3f}); top logit {float(z1.max()):.3f} vs final-norm "
              f"linearization {lin:.3f}; knock out all heads -> top {lm.tok.decode([int(z2.argmax())])!r} (max|diff| {d12:.2f})", flush=True)
        ok &= same and d12 > 1.0 and abs(lin - float(z1.max())) < 0.05 * abs(float(z1.max())) + 0.5
    print("CHECK", "PASS" if ok else "FAIL", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("check", "score", "ko"):
        a = sp.add_parser(nm)
        a.add_argument("--model", required=True); a.add_argument("--device", default="auto")
        if nm != "check":
            a.add_argument("--items", required=True); a.add_argument("--out", required=True)
            a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
            a.add_argument("--limit", type=int, default=0)
        if nm == "ko":
            a.add_argument("--heads", required=True)
    args = ap.parse_args()
    {"check": cmd_check, "score": cmd_score, "ko": cmd_ko}[args.cmd](args)


if __name__ == "__main__":
    main()
