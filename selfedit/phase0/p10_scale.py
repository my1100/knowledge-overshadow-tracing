"""Attention-scaling effect per prompt token (dev only; candidate ranking for M2, see p9_icp.py).

Every prompt token t gets a scale alpha_t applied in all 64 token mixers, for every later query:
  softmax attention (layers 3, 7, ..., 63): additive log(alpha_t) on the attention logits of key t for queries q > t
                                            (attention to t scaled by alpha_t, then renormalized)
  Gated DeltaNet (other 48 layers):         t's conv input (in_proj_qkv output) times alpha_t, its write strength
                                            beta_t times alpha_t and its decay g_t times alpha_t
At alpha_t = 0 this is M2's removal of t (keys masked; DeltaNet input zeroed, beta = 0, g = 0); at 1 the model is unchanged.
Recorded per token, for the first answer token t* of the unedited pass:
  g0  = d log p(t*) / d alpha_t at alpha = 1 (one forward + backward; first-order effect of scaling t alone)
  ig  = integrated gradient over alpha_t from 1 to 0 for every user token jointly (midpoint rule, 4 steps)
Positive = the token supports the answer (scaling it down lowers log p(t*)).
  python p10_scale.py run --out out_scale/scale.jsonl --shard i --nshards n
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

STEPS = (0.875, 0.625, 0.375, 0.125)
DEV_GROUPS = ("overshadowed", "enriched", "right", "coincidence", "B", "E")


class Scaler:
    def __init__(self, lm):
        self.lm, self.alpha = lm, None
        for layer in lm.layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn.register_forward_pre_hook(self._attn_pre, with_kwargs=True)
            else:
                la = layer.linear_attn
                la.in_proj_qkv.register_forward_hook(self._qkv_hook)
                la.in_proj_b.register_forward_hook(self._b_hook)
                la.in_proj_a.register_forward_hook(self._make_a_hook(la))
        lm.model.requires_grad_(False)

    def _al(self, out):
        return self.alpha.to(out.device)

    def _attn_pre(self, mod, args, kwargs):
        if self.alpha is None:
            return None
        x = args[0] if args else kwargs["hidden_states"]
        T = x.shape[1]
        a = self._al(x).float()
        off = torch.log(a.clamp_min(1e-30))[None, :].expand(T, T)
        strict = torch.ones(T, T, device=x.device, dtype=torch.bool).tril(-1)      # key t, query q > t
        m = torch.where(strict, off, torch.zeros_like(off))
        m = m.masked_fill(torch.ones(T, T, device=x.device, dtype=torch.bool).triu(1), -float("inf"))
        kwargs["attention_mask"] = m[None, None].to(x.dtype)
        return args, kwargs

    def _qkv_hook(self, mod, args, out):
        if self.alpha is None:
            return None
        return out * self._al(out)[None, :, None].to(out.dtype)

    def _b_hook(self, mod, args, out):                     # beta = sigmoid(b) -> alpha * beta
        if self.alpha is None:
            return None
        a = self._al(out)[None, :, None].float()
        s = (out.float().sigmoid() * a).clamp(1e-7, 1 - 1e-7)
        return torch.log(s / (1 - s)).to(out.dtype)

    def _make_a_hook(self, la):                             # g = -exp(A_log) softplus(a + dt) -> alpha * g
        def fn(mod, args, out):
            if self.alpha is None:
                return None
            a = self._al(out)[None, :, None].float()
            sp = F.softplus(out.float() + la.dt_bias.float()) * a
            return (torch.log(torch.expm1(sp.clamp_min(1e-12))) - la.dt_bias.float()).to(out.dtype)
        return fn


def cmd_run(args):
    import p2_selfread as P2
    from p7_internal import build_items, tokens_in
    torch.set_grad_enabled(False)
    items = [x for x in build_items() if x["group"] in DEV_GROUPS]
    items = [x for i, x in enumerate(items) if i % args.nshards == args.shard][: args.limit or None]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[scale] shard {args.shard}/{args.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    sc = Scaler(lm)
    t0 = time.time()

    def grad_at(ids, base, t_star, reg_mask):
        al = base.clone().requires_grad_(True)
        with torch.enable_grad():
            sc.alpha = al
            try:
                z = lm.model(input_ids=torch.tensor([ids], device=lm.dev), use_cache=False, logits_to_keep=1).logits[0, -1].float()
                lp = z.log_softmax(-1)[t_star]
                lp.backward()
            finally:
                sc.alpha = None
        return float(lp), (al.grad * reg_mask).detach().cpu()

    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            t1 = time.time()
            prompt = lm.answer_prompt(it["user"])
            ids, offs = lm.encode(prompt)
            r0 = prompt.find(it["user"])
            qend = tokens_in(offs, r0 + it["user"].rindex("?"), r0 + it["user"].rindex("?") + 1)[-1]
            T = len(ids)
            reg = [i for i, (s, e) in enumerate(offs) if s >= r0 and i < qend and e > s]
            mask = torch.zeros(T); mask[reg] = 1
            z = lm.model(input_ids=torch.tensor([ids], device=lm.dev), use_cache=False, logits_to_keep=1).logits[0, -1].float()
            t_star = int(z.argmax()); lp0 = float(z.log_softmax(-1)[t_star])
            lp1, g0 = grad_at(ids, torch.ones(T), t_star, mask)
            ig = torch.zeros(T)
            lps = []
            for a in STEPS:
                base = torch.ones(T); base[reg] = a
                lpa, g = grad_at(ids, base, t_star, mask)
                ig += g / len(STEPS); lps.append(lpa)
            rec = {"qid": it["qid"], "group": it["group"], "tokens": [lm.tok.decode([i]) for i in ids],
                   "t_star": lm.tok.decode([t_star]), "lp0": lp0, "lp_identity": lp1, "lp_path": lps,
                   "g0": [round(float(v), 5) for v in g0], "ig": [round(float(v), 5) for v in ig],
                   "seconds": round(time.time() - t1, 2)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            if n % 25 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_check(args):
    """alpha = 1 leaves the model unchanged; alpha ~ 0 on the gold partner reproduces the Tracer removal (p9 Stage 2)."""
    import re
    import p2_selfread as P2
    from p7_internal import Tracer, build_items, tokens_in
    torch.set_grad_enabled(False)
    items = [x for x in build_items() if x["group"] == "overshadowed"][: args.limit or 4]
    lm = P2.LM(args.model, args.device)
    tr, sc = Tracer(lm), Scaler(lm)
    for it in items:
        prompt = lm.answer_prompt(it["user"])
        ids, offs = lm.encode(prompt)
        r0 = prompt.find(it["user"])
        P = sorted({i for m in re.finditer(re.escape(it["partner"]), it["user"]) for i in tokens_in(offs, r0 + m.start(), r0 + m.end())})
        x = torch.tensor([ids], device=lm.dev)
        run = lambda: lm.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
        z0 = run(); t = int(z0.argmax())
        sc.alpha = torch.ones(len(ids)); z1 = run(); sc.alpha = None
        a = torch.ones(len(ids)); a[P] = 1e-6
        sc.alpha = a; z2 = run(); sc.alpha = None
        tr.mode, tr.blk_src, tr.blk_from, tr.blk_full = "block", P, 0, True
        tr.blk_q = [p for p in range(P[0] + 1, len(ids)) if p not in set(P)]
        z3 = run(); tr.mode = None
        print(f"{it['partner']!r}: lp(t*) clean {float(z0[t]):.3f} | alpha=1 {float(z1[t]):.3f} | alpha~0 on P {float(z2[t]):.3f} "
              f"| Tracer removal {float(z3[t]):.3f} | top tokens {lm.tok.decode([int(z2.argmax())])!r} vs {lm.tok.decode([int(z3.argmax())])!r}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("check")
    a.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct"); a.add_argument("--device", default="auto")
    a.add_argument("--limit", type=int, default=4)
    a = sp.add_parser("run")
    a.add_argument("--out", required=True); a.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct")
    a.add_argument("--device", default="auto"); a.add_argument("--limit", type=int, default=0)
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    {"run": cmd_run, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
