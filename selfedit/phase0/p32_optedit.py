"""Probe-guided attention edit (OPT; 2026-12-01; PREREG_M3SQ.md "Probe-guided attention edit, first test").
Each user token t outside the self-query subject gets alpha[b, t] = 1 - d[b, t] in each of 4 depth bands, applied as in
p10_scale.py (softmax layers: + log alpha on key t for later queries; DeltaNet: t's qkv input, beta and decay times alpha).
d is optimized (Adam, projected to [0, 0.999]) on
  softplus(cp + 2) + 2 sigmoid(lp0) relu(lp0 - lp) + lambda * sum(d) / 4
with cp / lp the contamination / licensing probe logits at the answer position (probes of the item's held-out fold).
The answer is decoded greedily from the edited forward pass.
  check : python p32_optedit.py check --model allenai/Olmo-3-7B-Instruct
  run   : python p32_optedit.py run --model allenai/Olmo-3-7B-Instruct --items out_opt/items_olmo7.jsonl --out out_opt/olmo7 --shard i --nshards n
"""
import argparse, json, os, re, time
import torch
import torch.nn.functional as F

NB, STEPS, LR, LAMBDAS = 4, 8, 0.25, (0.25, 1.0, 4.0)


class BandScaler:
    def __init__(self, lm):
        self.lm, self.alpha = lm, None            # alpha: [NB, T]
        per = lm.L // NB
        for l, layer in enumerate(lm.layers):
            b = min(l // per, NB - 1)
            if hasattr(layer, "self_attn"):
                layer.self_attn.register_forward_pre_hook(self._attn_pre(b), with_kwargs=True)
            else:
                la = layer.linear_attn
                la.in_proj_qkv.register_forward_hook(self._qkv(b))
                la.in_proj_b.register_forward_hook(self._beta(b))
                la.in_proj_a.register_forward_hook(self._decay(la, b))
        lm.model.requires_grad_(False)

    def _a(self, b, dev):
        return self.alpha[b].to(dev)

    def _attn_pre(self, b):
        def fn(mod, args, kwargs):
            if self.alpha is None:
                return None
            x = args[0] if args else kwargs["hidden_states"]
            T = x.shape[1]
            a = self._a(b, x.device).float()
            off = torch.log(a.clamp_min(1e-30))[None, :].expand(T, T)
            strict = torch.ones(T, T, device=x.device, dtype=torch.bool).tril(-1)
            m = torch.where(strict, off, torch.zeros_like(off))
            m = m.masked_fill(torch.ones(T, T, device=x.device, dtype=torch.bool).triu(1), -float("inf"))
            kwargs["attention_mask"] = m[None, None].to(x.dtype)
            return args, kwargs
        return fn

    def _qkv(self, b):
        def fn(mod, args, out):
            if self.alpha is None:
                return None
            return out * self._a(b, out.device)[None, :, None].to(out.dtype)
        return fn

    def _beta(self, b):
        def fn(mod, args, out):
            if self.alpha is None:
                return None
            a = self._a(b, out.device)[None, :, None].float()
            s = (out.float().sigmoid() * a).clamp(1e-7, 1 - 1e-7)
            return torch.log(s / (1 - s)).to(out.dtype)
        return fn

    def _decay(self, la, b):
        def fn(mod, args, out):
            if self.alpha is None:
                return None
            a = self._a(b, out.device)[None, :, None].float()
            sp = F.softplus(out.float() + la.dt_bias.float()) * a
            return (torch.log(torch.expm1(sp.clamp_min(1e-12))) - la.dt_bias.float()).to(out.dtype)
        return fn


def editable(lm, user, S, P, offs):
    from p7_internal import tokens_in
    r0 = P.find(user)
    reg = set(tokens_in(offs, r0, r0 + user.rindex("?")))
    if S:
        for m in re.finditer(re.escape(S), user, flags=re.I):
            reg -= set(tokens_in(offs, r0 + m.start(), r0 + m.end()))
    return sorted(reg)


def probes_of(lm, ids, sc, alpha, pr):
    sc.alpha = alpha
    try:
        o = lm.model(input_ids=torch.tensor([ids], device=lm.dev), use_cache=False, output_hidden_states=True, logits_to_keep=1)
    finally:
        sc.alpha = None
    hs = o.hidden_states
    val = {k: (hs[p["layer"]][0, -1].float() @ p["w"].to(hs[0].device) + p["b"]) for k, p in pr.items()}
    return val, o.logits[0, -1].float()


def decode(lm, ids, sc, alpha, max_new=16):
    import p2_selfread as P2
    gen = []
    with torch.no_grad():
        while len(gen) < max_new:
            T = len(ids) + len(gen)
            a = torch.ones(NB, T); a[:, : alpha.shape[1]] = alpha
            sc.alpha = a
            try:
                z = lm.model(input_ids=torch.tensor([ids + gen], device=lm.dev), use_cache=False, logits_to_keep=1).logits[0, -1]
            finally:
                sc.alpha = None
            t = int(z.argmax())
            if t in lm.eos or "\n" in lm.tok.decode([t]):
                break
            gen.append(t)
    return P2.first_line(lm.tok.decode(gen, skip_special_tokens=True))


def cmd_run(args):
    import p2_selfread as P2
    from common import read_jsonl
    from p9_icp import tshard
    probes = torch.load(args.probes)
    items = [x for x in read_jsonl(args.items) if tshard(x["target"], args.nshards) == args.shard][: args.limit or None]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[opt] shard {args.shard}/{args.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    lm = P2.LM(args.model, args.device)
    sc = BandScaler(lm)
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            t1 = time.time()
            P = lm.answer_prompt(it["user"]); ids, offs = lm.encode(P)
            T = len(ids)
            E = editable(lm, it["user"], it.get("subject_span", ""), P, offs)
            mask = torch.zeros(NB, T); mask[:, E] = 1
            pr = probes[int(it["fold"])]
            with torch.no_grad():
                v0, z0 = probes_of(lm, ids, sc, None, pr)
            cp0, lp0 = float(v0["cp"]), float(v0["lp"])
            row = {"qid": it["qid"], "n_edit": len(E), "cp0": round(cp0, 3), "lp0": round(lp0, 3),
                   "t_star": lm.tok.decode([int(z0.argmax())]), "runs": {}}
            for lam in LAMBDAS:
                d = torch.zeros(NB, T, requires_grad=True)
                opt = torch.optim.Adam([d], lr=LR)
                traj = []
                for s in range(STEPS):
                    with torch.enable_grad():
                        v, _ = probes_of(lm, ids, sc, 1 - d * mask, pr)
                        loss = F.softplus(v["cp"] + 2) + 2 * torch.sigmoid(torch.tensor(lp0)) * F.relu(lp0 - v["lp"]) \
                            + lam * (d * mask).sum() / NB
                        opt.zero_grad(); loss.backward()
                    d.grad *= mask
                    opt.step()
                    with torch.no_grad():
                        d.clamp_(0, 0.999); d.mul_(mask)
                    traj.append(round(float(v["cp"]), 2))
                dd = d.detach()
                with torch.no_grad():
                    vf, zf = probes_of(lm, ids, sc, 1 - dd, pr)
                edited = float(dd.max()) >= 1e-3
                ans = decode(lm, ids, sc, 1 - dd) if edited else None
                top = sorted(E, key=lambda t: -float(dd[:, t].mean()))[:3]
                row["runs"][str(lam)] = {"edited": edited, "ans": ans, "cp": round(float(vf["cp"]), 3), "lp": round(float(vf["lp"]), 3),
                                         "cp_traj": traj, "sum_d": round(float(dd.sum()) / NB, 3),
                                         "band_d": [round(float(dd[b].sum()), 3) for b in range(NB)],
                                         "top": [[lm.tok.decode([ids[t]]), round(float(dd[:, t].mean()), 3)] for t in top if float(dd[:, t].mean()) > 0.01],
                                         "top1_after": lm.tok.decode([int(zf.argmax())])}
            row["seconds"] = round(time.time() - t1, 2)
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            if n % 25 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_check(args):
    import glob
    import numpy as np
    import p2_selfread as P2
    from common import read_jsonl
    from p10_scale import Scaler
    from p7_internal import tokens_in
    torch.set_grad_enabled(False)
    probes = torch.load(args.probes)
    lm = P2.LM(args.model, args.device)
    bs = BandScaler(lm)
    its = read_jsonl("out_9b_dev/items.jsonl")[:4]
    stored = {}
    for f in sorted(glob.glob("out_lic/q9/dev.shard*[0-9]")):
        Z = np.load(f + ".npz")["H_ans"]
        for l in open(f):
            x = json.loads(l); stored[x["qid"]] = Z[x["h"]]
    for it in its:
        P = lm.answer_prompt(it["user"]); ids, offs = lm.encode(P); T = len(ids)
        x = torch.tensor([ids], device=lm.dev)
        z0 = lm.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        v1, z1 = probes_of(lm, ids, bs, torch.ones(NB, T), probes[0])
        r0 = P.find(it["user"])
        Pt = sorted({i for m in re.finditer(re.escape(it["partner"]), it["user"]) for i in tokens_in(offs, r0 + m.start(), r0 + m.end())})
        a = torch.ones(NB, T); a[:, Pt] = 1e-3
        _, z2 = probes_of(lm, ids, bs, a, probes[0])
        sc = Scaler.__new__(Scaler); sc.lm, sc.alpha = lm, None
        a1 = torch.ones(T); a1[Pt] = 1e-3
        bs.alpha = None
        # p10 removal reference through the same hook arithmetic: all bands equal == one alpha vector
        _, z3 = probes_of(lm, ids, bs, a1[None].expand(NB, T).clone(), probes[0])
        h = stored.get(it["qid"])
        cps = float(h[3].astype(np.float32) @ probes[0]["cp"]["w"].numpy() + probes[0]["cp"]["b"]) if h is not None else float("nan")
        print(f"{it['user'][:60]!r}: d=0 max|dlogit| {float((z0 - z1).abs().max()):.3f}; partner removed top {lm.tok.decode([int(z2.argmax())])!r} "
              f"(clean {lm.tok.decode([int(z0.argmax())])!r}); cp in-pass {float(v1['cp']):.3f} vs stored {cps:.3f}", flush=True)
    print("CHECK done", flush=True)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("check", "run"):
        a = sp.add_parser(nm)
        a.add_argument("--model", default="allenai/Olmo-3-7B-Instruct"); a.add_argument("--device", default="auto")
        a.add_argument("--probes", default="out_opt/probes_olmo7.pt")   # probes_q9.pt was fit on Qwen3.5-9B; fit OLMo probes first
        if nm == "run":
            a.add_argument("--items", required=True); a.add_argument("--out", required=True)
            a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
            a.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"check": cmd_check, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
