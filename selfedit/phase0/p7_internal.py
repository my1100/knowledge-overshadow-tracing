"""Mechanism check for single-prompt, internals-based Stage 1 / Stage 2 (Qwen3.5-27B).

One forward pass with hooks on all 64 token mixers. At a query position q each mixer's output splits
exactly into per-source-token parts (linear in the values given q):
  softmax attention (layers 3, 7, ..., 63):  c_l(q,t) = W_O[(a_h(q,t) v_h(t)) * sigmoid(gate_h(q))]_h
  Gated DeltaNet (other 48 layers):          o_q = sum_t w(q,t) v_t, effective weights from a backward
      scan of the delta rule: w(q,t) = beta_t k_t . r_t, r_q = q_q, r_{t-1} = A_t r_t,
      A_t = exp(g_t)(I - beta_t k_t k_t^T); c_l(q,t) = W_out[w(q,t) v_t / rms(o_q) * w_norm * silu(z_q)]
Recorded per prompt (label-free; gold spans are used only by the analysis):
  s_bins   answer supply per 4-layer bin: <c_l(T,t), grad_h log p(t* | h_L(T))>  (direct effect)
  s2       two-hop answer supply: relays' positive supply redistributed over what each relay reads
  roll_T, roll_q   attention rollout (read proxies, residual-mixed) from the answer position / the "?"
  early_sfx, early_q   rollout through layers < 16 only, from the suffix tokens / the "?"
  bind_q   contribution norms at the "?" per bin; pred: predecessor read share, layers < 12
  p_next   p(x_t | x_<t) from the same pass's logits
Mediation (gold partner span, to measure WHERE the partner must be blocked; not a method yet):
  ans / sfx: direct reads of the partner removed for the answer position (+ generated tokens) / for
  the tokens after the "?" (+ generated). all, all_L16, all_L32: the partner removed from the
  computation of every later position from layer 0 / 16 / 32 on (attention keys masked; in DeltaNet
  layers its inputs zeroed before the causal conv and its recurrence steps made the identity).
  Greedy answer, with the block kept for generated tokens.
  python p7_internal.py run --shard i --nshards n --out out_internal/trace.jsonl
  python p7_analyze.py --trace out_internal/trace.jsonl --out out_internal/report.md
"""
import argparse
import hashlib
import json
import math
import os
import re
import time

import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)
EARLY_BIND, EARLY_ROLL, BINS = 12, 16, 16
CONFIGS = {"ans": 0, "sfx": 0, "all": 0, "all_L16": 16, "all_L32": 32}


class Tracer:
    """Forward hooks on every token mixer. mode: None (inactive), 'capture', 'block'."""

    def __init__(self, lm):
        self.arch = getattr(lm.model.config, "model_type", "")
        if self.arch.startswith("olmo"):             # [olmo port 2026-12-02] all-attention OLMo-3 (no gate, full-width q/k norms)
            from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb
        elif self.arch == "llama":                   # [llama port 2026-12-12] Llama-2: all attention, no q/k norms, no gate
            from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
        else:
            from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
        self.rope = apply_rotary_pos_emb
        self.lm = lm
        self.mode = None
        self.T1 = self.qend = None
        self.blk_src, self.blk_q, self.blk_from, self.blk_full = [], [], 0, False
        self.reset()
        for l, layer in enumerate(lm.layers):
            if hasattr(layer, "self_attn"):
                layer.self_attn.register_forward_hook(self._attn_hook(l), with_kwargs=True)
            else:
                layer.linear_attn.register_forward_hook(self._delta_hook(l), with_kwargs=True)
        lm.model.model.norm.register_forward_hook(self._norm_hook)
        lm.model.requires_grad_(False)

    def reset(self):
        self.C, self.bind_q, self.err, self.Ms = {}, {}, {}, {}
        self.hL = None

    def _norm_hook(self, mod, args, out):
        if self.mode == "capture":
            self.hL = args[0][0, self.T1].detach().float()

    def _store_read(self, l, M):
        self.Ms[l] = (M / M.sum(-1, keepdim=True).clamp_min(1e-9)).cpu()

    # ---------------- softmax attention
    def _attn_hook(self, l):
        def fn(mod, args, kwargs, out):
            if self.mode is None or (self.mode == "block" and l < self.blk_from):
                return None
            x = args[0] if args else kwargs["hidden_states"]
            T = x.shape[1]
            hd = mod.head_dim
            if self.arch.startswith("olmo"):
                if getattr(mod, "sliding_window", None) and T > mod.sliding_window:
                    raise ValueError("prompt longer than the sliding window")
                q = mod.q_norm(mod.q_proj(x)).view(1, T, -1, hd).transpose(1, 2)
                H = q.shape[1]
                k = mod.k_norm(mod.k_proj(x)).view(1, T, -1, hd).transpose(1, 2)
                v = mod.v_proj(x).view(1, T, -1, hd).transpose(1, 2)
                gate = torch.ones(T, H * hd, device=x.device, dtype=torch.float32)
            elif self.arch == "llama":               # [llama port 2026-12-12]
                q = mod.q_proj(x).view(1, T, -1, hd).transpose(1, 2)
                H = q.shape[1]
                k = mod.k_proj(x).view(1, T, -1, hd).transpose(1, 2)
                v = mod.v_proj(x).view(1, T, -1, hd).transpose(1, 2)
                gate = torch.ones(T, H * hd, device=x.device, dtype=torch.float32)
            else:
                qg = mod.q_proj(x).view(1, T, -1, hd * 2)
                H = qg.shape[2]
                q, gate = torch.chunk(qg, 2, dim=-1)
                gate = torch.sigmoid(gate.reshape(T, -1).float())
                q = mod.q_norm(q.reshape(1, T, H, hd)).transpose(1, 2)
                k = mod.k_norm(mod.k_proj(x).view(1, T, -1, hd)).transpose(1, 2)
                v = mod.v_proj(x).view(1, T, -1, hd).transpose(1, 2)
            cos, sin = kwargs["position_embeddings"]
            q, k = self.rope(q, k, cos, sin)
            rep = H // k.shape[1]
            q = q[0].float()
            k, v = k.repeat_interleave(rep, dim=1)[0].float(), v.repeat_interleave(rep, dim=1)[0].float()
            W = mod.o_proj.weight
            causal = torch.ones(T, T, device=q.device, dtype=torch.bool).triu(1)
            if self.mode == "capture":
                A = (torch.einsum("hqd,htd->hqt", q, k) * mod.scaling).masked_fill(causal, -float("inf")).softmax(-1)

                def contrib(qp):
                    X = A[:, qp, : qp + 1].transpose(0, 1)[:, :, None] * v[:, : qp + 1].transpose(0, 1)
                    X = X.reshape(qp + 1, -1) * gate[qp][None]
                    return F.linear(X.to(W.dtype), W)

                c = contrib(self.T1)
                o = out[0][0, self.T1].float()
                self.err[l] = float((c.float().sum(0) - o).norm() / o.norm().clamp_min(1e-6))
                self.C[l] = c
                if self.qend is not None:
                    b = torch.zeros(T)
                    b[: self.qend + 1] = contrib(self.qend).float().norm(dim=-1).cpu()
                    self.bind_q[l] = b
                self._store_read(l, (A * v.norm(dim=-1)[:, None, :]).sum(0))
                return None
            Q = [p for p in self.blk_q if p < T]
            if not Q:
                return None
            S = torch.einsum("hqd,htd->hqt", q[:, Q], k) * mod.scaling
            m = causal[Q].clone()
            m[:, [t for t in self.blk_src if t < T]] = True
            Aq = S.masked_fill(m[None], -float("inf")).softmax(-1)
            o = torch.einsum("hqt,htd->qhd", Aq, v).reshape(len(Q), -1) * gate[Q]
            new = out[0].clone()
            new[0, Q] = F.linear(o.to(W.dtype), W).to(new.dtype)
            return (new,) + tuple(out[1:])
        return fn

    # ---------------- Gated DeltaNet
    def _delta_hook(self, l):
        def fn(mod, args, kwargs, out):
            if self.mode is None or (self.mode == "block" and l < self.blk_from):
                return None
            x = args[0] if args else kwargs["hidden_states"]
            T = x.shape[1]
            full = self.mode == "block" and self.blk_full
            P_in = [t for t in self.blk_src if t < T] if full else []
            pre = mod.in_proj_qkv(x).transpose(1, 2)
            if P_in:                     # remove the partner before the causal conv (it mixes 3 previous tokens)
                pre = pre.clone()
                pre[:, :, P_in] = 0
            mixed = F.silu(mod.conv1d(pre)[..., :T]).transpose(1, 2)[0]
            q, k, v = torch.split(mixed, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
            nv, nk, dk, dv = mod.num_v_heads, mod.num_k_heads, mod.head_k_dim, mod.head_v_dim
            q = q.reshape(T, nk, dk).repeat_interleave(nv // nk, dim=1).float()
            k = k.reshape(T, nk, dk).repeat_interleave(nv // nk, dim=1).float()
            v = v.reshape(T, nv, dv).float()
            z = mod.in_proj_z(x).reshape(T, nv, dv).float()
            beta = mod.in_proj_b(x)[0].sigmoid().float()
            g = (-mod.A_log.float().exp() * F.softplus(mod.in_proj_a(x)[0].float() + mod.dt_bias)).float()
            if P_in:                     # and make its recurrence steps the identity (no write, no decay)
                beta, g = beta.clone(), g.clone()
                beta[P_in] = 0
                g[P_in] = 0
            q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / math.sqrt(dk)
            k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            Wout, wn, eps = mod.out_proj.weight, mod.norm.weight.float(), mod.norm.variance_epsilon

            def scan(Qs):                                            # effective weights [nQ, T, nv]
                qi = torch.tensor(Qs, device=q.device)
                R = torch.zeros(len(Qs), nv, dk, device=q.device)
                Wt = torch.zeros(len(Qs), T, nv, device=q.device)
                for t in range(max(Qs), -1, -1):
                    st = qi == t
                    if st.any():
                        R[st] = q[t]
                    act = (qi >= t)[:, None]
                    kr = (R * k[t][None]).sum(-1)
                    Wt[:, t] = beta[t][None] * kr * act
                    Rn = g[t].exp()[None, :, None] * (R - (beta[t][None] * kr)[:, :, None] * k[t][None])
                    R = torch.where(act[:, :, None], Rn, R)
                return Wt

            def readout(w, qp):                                      # w [T, nv] -> mixer output [d]
                o = (w[:, :, None] * v).sum(0)
                rms = torch.sqrt((o * o).mean(-1, keepdim=True) + eps)
                return (o / rms) * wn[None] * F.silu(z[qp])

            if self.mode == "capture":
                Wt = scan(list(range(T)))

                def contrib(qp):
                    w = Wt[qp]
                    o = (w[:, :, None] * v).sum(0)
                    rms = torch.sqrt((o * o).mean(-1, keepdim=True) + eps)
                    Y = (w[: qp + 1, :, None] * v[: qp + 1]) * (wn[None] * F.silu(z[qp]) / rms)[None]
                    return F.linear(Y.reshape(qp + 1, -1).to(Wout.dtype), Wout)

                c = contrib(self.T1)
                o = out[0, self.T1].float()
                self.err[l] = float((c.float().sum(0) - o).norm() / o.norm().clamp_min(1e-6))
                self.C[l] = c
                if self.qend is not None:
                    b = torch.zeros(T)
                    b[: self.qend + 1] = contrib(self.qend).float().norm(dim=-1).cpu()
                    self.bind_q[l] = b
                self._store_read(l, (Wt.abs() * v.norm(dim=-1)[None]).sum(-1))
                return None
            Q = [p for p in self.blk_q if p < T]
            if not Q:
                return None
            Wt = scan(Q)
            Wt[:, [t for t in self.blk_src if t < T]] = 0
            Y = torch.stack([readout(Wt[i], p) for i, p in enumerate(Q)])
            new = out.clone()
            new[0, Q] = F.linear(Y.reshape(len(Q), -1).to(Wout.dtype), Wout).to(new.dtype)
            return new
        return fn


def tokens_in(offs, a, b):
    return [i for i, (s, e) in enumerate(offs) if e > s and s < b and e > a]


def rollout(Ms, layers, T):
    R = torch.eye(T)
    for l in layers:
        R = (0.5 * torch.eye(T) + 0.5 * Ms[l]) @ R
    return R


def r4(xs):
    return [round(float(v), 4) for v in xs]


def build_items():
    from common import read_jsonl
    items = []
    ex = {r["qid"]: r for r in read_jsonl("out_prov/examples.jsonl")}
    for s in range(3):
        for r in read_jsonl(f"out_prov/results.jsonl.shard{s}"):
            e = ex[r["qid"]]
            med = r["group"] in ("overshadowed", "enriched") or (
                r["group"] == "right" and int(hashlib.md5(r["qid"].encode()).hexdigest(), 16) % 4 == 0)
            items.append({"src": "prov", "qid": r["qid"], "group": r["group"], "user": e["user"], "subj": r["subj"],
                          "partner": r["partner"], "aliases": r["aliases"], "p_aliases": r["p_aliases"],
                          "answer_entity": None, "mediate": med,
                          "E3L0": r.get("stage2", {}).get("E3 knock out overshadower, layers >=0", {}).get("text"),
                          "D1": r.get("stage1", {}).get("flags", {}).get("D1")})
    for r in read_jsonl("out_ground/items.jsonl"):
        if r["cond"] in ("A", "B", "D", "E"):
            ae = r["obj_R"] if r["cond"] in ("B", "E") else r["obj_P"] if r["cond"] == "D" else None
            items.append({"src": "ground", "qid": r["qid"], "group": r["cond"], "user": r["user"], "subj": r["subj"],
                          "partner": r["partner"], "aliases": r["aliases"], "p_aliases": r["p_aliases"],
                          "answer_entity": ae, "known": r["known"], "mediate": False})
    return items


def cmd_run(args):
    import p2_selfread as P2
    from p3_provenance import greedy_ids
    items = [x for i, x in enumerate(build_items()) if i % args.nshards == args.shard][: args.limit or None]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[run] shard {args.shard}/{args.nshards}: {len(items)} prompts "
          f"({sum(x['mediate'] for x in items)} with mediation), {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    tr = Tracer(lm)
    head, norm = lm.model.lm_head, lm.model.model.norm

    def blocked_answer(ids, P, qrule, l_from, full, max_new=8):
        gen = []
        for _ in range(max_new):
            xx = ids + gen
            tr.mode, tr.blk_src, tr.blk_q, tr.blk_from, tr.blk_full = "block", P, qrule(len(xx)), l_from, full
            t = int(lm.model(input_ids=torch.tensor([xx], device=lm.dev), use_cache=False,
                             logits_to_keep=1).logits[0, -1].argmax())
            tr.mode = None
            if t in lm.eos or "\n" in lm.tok.decode([t]):
                break
            gen.append(t)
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
            tr.reset()
            tr.mode, tr.T1, tr.qend = "capture", T - 1, (qe[-1] if qe else None)
            logits = lm.model(input_ids=torch.tensor([ids], device=lm.dev), use_cache=False).logits[0].float()
            tr.mode = None
            lp = logits.log_softmax(-1)
            z = logits[T - 1]
            t_star = int(z.argmax())
            with torch.enable_grad():
                h = tr.hL.to(norm.weight.device).clone().requires_grad_(True)
                la = head(norm(h.to(norm.weight.dtype)[None, None]).to(head.weight.device)).float()[0, 0]
                la.log_softmax(-1)[t_star].backward()
                gstar = h.grad.float()
            L = lm.L
            S = torch.zeros(L, T)
            for l in range(L):
                S[l] = (tr.C[l].float() @ gstar.to(tr.C[l].device)).cpu()
            Mbar = sum(tr.Ms[l] for l in range(L)) / L
            s_tot = S.sum(0)
            s2 = s_tot.clamp_min(0) @ Mbar
            R_all = rollout(tr.Ms, range(L), T)
            R_early = rollout(tr.Ms, range(EARLY_ROLL), T)
            qend = tr.qend
            sfx = list(range(qend + 1, T)) if qend is not None else [T - 1]
            names = {"R": it["subj"], "P": it["partner"], "ANS": it["answer_entity"]}
            gold = {k: sorted({i for m in re.finditer(re.escape(nm), user)
                               for i in tokens_in(offs, r0 + m.start(), r0 + m.end())})
                    for k, nm in names.items() if nm}
            rec = {k: it[k] for k in ("src", "qid", "group", "subj", "partner", "aliases", "p_aliases",
                                      "answer_entity")}
            rec.update(known=it.get("known"), E3L0=it.get("E3L0"), D1=it.get("D1"), T=T, qend=qend, r0=r0,
                       tokens=[lm.tok.decode([i]) for i in ids], offs=offs, gold=gold,
                       t_star=lm.tok.decode([t_star]), p_star=round(float(z.softmax(-1)[t_star]), 4),
                       recon_err_max=round(max(tr.err.values()), 5),
                       s_bins=[r4(S[b * 4:(b + 1) * 4].sum(0)) for b in range(BINS)], s2=r4(s2),
                       roll_T=r4(R_all[T - 1]), roll_q=r4(R_all[qend]) if qend is not None else None,
                       early_sfx=r4(R_early[sfx].mean(0)), early_q=r4(R_early[qend]) if qend is not None else None,
                       bind_q=[r4(sum(tr.bind_q[l] for l in range(b * 4, (b + 1) * 4))) for b in range(BINS)]
                       if qend is not None else None,
                       pred=r4([0.0] + [float(sum(tr.Ms[l][t, t - 1] for l in range(EARLY_BIND)) / EARLY_BIND)
                                        for t in range(1, T)]),
                       p_next=[None] + r4([lp[i - 1, ids[i]].exp() for i in range(1, T)]))
            tr.C, tr.Ms = {}, {}
            rec["orig"] = greedy_ids(lm, ids)[1]
            if it["mediate"] and gold.get("P"):
                P = gold["P"]
                pend = max(P) + 1
                rules = {"ans": lambda n_: [T - 1] + list(range(T, n_)),
                         "sfx": lambda n_: list(range(qend + 1, n_)) if qend is not None else [T - 1],
                         "all": lambda n_: list(range(pend, n_)), "all_L16": lambda n_: list(range(pend, n_)),
                         "all_L32": lambda n_: list(range(pend, n_))}
                rec["mediation"] = {c: blocked_answer(ids, P, rules[c], lf, c.startswith("all"))
                                    for c, lf in CONFIGS.items()}
            rec["seconds"] = round(time.time() - t1, 2)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s) recon_err {rec['recon_err_max']:.3g}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--out", required=True); a.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct")
    a.add_argument("--device", default="auto"); a.add_argument("--limit", type=int, default=0)
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    cmd_run(args)


if __name__ == "__main__":
    main()
