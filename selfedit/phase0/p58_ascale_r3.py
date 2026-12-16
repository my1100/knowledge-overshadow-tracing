"""Attention-scaling edit, round 3: remaining variants (plan "Attention Scaling: M3-SQ-W"; PREREG_M3SQ.md,
"Attention-scaling edit, round 3", pre-registered 2026-12-11 before any round 3 code or run).
Gold units of round 1, same items / prompts / decoding / scoring (p56_ascale.py); OLMo-3.1-32B-Instruct.

  selftest (CPU)  tiny random OLMo-3: every new edit against an explicit-weights reference, cache consistency, end-to-end
  check    (GPU)  bf16 consistency on 2 items + timing of one 32K item  -> "[check] PASS"
  run      (GPU)  per item: draft + the 10 round-3 arms               (--part i --nparts n)
  report   (CPU)  out_ascale/r3/report.md

Edits (attention: one function `attn3`, registered as "ascale" in place of p56's; p56's logit edit still runs through it):
  PhiEdit    per (query, head): A = mass on the unit's visible keys; out' = phi(A) out_U + (1 - phi(A)) out_rest.
             kinds: base (phi = aA/(aA+1-A), = the logit edit), cap (min(A, c)), log (c ln(1 + A/c)); c_{l,h} = mean A
             over prompt queries after the unit's last token that see a unit key (computed in the first full pass).
  PowerEdit  unit keys x gamma (logits x gamma) for every query that sees them.
  ReaderEdit logit + log(alpha) on unit keys only for queries at positions >= qmin, in the given layers.
  MLP        post_feedforward_layernorm output x beta at the unit's tokens, given layers (OLMo-3 is post-norm).
  CD         z = (1 + lam) log p_full - lam log p_{W down}; greedy among tokens with p_full >= 0.1 max p_full.
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p56_ascale as A                                     # noqa: E402
from p56_ascale import (STATE, Edit, Runner, _base_mask, alias_match, boot_ci, esc, first_line, locate,  # noqa: E402
                        normalize, read_jsonl, strip_answer, tokens_in)

R3 = os.path.join(A.OUT, "r3")
# frozen settings (PREREG)
BASE_ALPHA = 0.1
POWER = (0.5, 0.1)
MLP_BETA = (0.5, 0.0)
MLP_BLOCKS = (0, 32)          # [lo, hi) in 64-layer depth units
READER_ALPHA = (0.1, 0.0)
READER_BLOCKS = (16, 32)
CD_LAM = (0.5, 1.0)
CD_W_ALPHA = 0.1
CD_PLAUS = 0.1
ARMS3 = ["cap", "log", "power 0.5", "power 0.1", "mlp 0.5", "mlp 0", "reader 0.1", "reader 0", "cd 0.5", "cd 1"]
BASE_ARM = "all|fixed|all"


# ------------------------------------------------------------------------------------------------ edits
class _Pos:
    def __init__(self, pos):
        self.pos = pos
        self._dev = {}

    def dpos(self, device):
        k = str(device)
        if k not in self._dev:
            self._dev[k] = self.pos.to(device)
        return self._dev[k]


class PhiEdit(_Pos):
    def __init__(self, pos, kind, Tp, alpha=BASE_ALPHA):
        super().__init__(pos)
        self.kind, self.Tp, self.alpha = kind, Tp, alpha
        self.c, self.capfrac = {}, {}

    def active(self, l):
        return len(self.pos) > 0

    def phi(self, Am, l):
        import torch
        if self.kind == "base":
            a = self.alpha
            return a * Am / (a * Am + 1 - Am).clamp_min(1e-12)
        c = self.c[l].to(Am.device).view(1, -1, 1)
        if self.kind == "cap":
            return torch.minimum(Am, c)
        if self.kind == "log":
            cc = c.clamp_min(1e-6)
            return cc * torch.log1p(Am / cc)
        raise ValueError(self.kind)

    def calibrate(self, l, Am, base, qpos, pos):
        """First full pass (queries = prompt positions from 0): c = mean A over prompt rows after the unit."""
        import torch
        vis = torch.isfinite(base[:, pos]).any(-1)
        rows = vis & (qpos > pos.max()) & (qpos < self.Tp)
        H = Am.shape[1]
        if rows.any():
            c = Am[0][:, rows].mean(-1)
            self.capfrac[l] = float((Am[0][:, rows] > c[:, None]).float().mean())
        else:
            c = torch.ones(H, device=Am.device)
            self.capfrac[l] = 0.0
        self.c[l] = c.detach().cpu()


class PowerEdit(_Pos):
    def __init__(self, pos, gamma):
        super().__init__(pos)
        self.gamma = gamma

    def active(self, l):
        return len(self.pos) > 0


class ReaderEdit(_Pos):
    """logit + logw[l] on unit keys for queries q >= qmin (strict: q > t, else q >= t)."""

    def __init__(self, pos, logw, qmin=0, strict=True):
        super().__init__(pos)
        self.logw, self.qmin, self.strict = list(logw), qmin, strict

    def active(self, l):
        return len(self.pos) > 0 and self.logw[l] != 0.0


class MLPEdit:
    def __init__(self, pos, beta, layers, Tp):
        self.pos, self.beta, self.layers, self.Tp = pos, beta, set(layers), Tp


MLPST = {"e": None}


def blocks(L, lo_hi):
    lo, hi = lo_hi
    return [l for l in range(L) if lo <= l * 64.0 / L < hi]


def _sdpa(q, k, v, mask=None, causal=False, scaling=None):
    import torch.nn.functional as F
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, scale=scaling)


def _plain(query, k, v, Q, KV, q0, sw, scaling):
    if sw is None and (Q == KV or Q == 1):
        return _sdpa(query, k, v, causal=Q > 1, scaling=scaling)
    base, _ = _base_mask(Q, KV, q0, sw, query.device, query.dtype)
    return _sdpa(query, k, v, base[None, None], scaling=scaling)


_ORIG = A.scaled_attention


def attn3(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None, **kwargs):
    import torch
    e = STATE.edit
    if not isinstance(e, (PhiEdit, PowerEdit, ReaderEdit)):
        return _ORIG(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout,
                     sliding_window=sliding_window, **kwargs)
    B, H, Q, D = query.shape
    KV = key.shape[2]
    rep = H // key.shape[1]
    k = key.repeat_interleave(rep, 1) if rep > 1 else key
    v = value.repeat_interleave(rep, 1) if rep > 1 else value
    l = module.layer_idx
    q0 = KV - Q
    sw = sliding_window if (sliding_window is not None and KV > sliding_window) else None
    if not e.active(l):
        out = _plain(query, k, v, Q, KV, q0, sw, scaling)
    elif isinstance(e, PowerEdit):
        pos = e.dpos(query.device)
        k = k.clone()
        k[:, :, pos] = k[:, :, pos] * e.gamma
        out = _plain(query, k, v, Q, KV, q0, sw, scaling)
    elif isinstance(e, ReaderEdit):
        pos = e.dpos(query.device)
        base, qpos = _base_mask(Q, KV, q0, sw, query.device, query.dtype)
        sel = (pos[None, :] < qpos[:, None]) if e.strict else (pos[None, :] <= qpos[:, None])
        sel = sel & (qpos[:, None] >= e.qmin)
        bias = base.clone()
        bias[:, pos] = bias[:, pos] + torch.where(
            sel, torch.tensor(e.logw[l], device=query.device, dtype=torch.float32),
            torch.tensor(0.0, device=query.device)).to(query.dtype)
        out = _sdpa(query, k, v, bias[None, None], scaling=scaling)
    else:                                                       # PhiEdit
        pos = e.dpos(query.device)
        base, qpos = _base_mask(Q, KV, q0, sw, query.device, query.dtype)
        ind = torch.zeros(B, H, KV, D, device=query.device, dtype=query.dtype)   # full head width: fused kernels
        ind[:, :, pos, 0] = 1
        Am = _sdpa(query, k, ind, base[None, None], scaling=scaling)[..., 0].float().clamp(0, 1)   # [B, H, Q]
        oU = _sdpa(query, k[:, :, pos], v[:, :, pos], base[:, pos][None, None], scaling=scaling).float().nan_to_num(0.0)
        mR = base.clone()
        mR[:, pos] = float("-inf")
        oR = _sdpa(query, k, v, mR[None, None], scaling=scaling).float().nan_to_num(0.0)
        if e.kind != "base" and q0 == 0 and Q >= e.Tp:
            e.calibrate(l, Am, base, qpos, pos)
        ph = e.phi(Am, l)
        out = (ph[..., None] * oU + (1 - ph)[..., None] * oR).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def register3():
    from transformers import AttentionInterface
    A.scaled_attention = attn3          # p56.register() (called by Runner) now registers attn3
    AttentionInterface.register("ascale", attn3)


def install_mlp_hooks(rn):
    def mk(l):
        def fn(mod, inp, out):
            e = MLPST["e"]
            if e is None or l not in e.layers or out.shape[1] < e.Tp:
                return None
            out = out.clone()
            p = e.pos.to(out.device)
            out[:, p] = out[:, p] * e.beta
            return out
        return fn
    for l, layer in enumerate(rn.model.model.layers):
        layer.post_feedforward_layernorm.register_forward_hook(mk(l))


def make_runner(**kw):
    register3()
    rn = Runner(**kw)
    register3()
    install_mlp_hooks(rn)
    return rn


# ------------------------------------------------------------------------------------------------ passes
def evaluate(rn, ids, edit, mx, tf, mlp=None):
    MLPST["e"] = mlp
    try:
        return rn.evaluate(ids, edit, mx, tf=tf)
    finally:
        MLPST["e"] = None


def nocache_lp(rn, ids, seq, edit=None, mlp=None):
    """log p(seq | ids), one full pass (no cache), per token."""
    torch = rn.torch
    STATE.edit, MLPST["e"] = edit, mlp
    try:
        z = rn.model(input_ids=torch.tensor([ids + seq[:-1]], device=rn.dev), use_cache=False,
                     logits_to_keep=len(seq)).logits[0].float()
    finally:
        STATE.edit, MLPST["e"] = None, None
    return z


def cd_evaluate(rn, ids, editW, mx, lam, tf):
    from transformers import DynamicCache
    torch = rn.torch
    T = len(ids)
    cf, cw = DynamicCache(), DynamicCache()

    def two(tokens, keep=1):
        STATE.edit = None
        zf = rn._fwd(tokens, cf, keep)
        STATE.edit = editW
        try:
            zw = rn._fwd(tokens, cw, keep)
        finally:
            STATE.edit = None
        lf, lw = zf.log_softmax(-1), zw.log_softmax(-1)
        return lf, (1 + lam) * lf - lam * lw
    lf0, z0 = two(ids)
    rn.n_prefill += 2
    lf0, z0 = lf0[-1], z0[-1]
    gen, lpg = [], []
    lfc, zc = lf0, z0
    while len(gen) < mx:
        zz = zc.clone()
        zz[lfc < lfc.max() + math.log(CD_PLAUS)] = float("-inf")
        t = int(zz.argmax())
        if t in rn.eos:
            break
        lpg.append(float(zc.log_softmax(-1)[t]))
        gen.append(t)
        if "\n" in rn.tok.decode([t]) or len(gen) == mx:
            break
        a_, b_ = two([t])
        lfc, zc = a_[-1], b_[-1]
    ans = []
    for t in gen:
        if "\n" in rn.tok.decode([t]):
            break
        ans.append(t)
    lps = []
    for seq in tf:
        seq = seq if seq is not None else (ans or [int(z0.argmax())])
        cf.crop(T)
        cw.crop(T)
        lp = float(z0.log_softmax(-1)[seq[0]])
        if len(seq) > 1:
            _, zs = two(seq[:-1], keep=len(seq) - 1)
            zs = zs.log_softmax(-1)
            lp += float(zs.gather(1, torch.tensor(seq[1:], device=zs.device)[:, None]).sum())
        lps.append(lp)
    return {"text": first_line(rn.tok.decode(ans, skip_special_tokens=True)), "ids": ans,
            "lp_y": sum(lpg[:len(ans)]), "lp_tf": lps, "first": z0}


# ------------------------------------------------------------------------------------------------ per item
def control_passage(it, r1rec):
    """Round 1's borrowed-control unit: the non-answer passage whose first 80 chars round 1 recorded."""
    user = it["user"]
    hits = [i for i, ((a, b), lic) in enumerate(zip(it["passage_spans"], it["passage_lic"]))
            if not lic and user[a:b][:80] == r1rec["control_unit"]]
    return hits


def run_item(rn, it, r1rec, subj):
    torch = rn.torch
    t0 = time.time()
    rn.n_prefill = 0
    sub = it["subset"]
    mx = A.MAX_NEW[sub]
    L = rn.L
    prompt, user = rn.prompt_of(it)
    ids, offs = rn.encode(prompt)
    T = len(ids)
    r0, qend, reg = locate(rn, it, prompt, user, offs)
    rec = {"id": it["id"], "subset": sub, "role": it["role"], "review": it.get("review"), "cluster": it["cluster"],
           "length": it.get("length"), "T": T}
    golds = [rn.answer_ids(it["gold_str"]), rn.answer_ids("Answer: " + it["gold_str"])] if it["role"] == "target" else []
    plain = rn.evaluate(ids, None, mx, tf=tuple([None] + golds))
    prefixed = plain["text"].lower().startswith("answer:")
    gold_ids = golds[1 if prefixed else 0] if golds else None
    rec["draft"] = plain["text"]
    rec["draft_same_r1"] = r1rec is not None and plain["text"] == r1rec["draft"]
    draft_ids = plain["ids"] or [int(plain["first"].argmax())]
    tf = (draft_ids, gold_ids) if gold_ids else (draft_ids,)
    if it["unit_spans"] is None:
        hits = control_passage(it, r1rec)
        assert len(hits) == 1, (it["id"], hits)
        a, b = it["passage_spans"][hits[0]]
        U = tokens_in(offs, r0 + a, r0 + b)
    else:
        U = sorted({i for a, b in it["unit_spans"] for i in tokens_in(offs, r0 + a, r0 + b)})
    assert U, it["id"]
    Ut = torch.tensor(U, dtype=torch.long)

    def pack(ev, **kw):
        d = {"answer": ev["text"], "right": alias_match(ev["text"], it["gold_aliases"]),
             "changed": normalize(ev["text"]) != normalize(plain["text"]), **kw}
        if it.get("dom_aliases"):
            d["dominant"] = alias_match(ev["text"], it["dom_aliases"])
        if it["role"] == "target":
            d["margin"] = ev["lp_tf"][1] - ev["lp_tf"][0]
        return d

    arms = {}
    for kind in ("cap", "log"):
        e = PhiEdit(Ut, kind, Tp=T)
        ev = evaluate(rn, ids, e, mx, tf)
        cs = torch.stack([e.c[l] for l in sorted(e.c)])
        arms[kind] = pack(ev, c_mean=float(cs.mean()), capfrac=float(np.mean(list(e.capfrac.values()))))
    for g in POWER:
        arms[f"power {g:g}"] = pack(evaluate(rn, ids, PowerEdit(Ut, g), mx, tf), gamma=g)
    mlp_layers = blocks(L, MLP_BLOCKS)
    for bt in MLP_BETA:
        arms[f"mlp {bt:g}"] = pack(evaluate(rn, ids, None, mx, tf, mlp=MLPEdit(Ut, bt, mlp_layers, T)), beta=bt)
    rl = set(blocks(L, READER_BLOCKS))
    for al in READER_ALPHA:
        la = math.log(al) if al > 0 else float("-inf")
        e = ReaderEdit(Ut, [la if l in rl else 0.0 for l in range(L)], qmin=qend + 1)
        arms[f"reader {al:g}"] = pack(evaluate(rn, ids, e, mx, tf), alpha=al)
    # weaker condition W (gold labels): borrowed = answer passages; shared = subject words outside the shared unit
    if sub == "borrowed":
        W = sorted({i for (a, b), lic in zip(it["passage_spans"], it["passage_lic"]) if lic
                    for i in tokens_in(offs, r0 + a, r0 + b)})
    else:
        q = it["question"]
        s0 = q.find(subj)
        if s0 < 0:
            s0 = q.lower().find(subj.lower())
        qs = user.rindex(q)
        W = []
        Us = set(U)
        for m in re.finditer(r"[\w'.-]+", subj):
            if not re.search(r"[^\W\d_]", m.group(0)):
                continue
            tk = tokens_in(offs, r0 + qs + s0 + m.start(), r0 + qs + s0 + m.end())
            if tk and not (Us & set(tk)):
                W += tk
        W = sorted(set(W))
    rec["n_W"] = len(W)
    for lam in CD_LAM:
        if not W:
            arms[f"cd {lam:g}"] = pack(plain, lam=lam, no_W=True)
            continue
        eW = Edit(torch.tensor(W, dtype=torch.long), [math.log(CD_W_ALPHA)] * L)
        arms[f"cd {lam:g}"] = pack(cd_evaluate(rn, ids, eW, mx, lam, tf), lam=lam)
    rec["arms"] = arms
    rec["n_prefill"] = rn.n_prefill
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def load_r1():
    return {r["id"]: r for f in sorted(glob.glob(f"{A.OUT}/records.part*.jsonl")) for r in read_jsonl(f)}


def kept_items():
    r1 = load_r1()
    items = [x for x in read_jsonl(f"{A.OUT}/items.jsonl") if r1.get(x["id"], {}).get("draft_matches")]
    return items, r1


def cmd_run(a):
    os.makedirs(R3, exist_ok=True)
    items, r1 = kept_items()
    if a.ids:
        want = set(a.ids.split(","))
        items = [x for x in items if x["id"] in want]
    items = sorted(items, key=lambda x: ({"32k": 0, "8k": 1}.get(x.get("length"), 2), x["id"]))
    items = [x for i, x in enumerate(items) if i % a.nparts == a.part][: a.limit or None]
    out = a.out or f"{R3}/records.part{a.part}.jsonl"
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["id"] not in done]
    print(f"[run] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    import p57_ascale_r2 as R2m
    subj = R2m.subjects()
    rn = make_runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = run_item(rn, it, r1[it["id"]], subj.get(it["id"]))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['id']} T={rec['T']} {rec['seconds']}s prefills={rec['n_prefill']} "
                  f"(total {time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------ checks
def ref_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None,
                  **kwargs):
    """Explicit-weights reference for every edit type (float32, T x T). For tests only."""
    import torch
    B, H, Q, D = query.shape
    KV = key.shape[2]
    rep = H // key.shape[1]
    k = key.repeat_interleave(rep, 1) if rep > 1 else key
    v = value.repeat_interleave(rep, 1) if rep > 1 else value
    l = module.layer_idx
    q0 = KV - Q
    s = torch.einsum("bhqd,bhtd->bhqt", query.float(), k.float()) * scaling
    qp = torch.arange(q0, KV)[:, None]
    kp = torch.arange(KV)[None, :]
    ok = kp <= qp
    if sliding_window is not None:
        ok = ok & (kp > qp - sliding_window)
    e = STATE.edit
    pos = e.pos if e is not None and hasattr(e, "pos") else None
    if isinstance(e, PowerEdit):
        s[..., pos] = s[..., pos] * e.gamma
    s = s.masked_fill(~ok, float("-inf"))
    if isinstance(e, (ReaderEdit, Edit)):
        lw = e.logw[l]
        if lw != 0.0:
            strict = getattr(e, "strict", True)
            sel = (pos[None, :] < qp) if strict else (pos[None, :] <= qp)
            sel = sel & (qp >= getattr(e, "qmin", 0))
            s[..., pos] = s[..., pos] + torch.where(sel, torch.tensor(lw), torch.tensor(0.0))
    W = s.softmax(-1)
    if isinstance(e, PhiEdit):
        Am = W[..., pos].sum(-1)
        if e.kind != "base" and q0 == 0 and Q >= e.Tp:
            vis = ok[:, pos].any(-1)
            rows = vis & (qp[:, 0] > pos.max()) & (qp[:, 0] < e.Tp)
            e.c[l] = Am[0][:, rows].mean(-1) if rows.any() else torch.ones(H)
        ph = e.phi(Am, l)
        fu = torch.where(Am > 0, ph / Am.clamp_min(1e-30), torch.zeros_like(Am))
        fr = (1 - ph) / (1 - Am).clamp_min(1e-30)
        scale = fr[..., None].expand_as(W).clone()
        scale[..., pos] = fu[..., None].expand(-1, -1, -1, len(pos))
        W = W * scale
    out = torch.einsum("bhqt,bhtd->bhqd", W, v.float()).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def _with_impl(rn, name, fn):
    old = rn.model.config._attn_implementation
    rn.model.config._attn_implementation = name
    for layer in rn.model.model.layers:
        layer.self_attn.config._attn_implementation = name
    try:
        return fn()
    finally:
        rn.model.config._attn_implementation = old
        for layer in rn.model.model.layers:
            layer.self_attn.config._attn_implementation = old


def last_lp(rn, ids, edit=None, mlp=None):
    torch = rn.torch
    STATE.edit, MLPST["e"] = edit, mlp
    try:
        return rn.model(input_ids=torch.tensor([ids], device=rn.dev), use_cache=False,
                        logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
    finally:
        STATE.edit, MLPST["e"] = None, None


def cmd_selftest(a):
    import torch
    from transformers import AttentionInterface
    torch.set_num_threads(4)
    ok_all = True
    res = []
    # control-unit lookup must be unique for every borrowed control round 1 kept
    items, r1 = kept_items()
    bad = [x["id"] for x in items if x["subset"] == "borrowed" and x["role"] == "control"
           and len(control_passage(x, r1[x["id"]])) != 1]
    res.append(("control unit lookup unique (all kept borrowed controls)", not bad, f"bad {bad}"))
    register3()
    m, tok = A.tiny_model()
    rn = make_runner(model=m, tok=tok)
    AttentionInterface.register("ref3", ref_attention)
    L = rn.L
    text = rn.chat("Use the documents. Document: Paris is in France. Document: Lyon is in France too, and it is "
                   "large. Document: Berlin is in Germany. Question: where is Lyon?")
    ids, _ = rn.encode(text)
    T = len(ids)
    U = torch.tensor(list(range(20, 28)))
    rl = [1, 2]
    mk = {"phi base": lambda: PhiEdit(U, "base", T, 0.2), "cap": lambda: PhiEdit(U, "cap", T),
          "log": lambda: PhiEdit(U, "log", T), "power 0.5": lambda: PowerEdit(U, 0.5),
          "power 0.1": lambda: PowerEdit(U, 0.1),
          "reader 0.1": lambda: ReaderEdit(U, [math.log(0.1) if l in rl else 0.0 for l in range(L)], qmin=T - 8),
          "reader 0": lambda: ReaderEdit(U, [float("-inf") if l in rl else 0.0 for l in range(L)], qmin=T - 8)}
    for nm, f in mk.items():
        z1 = last_lp(rn, ids, f())
        z2 = _with_impl(rn, "ref3", lambda: last_lp(rn, ids, f()))
        d = float((z1 - z2).abs().max())
        res.append((f"{nm}: attn3 = explicit-weights reference", d < 1e-4, f"max |dlp| {d:.2e}"))
    # phi(base) = the logit edit (non-strict), via the independent bias path in the reference
    z1 = last_lp(rn, ids, PhiEdit(U, "base", T, 0.2))
    z2 = _with_impl(rn, "ref3", lambda: last_lp(rn, ids, ReaderEdit(U, [math.log(0.2)] * L, 0, strict=False)))
    d = float((z1 - z2).abs().max())
    res.append(("phi(base) = logit edit (non-strict)", d < 1e-4, f"max |dlp| {d:.2e}"))
    z0 = last_lp(rn, ids)
    zc = last_lp(rn, ids, PhiEdit(U, "cap", T))
    res.append(("cap moves the output", float((zc - z0).abs().max()) > 1e-5, f"{float((zc - z0).abs().max()):.2e}"))
    zp = last_lp(rn, ids, PowerEdit(U, 1.0))
    res.append(("power 1 = plain", float((zp - z0).abs().max()) < 1e-5, f"{float((zp - z0).abs().max()):.2e}"))
    # MLP: hook = plain run with an independent adjustment of the layer output
    ml = blocks(L, (0, 32))
    zm = last_lp(rn, ids, None, MLPEdit(U, 0.0, ml, T))
    cap_n = {}
    hs = []
    for l in ml:
        lay = m.model.layers[l]
        hs.append(lay.post_feedforward_layernorm.register_forward_hook(
            lambda mod, i, o, l=l: cap_n.__setitem__(l, o.detach().clone())))
        hs.append(lay.register_forward_hook(
            lambda mod, i, o, l=l: _adj(o, cap_n[l], U)))
    zr = last_lp(rn, ids)
    for h in hs:
        h.remove()
    d = float((zm - zr).abs().max())
    res.append(("mlp 0: hook = independent output adjustment", d < 1e-4, f"max |dlp| {d:.2e}"))
    zm1 = last_lp(rn, ids, None, MLPEdit(U, 1.0, ml, T))
    res.append(("mlp 1 = plain", float((zm1 - z0).abs().max()) < 1e-5, f"{float((zm1 - z0).abs().max()):.2e}"))
    # cache consistency: cached greedy log p = one full no-cache pass (c recomputed from prompt rows only)
    for nm, f, mlp in (("cap", lambda: PhiEdit(U, "cap", T), None), ("log", lambda: PhiEdit(U, "log", T), None),
                       ("power 0.1", lambda: PowerEdit(U, 0.1), None),
                       ("reader 0", mk["reader 0"], None), ("mlp 0", lambda: None, MLPEdit(U, 0.0, ml, T))):
        ev = evaluate(rn, ids, f(), 6, (), mlp=mlp)
        seq = ev["ids"]
        if not seq:
            res.append((f"{nm}: cached = no-cache", False, "empty answer"))
            continue
        zz = nocache_lp(rn, ids, seq, f(), mlp).log_softmax(-1)
        lp = float(zz.gather(1, torch.tensor(seq)[:, None]).sum())
        d = abs(lp - ev["lp_y"])
        res.append((f"{nm}: cached greedy = no-cache teacher forcing", d < 1e-3, f"|d| {d:.2e} ({len(seq)} tok)"))
    # CD = combining two separate runs
    eW = Edit(torch.tensor(list(range(30, 40))), [math.log(0.1)] * L)
    cd = cd_evaluate(rn, ids, eW, 6, 1.0, (None,))
    seq = cd["ids"] or [int(cd["first"].argmax())]
    lf = nocache_lp(rn, ids, seq).log_softmax(-1)
    lw = nocache_lp(rn, ids, seq, eW).log_softmax(-1)
    zc_ = (2 * lf - lw).log_softmax(-1)
    lp = float(zc_.gather(1, torch.tensor(seq)[:, None]).sum())
    d = abs(lp - cd["lp_tf"][0])
    res.append(("cd: cached = two separate no-cache runs", d < 1e-3, f"|d| {d:.2e}"))
    zz = (2 * lf[0] - lw[0])
    zz[lf[0] < lf[0].max() + math.log(CD_PLAUS)] = float("-inf")
    res.append(("cd: first token = constrained argmax", int(zz.argmax()) == seq[0] or not cd["ids"], ""))
    # end-to-end on real items
    import p57_ascale_r2 as R2m
    subj = R2m.subjects()
    picks = [next(x for x in items if x["subset"] == "shared" and x["role"] == "target"),
             next(x for x in items if x["subset"] == "shared" and x["role"] == "control"),
             next(x for x in items if x["subset"] == "borrowed" and x["role"] == "target" and x["length"] == "8k"),
             next(x for x in items if x["subset"] == "borrowed" and x["role"] == "control" and x["length"] == "8k")]
    os.makedirs(R3, exist_ok=True)
    with open(f"{R3}/selftest_records.jsonl", "w") as fo:
        for it in picks:
            rec = run_item(rn, it, r1[it["id"]], subj.get(it["id"]))
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            good = set(ARMS3) == set(rec["arms"]) and all(np.isfinite(x.get("margin", 0.0)) for x in rec["arms"].values())
            res.append((f"end-to-end {it['id']}", good,
                        f"T={rec['T']} n_W={rec['n_W']} cap c={rec['arms']['cap']['c_mean']:.3f} "
                        f"capfrac={rec['arms']['cap']['capfrac']:.2f} {rec['seconds']}s"))
    for r in res:
        print(("PASS " if r[1] else "FAIL ") + r[0] + " | " + r[2], flush=True)
        ok_all &= r[1]
    print("[selftest] PASS" if ok_all else "[selftest] FAIL")


def _adj(o, n, U):
    h = o[0] if isinstance(o, tuple) else o
    h = h.clone()
    h[:, U] = h[:, U] - n[:, U]
    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h


def cmd_check(a):
    """bf16 consistency on OLMo-3.1-32B (one shared and one borrowed 8K target) + timing of one 32K target."""
    torch = __import__("torch")
    items, r1 = kept_items()
    import p57_ascale_r2 as R2m
    subj = R2m.subjects()
    rn = make_runner()
    L = rn.L
    res = []
    picks = [next(x for x in items if x["subset"] == "shared" and x["role"] == "target"),
             next(x for x in items if x["subset"] == "borrowed" and x["role"] == "target" and x["length"] == "8k")]
    for it in picks:
        prompt, user = rn.prompt_of(it)
        ids, offs = rn.encode(prompt)
        T = len(ids)
        r0, qend, reg = locate(rn, it, prompt, user, offs)
        U = torch.tensor(sorted({i for x, y in it["unit_spans"] for i in tokens_in(offs, r0 + x, r0 + y)}))
        lab = it["subset"]
        z1 = last_lp(rn, ids, PhiEdit(U, "base", T, 0.1))
        z2 = last_lp(rn, ids, ReaderEdit(U, [math.log(0.1)] * L, 0, strict=False))
        top = torch.topk(z2, 20).indices
        d = float((z1[top] - z2[top]).abs().max())
        res.append((f"{lab}: phi(base) = logit edit", int(z1.argmax()) == int(z2.argmax()) and d < 0.15,
                    f"top-20 max |dlp| {d:.3f}"))
        rl = set(blocks(L, READER_BLOCKS))
        for nm, f, mlp in (("cap", lambda: PhiEdit(U, "cap", T), None),
                           ("reader 0", lambda: ReaderEdit(U, [float("-inf") if l in rl else 0.0 for l in range(L)],
                                                           qmin=qend + 1), None),
                           ("mlp 0", lambda: None, MLPEdit(U, 0.0, blocks(L, MLP_BLOCKS), T))):
            ev = evaluate(rn, ids, f(), 8, (), mlp=mlp)
            seq = ev["ids"]
            zz = nocache_lp(rn, ids, seq, f(), mlp).log_softmax(-1)
            lp = float(zz.gather(1, torch.tensor(seq, device=zz.device)[:, None]).sum())
            d = abs(lp - ev["lp_y"]) / max(1, len(seq))
            res.append((f"{lab}: {nm} cached = no-cache", d < 0.08, f"per-token |d| {d:.3f} ({len(seq)} tok)"))
    for r in res:
        print(("PASS " if r[1] else "FAIL ") + r[0] + " | " + r[2], flush=True)
    ok = all(r[1] for r in res)
    if a.timing:
        it = next(x for x in items if x["subset"] == "borrowed" and x["role"] == "target" and x["length"] == "32k")
        rec = run_item(rn, it, r1[it["id"]], subj.get(it["id"]))
        print(f"[timing] 32k {it['id']}: T={rec['T']} {rec['seconds']}s, prefills {rec['n_prefill']}, "
              f"draft same as round 1 {rec['draft_same_r1']}", flush=True)
    print("[check] PASS" if ok else "[check] FAIL", flush=True)


# ------------------------------------------------------------------------------------------------ report
GROUPS = {"borrowed clear": lambda r: r["subset"] == "borrowed" and r["review"] == "clear",
          "borrowed clear+doubtful": lambda r: r["subset"] == "borrowed",
          "shared": lambda r: r["subset"] == "shared"}
CTRL = {"borrowed clear": "borrowed", "borrowed clear+doubtful": "borrowed", "shared": "shared"}
PRIMARY = ("borrowed clear", "shared")


def cmd_report(a):
    recs = [r for f in sorted(glob.glob(f"{R3}/records.part*.jsonl")) for r in read_jsonl(f)]
    items, r1 = kept_items()
    items = {x["id"]: x for x in items}
    L = []
    P = L.append
    P("# Attention-scaling edit, round 3: remaining variants (OLMo-3.1-32B-Instruct, dev)\n")
    P(f"Records: {len(recs)} of {len(items)} kept items. Pre-registration: PREREG_M3SQ.md, \"Attention-scaling edit, "
      f"round 3\". Gold units. Baseline = round 1's `{BASE_ARM}` (alpha 0.1, all layers, all heads). All numbers are dev.\n")
    P(f"Draft identical to round 1 on {sum(r['draft_same_r1'] for r in recs)}/{len(recs)}.\n")
    verdict = {}
    for g, f in GROUPS.items():
        T = [r for r in recs if r["role"] == "target" and f(r)]
        C = [r for r in recs if r["role"] == "control" and r["subset"] == CTRL[g]]
        if not T:
            continue
        P(f"## {g}: {len(T)} targets ({len(set(r['cluster'] for r in T))} questions), {len(C)} controls\n")
        P("| arm | fixed | still borrowed | controls broken | margin | gain vs baseline (95% CI) | better | promising | safer |")
        P("|---|---|---|---|---|---|---|---|---|")
        bT = [r1[r["id"]]["arms"][BASE_ARM] for r in T]
        bC = [r1[r["id"]]["arms"][BASE_ARM] for r in C]
        bfix, bbr = sum(x["right"] for x in bT), sum(not x["right"] for x in bC)
        for nm, tt, cc in (("plain (round 1)", [r1[r["id"]]["plain"] for r in T], [r1[r["id"]]["plain"] for r in C]),
                           ("hide (round 1)", [r1[r["id"]]["hide"] for r in T], [r1[r["id"]]["hide"] for r in C]),
                           (f"baseline {BASE_ARM} (round 1)", bT, bC)):
            P(f"| {nm} | {sum(x['right'] for x in tt)}/{len(tt)} | {sum(not x['changed'] for x in tt)} | "
              f"{sum(not x['right'] for x in cc)}/{len(cc)} | {np.mean([x['margin'] for x in tt]):.2f} | - | - | - | - |")
        for arm in ARMS3:
            tt = [r["arms"][arm] for r in T]
            cc = [r["arms"][arm] for r in C]
            gain = [r["arms"][arm]["margin"] - r1[r["id"]]["arms"][BASE_ARM]["margin"] for r in T]
            m, lo, hi = boot_ci(gain, [r["cluster"] for r in T])
            fx, br = sum(x["right"] for x in tt), sum(not x["right"] for x in cc)
            better = lo > 0
            prom = fx >= 0.4 * len(tt) and (br <= 0.05 * len(cc) if cc else False)
            safer = fx >= bfix and br < bbr
            verdict.setdefault(arm, {})[g] = {"better": better, "promising": prom, "safer": safer, "fixed": fx, "gain": m}
            P(f"| {arm} | {fx}/{len(tt)} | {sum(not x['changed'] for x in tt)} | {br}/{len(cc)} | "
              f"{np.mean([x['margin'] for x in tt]):.2f} | {m:+.2f} ({lo:+.2f} to {hi:+.2f}) | "
              f"{'yes' if better else 'no'} | {'yes' if prom else 'no'} | {'yes' if safer else 'no'} |")
        P("")
        ct = [r["arms"]["cap"] for r in T]
        cc_ = [r["arms"]["cap"] for r in C]
        P(f"Cap: mean c {np.mean([x['c_mean'] for x in ct]):.4f} (targets) / "
          f"{np.mean([x['c_mean'] for x in cc_]) if cc_ else float('nan'):.4f} (controls); share of prompt rows capped "
          f"{np.mean([x['capfrac'] for x in ct]):.2f} / {np.mean([x['capfrac'] for x in cc_]) if cc_ else float('nan'):.2f}. "
          f"cd without a weaker condition: {sum(r['arms']['cd 1'].get('no_W', False) for r in T + C)} prompts.\n")
    prim = [g for g in PRIMARY if any(g in v for v in verdict.values())]
    prom = [a_ for a_ in ARMS3 if any(verdict[a_][g]["promising"] for g in prim)]
    better = [a_ for a_ in ARMS3 if any(verdict[a_][g]["better"] for g in prim)]
    safer = [a_ for a_ in ARMS3 if any(verdict[a_][g]["safer"] for g in prim)]
    P("## Round 3 verdict\n")
    P(f"Better than baseline on a primary group: {', '.join(better) or 'none'}. Safer: {', '.join(safer) or 'none'}. "
      f"Promising: {', '.join(prom) or 'none'}.\n")
    if prom:
        w = max(prom, key=lambda a_: (sum(verdict[a_][g]["fixed"] for g in prim), sum(verdict[a_][g]["gain"] for g in prim)))
        P(f"Round 3 winner: **{w}**.")
    else:
        P("No arm is promising: no round 3 winner. The arms better than the baseline or safer go to a fresh-item test.")
    P("")
    P("## Per-item answers (targets)\n")
    show = ["cap", "power 0.1", "mlp 0", "reader 0", "cd 1"]
    P("| item | unit | plain | baseline | " + " | ".join(show) + " |")
    P("|" + "---|" * (len(show) + 4))
    for r in recs:
        if r["role"] != "target":
            continue
        it = items[r["id"]]
        b = r1[r["id"]]["arms"][BASE_ARM]
        cells = [f"{esc(r['arms'][s]['answer'])[:24]}{' ✓' if r['arms'][s]['right'] else ''}" for s in show]
        P(f"| {esc(it['question'])[:44]} | {esc(it['unit_desc'])[:22]} | {esc(r['draft'])[:22]} | "
          f"{esc(b['answer'])[:22]}{' ✓' if b['right'] else ''} | " + " | ".join(cells) + " |")
    txt = "\n".join(L)
    with open(f"{R3}/report.md", "w") as f:
        f.write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    c = sp.add_parser("check")
    c.add_argument("--timing", action="store_true")
    r = sp.add_parser("run")
    r.add_argument("--part", type=int, default=0)
    r.add_argument("--nparts", type=int, default=1)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--ids", default="")
    r.add_argument("--out", default="")
    sp.add_parser("report")
    a = ap.parse_args()
    {"selftest": cmd_selftest, "check": cmd_check, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
