"""Re-pointing / subject boost, Stage 1 (PREREG_M3SQ.md "Re-pointing and subject boost, Stage 1"). Qwen3.5-9B dev,
exact spans (string match of the item's subject and overshadower), no decision step: every arm is applied to every prompt.

Softmax-attention layers (8 of 32 in the 9B) are recomputed in a forward hook (same algebra as p7_internal.Tracer):
  hide_attn  overshadower keys masked for every later non-overshadower query (attention layers only; DeltaNet untouched)
  move       attention mass on overshadower keys moved onto the subject's earlier tokens, in proportion to the attention
             each subject token already has (uniform if ~0); queries with no earlier subject token are renormalized
  boost k    + log k on the attention logits of subject keys for every later query (k = 2, 4, 8)
  boostD 4   boost 4 in attention layers, and in Gated DeltaNet layers the subject's conv input times 4 and its write
             strength beta times 4 (capped below 1); decay unchanged
Greedy answer (uncached, up to 16 tokens) per arm.
  run   : python p35_repoint.py run --out out_repoint/results.jsonl --shard i --nshards n
  check : python p35_repoint.py check     (the hook switched on with no edit must reproduce the model)
OLMo-3 (2026-12-02, PREREG "Re-pointing on OLMo-3.1-32B"): every layer is attention, so arms are hide (= removal in all
layers), move, boost 2/4/8; check also compares hide with the generic 4D-mask removal and exits 1 on failure.
  python p35_repoint.py run --model allenai/Olmo-3.1-32B-Instruct --items out_olmo32_dev/items.jsonl --out ...
"""
import argparse, json, os, re, sys, time

ARMS_OLMO = [("hide", {"hide": True}), ("move", {"move": True}), ("boost2", {"k": 2.0}), ("boost4", {"k": 4.0}),
             ("boost8", {"k": 8.0})]                      # [olmo 2026-12-02] all-attention: every layer is edited
ARMS = [("hide_attn", {"hide": True}), ("move", {"move": True}), ("boost2", {"k": 2.0}), ("boost4", {"k": 4.0}),
        ("boost8", {"k": 8.0}), ("boostD4", {"k": 4.0, "delta": 4.0})]


def setup(model, device):
    import math
    import torch
    import torch.nn.functional as F
    import p2_selfread as P2
    torch.set_grad_enabled(False)
    lm = P2.LM(model, device)
    olmo = getattr(lm.model.config, "model_type", "").startswith("olmo")
    if olmo:
        from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
    st = {"on": False, "O": [], "S": [], "k": 1.0, "hide": False, "move": False, "delta": 1.0}

    def attn_hook(mod, args, kwargs, out):
        if not st["on"]:
            return None
        x = args[0] if args else kwargs["hidden_states"]
        T = x.shape[1]
        O = [t for t in st["O"] if t < T]; S = [t for t in st["S"] if t < T]
        hd = mod.head_dim
        if olmo:                                       # OLMo-3: full-width q/k norms, no output gate
            if getattr(mod, "sliding_window", None) and T > mod.sliding_window:
                raise ValueError("prompt longer than the sliding window")
            q = mod.q_norm(mod.q_proj(x)).view(1, T, -1, hd).transpose(1, 2)
            H = q.shape[1]
            k = mod.k_norm(mod.k_proj(x)).view(1, T, -1, hd).transpose(1, 2)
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
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        rep = H // k.shape[1]
        q = q[0].float(); k, v = k.repeat_interleave(rep, dim=1)[0].float(), v.repeat_interleave(rep, dim=1)[0].float()
        dev = q.device
        ar = torch.arange(T, device=dev)
        later = ar[:, None] > ar[None, :]                                   # [q, t]: query strictly after key
        Sc = torch.einsum("hqd,htd->hqt", q, k) * mod.scaling
        Sc = Sc.masked_fill(~(later | (ar[:, None] == ar[None, :]))[None], -float("inf"))
        inO = torch.zeros(T, dtype=torch.bool, device=dev); inO[O] = True
        inS = torch.zeros(T, dtype=torch.bool, device=dev); inS[S] = True
        if st["k"] != 1.0 and S:
            Sc = Sc + (math.log(st["k"]) * (later & inS[None, :]))[None]
        if st["hide"] and O:
            m = later & inO[None, :] & ~inO[:, None] & (ar[:, None] > min(O))
            Sc = Sc.masked_fill(m[None], -float("inf"))
        A = Sc.softmax(-1)
        if st["move"] and O:
            mo = (later & inO[None, :]).float()                              # mass on overshadower keys
            freed = (A * mo[None]).sum(-1)                                   # [h, q]
            A = A * (1 - mo[None])
            el = (inS[None, :] & ~inO[None, :] & (ar[None, :] <= ar[:, None])).float()   # earlier (or same) subject keys
            As = A * el[None]
            tot = As.sum(-1, keepdim=True)
            share = torch.where(tot > 1e-8, As / tot.clamp_min(1e-30), el[None] / el.sum(-1, keepdim=True).clamp_min(1))
            has = el.sum(-1) > 0                                             # [q]
            A = torch.where(has[None, :, None], A + freed[..., None] * share, A / A.sum(-1, keepdim=True).clamp_min(1e-30))
        o = torch.einsum("hqt,htd->qhd", A, v).reshape(T, -1) * gate
        new = F.linear(o.to(mod.o_proj.weight.dtype), mod.o_proj.weight).to(out[0].dtype)
        if mod.o_proj.bias is not None:
            new = new + mod.o_proj.bias
        return (new[None],) + tuple(out[1:])

    def qkv_hook(mod, args, out):
        if not st["on"] or st["delta"] == 1.0 or not st["S"]:
            return None
        T = out.shape[1]; f = torch.ones(T, device=out.device, dtype=torch.float32)
        f[[t for t in st["S"] if t < T]] = st["delta"]
        return (out.float() * f[None, :, None]).to(out.dtype)

    def b_hook(mod, args, out):
        if not st["on"] or st["delta"] == 1.0 or not st["S"]:
            return None
        T = out.shape[1]; f = torch.ones(T, device=out.device, dtype=torch.float32)
        f[[t for t in st["S"] if t < T]] = st["delta"]
        s = (out.float().sigmoid() * f[None, :, None]).clamp(1e-7, 1 - 1e-4)
        return torch.log(s / (1 - s)).to(out.dtype)

    for layer in lm.layers:
        if hasattr(layer, "self_attn"):
            layer.self_attn.register_forward_hook(attn_hook, with_kwargs=True)
        else:
            layer.linear_attn.in_proj_qkv.register_forward_hook(qkv_hook)
            layer.linear_attn.in_proj_b.register_forward_hook(b_hook)
    lm.olmo = olmo
    return lm, st


def spans(lm, it):
    from p7_internal import tokens_in
    u = it["user"]
    prompt = lm.answer_prompt(u)
    ids, offs = lm.encode(prompt)
    r0 = prompt.find(u)
    qend = r0 + u.rindex("?") + 1

    def find(name):
        out = []
        if not name:
            return out
        ms = list(re.finditer(re.escape(name), u)) or list(re.finditer(re.escape(name), u, flags=re.I))
        for m in ms:
            out += tokens_in(offs, r0 + m.start(), r0 + m.end())
        return sorted(set(t for t in out if t < len(ids)))
    S = [t for t in find(it.get("subj")) if offs[t][0] < qend]
    O = [t for t in find(it.get("partner")) if t not in set(S)]
    return ids, S, O


def make_decode(lm, st):
    import torch
    import p2_selfread as P2

    def decode(ids, cfg=None, max_new=16):
        gen, first = [], None
        while len(gen) < max_new:
            xx = ids + gen
            st.update({"on": False, "k": 1.0, "hide": False, "move": False, "delta": 1.0})
            if cfg is not None:
                st.update(cfg); st["on"] = True
            try:
                z = lm.model(input_ids=torch.tensor([xx], device=lm.dev), use_cache=False, logits_to_keep=1).logits[0, -1].float()
            finally:
                st["on"] = False
            if first is None:
                first = z
            t = int(z.argmax())
            if t in lm.eos or "\n" in lm.tok.decode([t]):
                break
            gen.append(t)
        return P2.first_line(lm.tok.decode(gen, skip_special_tokens=True)), first
    return decode


def cmd_check(args):
    import torch
    from common import read_jsonl
    lm, st = setup(args.model, args.device)
    decode = make_decode(lm, st)
    items = read_jsonl(args.items)[:: max(1, len(read_jsonl(args.items)) // 8)][:8]
    bad = 0
    mg = lambda z: float(z.topk(2).values[0] - z.topk(2).values[1])
    for it in items:
        ids, S, O = spans(lm, it)
        a0, z0 = decode(ids)
        a1, z1 = decode(ids, {"S": S, "O": O})                              # identity: hook on, no edit
        d1 = float((z0 - z1).abs().max())
        bad += (d1 >= 1.0) + (int(z0.argmax()) != int(z1.argmax()) and mg(z0) >= 0.5)
        msg = f"[check] {it['user'][:60]!r}: S={len(S)} O={len(O)} identity max|dlogit| {d1:.4f}, answers {a0!r} / {a1!r}"
        if lm.olmo and O:                                                   # hide (all layers) = generic 4D-mask removal
            from p22_m4_generic import mask_for
            _, zh = decode(ids, {"S": S, "O": O, "hide": True}, max_new=1)
            mk = mask_for(len(ids), O, lm.dev, torch.bfloat16)
            zm = lm.model(input_ids=torch.tensor([ids], device=lm.dev), attention_mask=mk, use_cache=False).logits[0, -1].float()
            d2 = float((zh - zm).abs().max())
            bad += (d2 >= 1.0) + (int(zh.argmax()) != int(zm.argmax()) and mg(zm) >= 0.5)
            msg += f"; hide vs mask removal max|dlogit| {d2:.4f}, top {lm.tok.decode([int(zh.argmax())])!r}/{lm.tok.decode([int(zm.argmax())])!r}"
        print(msg, flush=True)
    print(f"[check] {'PASS' if not bad else f'FAIL ({bad})'}", flush=True)
    sys.exit(1 if bad else 0)


def cmd_run(args):
    from common import normalize, read_jsonl
    lm, st = setup(args.model, args.device)
    decode = make_decode(lm, st)
    items = [x for i, x in enumerate(read_jsonl(args.items)) if i % args.nshards == args.shard]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    with open(out, "a") as fo:
        for n, it in enumerate(items, 1):
            if it["qid"] in done:
                continue
            t1 = time.time()
            ids, S, O = spans(lm, it)
            a0, _ = decode(ids)
            rec = {"qid": it["qid"], "family": it["family"], "nS": len(S), "nO": len(O), "draft": a0, "arms": {}}
            for name, cfg in (ARMS_OLMO if lm.olmo else ARMS):
                if not S and name not in ("hide_attn", "hide") or not O and name in ("hide_attn", "hide", "move"):
                    rec["arms"][name] = a0
                    continue
                rec["arms"][name] = decode(ids, {**cfg, "S": S, "O": O})[0]
            rec["seconds"] = round(time.time() - t1, 2)
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush()
            if n % 25 == 0:
                print(f"[repoint] shard {args.shard}: {n}/{len(items)}", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, ".")
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="cmd", required=True)
    for c in ("run", "check"):
        a = s.add_parser(c)
        a.add_argument("--items", default="out_opt/items_prot.jsonl"); a.add_argument("--model", default="allenai/Olmo-3-7B-Instruct")
        a.add_argument("--device", default="auto")
        if c == "run":
            a.add_argument("--out", required=True)
            a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    args = p.parse_args()
    {"run": cmd_run, "check": cmd_check}[args.cmd](args)
