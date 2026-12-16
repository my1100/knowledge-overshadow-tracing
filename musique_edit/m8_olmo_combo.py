"""Combinations on OLMo-3.1-32B-Instruct's MuSiQue dev wrong answers: {outlier rule on clauses, soft p = 8} x heads x
magnitude (PREREG_MUSIQUE.md, "Combinations: outlier or soft selection x heads x magnitude", pre-registered 2026-12-15
before any code or run).

  python m8_olmo_combo.py signal --part i --nparts n   # GPU stage 1: two-way reliance of every clause (resumes)
  python m8_olmo_combo.py edit                         # GPU stage 2: 25 edits per item (resumes)
  python m8_olmo_combo.py report                       # CPU: out_combo/report.md
  python m8_olmo_combo.py selftest                     # CPU: tiny random OLMo-3
"""
import argparse
import collections
import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE0 = os.environ.get("SELFEDIT_PHASE0", "/blue/schroedern/mariey.upenn/selfedit/phase0")   # override on another cluster
sys.path.insert(0, HERE)
sys.path.insert(0, PHASE0)
import m0_baseline as m0          # noqa: E402
import m3_olmo_e2e as E           # noqa: E402
import m5_olmo_amp as M5          # noqa: E402
import m6_olmo_target as M6       # noqa: E402

OUT = os.path.join(HERE, "out_combo")
KAPPA, BAND = 4.0, (24, 36)
Z0, R_MIN = 3.5, 0.1
P_SOFT, W_MIN, W_LOG = 8, 1e-3, 0.5
HEADS = ("all", 256, 64)
MAGS = {"additive": (math.log(0.1), math.log(2)), "additive strong": (math.log(0.01), math.log(4)),
        "power": (0.1, 3.0), "log": (None, math.log(2))}
RULES = ("outlier", "soft p8")
ARMS = [f"{rule} | {h} heads | {mg}" for rule in RULES for h in HEADS for mg in MAGS] + ["soft p8 original (repro)"]


# ================================================================================================ the edit
class Comp:
    """One part of an edit: kind 'bias' (logit + val, strictly later queries), 'key' (post-RoPE keys x val, every query)
    or 'phi' (log soft cap on the mass of pos, queries at or after the token). heads: None = all heads in all layers;
    else {layer: LongTensor of heads} (absent layer = not applied there)."""

    def __init__(self, kind, pos, val=None, heads=None):
        self.kind, self.pos, self.val, self.heads = kind, pos, val, heads
        self._dev = {}

    def at(self, l, device, dtype):
        if self.heads is not None and l not in self.heads:
            return None
        k = (str(device), str(dtype))
        if k not in self._dev:
            self._dev[k] = (self.pos.to(device), None if self.val is None else self.val.to(device),
                            None if self.heads is None else {ll: h.to(device) for ll, h in self.heads.items()})
        p, v, hd = self._dev[k]
        return p, v, (None if hd is None else hd[l])


class Edit8:
    def __init__(self, comps, Tp):
        self.comps, self.Tp = comps, Tp
        self.c = {}


def attn8(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None, **kwargs):
    import torch
    import torch.nn.functional as F
    import p56_ascale as A
    e = A.STATE.edit
    if not isinstance(e, Edit8):
        return M5.attn5(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout,
                        sliding_window=sliding_window, **kwargs)
    B, H, Q, D = query.shape
    KV = key.shape[2]
    rep = H // key.shape[1]
    k = key.repeat_interleave(rep, 1) if rep > 1 else key
    v = value.repeat_interleave(rep, 1) if rep > 1 else value
    l = module.layer_idx
    q0 = KV - Q
    sw = sliding_window if (sliding_window is not None and KV > sliding_window) else None
    dev = query.device
    act = [(c, c.at(l, dev, query.dtype)) for c in e.comps]
    act = [(c, a) for c, a in act if a is not None]
    allh = torch.arange(H, device=dev)
    keys = [(c, a) for c, a in act if c.kind == "key"]
    if keys:
        k = k.clone()
        for c, (p, val, hs) in keys:
            hs = allh if hs is None else hs
            k[:, hs[:, None], p[None, :], :] = k[:, hs[:, None], p[None, :], :] * val.to(k.dtype)[None, None, :, None]
    others = [(c, a) for c, a in act if c.kind != "key"]
    if not others:
        import p58_ascale_r3 as R3
        out = R3._plain(query, k, v, Q, KV, q0, sw, scaling)
        return out.transpose(1, 2).contiguous(), None
    base, qpos = A._base_mask(Q, KV, q0, sw, dev, query.dtype)
    hsets = [None if a[2] is None else set(a[2].tolist()) for _, a in others]
    groups = collections.defaultdict(list)
    for h in range(H):
        groups[tuple(i for i, s in enumerate(hsets) if s is None or h in s)].append(h)
    out = torch.empty(B, H, Q, v.shape[-1], device=dev, dtype=query.dtype)
    for memb, hl in groups.items():
        hs = torch.tensor(hl, device=dev)
        mask = base
        if any(others[i][0].kind == "bias" for i in memb):
            mask = base.clone()
            for i in memb:
                c, (p, val, _) = others[i]
                if c.kind == "bias":
                    sel = p[None, :] < qpos[:, None]
                    mask[:, p] = mask[:, p] + torch.where(sel, val[None, :].float(),
                                                          torch.zeros((), device=dev)).to(query.dtype)
        phi = [i for i in memb if others[i][0].kind == "phi"]
        qh, kh, vh = query[:, hs], k[:, hs], v[:, hs]
        if not phi:
            out[:, hs] = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask[None, None], scale=scaling)
            continue
        p = others[phi[0]][1][0]
        ind = torch.zeros(B, len(hl), KV, D, device=dev, dtype=query.dtype)
        ind[:, :, p, 0] = 1
        Am = F.scaled_dot_product_attention(qh, kh, ind, attn_mask=mask[None, None], scale=scaling)[..., 0].float().clamp(0, 1)
        oU = F.scaled_dot_product_attention(qh, kh[:, :, p], vh[:, :, p], attn_mask=mask[:, p][None, None],
                                            scale=scaling).float().nan_to_num(0.0)
        mR = mask.clone()
        mR[:, p] = float("-inf")
        oR = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mR[None, None], scale=scaling).float().nan_to_num(0.0)
        ck = (l, memb)
        if q0 == 0 and Q >= e.Tp:
            vis = torch.isfinite(mask[:, p]).any(-1)
            rows = vis & (qpos > p.max()) & (qpos < e.Tp)
            e.c[ck] = (Am[0][:, rows].mean(-1) if rows.any() else torch.ones(len(hl), device=dev)).detach()
        c_ = e.c[ck].to(dev).view(1, -1, 1).clamp_min(1e-6)
        ph = c_ * torch.log1p(Am / c_)
        out[:, hs] = (ph[..., None] * oU + (1 - ph)[..., None] * oR).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def make_runner(model=None, tok=None):
    import p56_ascale as A
    from transformers import AttentionInterface
    rn = M5.make_runner(model, tok)
    A.scaled_attention = attn8
    AttentionInterface.register("ascale", attn8)
    return rn


# ================================================================================================ helpers
def prep(rn, r_):
    import p56_ascale as A
    user = m0.build_prompt(r_)
    prompt = rn.chat(user)
    ids, offs = rn.encode(prompt)
    r0 = prompt.find(user)
    qs = r0 + user.rindex(r_["question"])
    qe = qs + len(r_["question"].rstrip()) - 1
    qend = A.tokens_in(offs, qe, qe + 1)[-1]
    reg = [i for i, (s, e) in enumerate(offs) if s >= r0 and i < qend and e > s]
    return user, ids, offs, r0, qend, reg


def robust_z(r):
    r = np.asarray(r, float)
    med = float(np.median(r))
    mad = max(float(np.median(np.abs(r - med))), 1e-6)
    return (r - med) / (1.4826 * mad)


def outlier_sel(sig, r_min=R_MIN):
    """-> {unit index: (direction, w)}: every clause past the cut, no cap."""
    r = [u["r"] for u in sig["units"]]
    z = robust_z(r)
    out = {}
    for i, u in enumerate(sig["units"]):
        if z[i] >= Z0 and u["r"] >= r_min and not u["req"]:
            out[i] = ("down", 1.0)
        elif z[i] <= -Z0 and u["r"] <= -r_min:
            out[i] = ("up", 1.0)
    return out


def soft_sel(cls):
    """Targeted run's soft p = 8 weights from the stored tracer classes."""
    xs = [i for i, c in enumerate(cls) if c["cls"] != "none"]
    M = max([M6.mag(cls[i]) for i in xs] or [0.0])
    out = {}
    if M <= 0:
        return out
    for i in xs:
        w = (M6.mag(cls[i]) / M) ** P_SOFT
        if w >= W_MIN:
            out[i] = ("up" if cls[i]["cls"] == "ose" else "down", w)
    return out


def head_sets(AV, UN, sel, k):
    """-> {'down': {layer: heads}, 'up': {...}} (None = all heads) from w-weighted direct answer supply."""
    import torch
    if k == "all":
        return {"down": None, "up": None}
    L, H = AV.shape[0], AV.shape[1]
    res = {}
    for d in ("down", "up"):
        tot = torch.zeros(L * H)
        for i, (dd, w) in sel.items():
            if dd == d:
                tot += w * AV[:, :, UN[i]["tok"]].sum(-1).flatten().float()
        score = tot if d == "down" else tot.abs()
        idx = torch.topk(score, min(int(k), L * H)).indices.tolist()
        hd = collections.defaultdict(list)
        for f in idx:
            hd[f // H].append(f % H)
        res[d] = {l: torch.tensor(sorted(v), dtype=torch.long) for l, v in hd.items()}
    return res


def build_edit(UN, sel, mag, hsets, T, rule):
    import torch
    comps = []
    for d in ("down", "up"):
        us = [(i, w) for i, (dd, w) in sel.items() if dd == d]
        if not us:
            continue
        lo, hi = MAGS[mag]
        if mag == "log" and d == "down":
            pos = sorted({t for i, w in us if (rule == "outlier" or w >= W_LOG) for t in UN[i]["tok"]})
            if pos:
                comps.append(Comp("phi", torch.tensor(pos, dtype=torch.long), heads=hsets[d]))
            continue
        pos, val = [], []
        for i, w in us:
            if mag == "power":
                f = (lo if d == "down" else hi) ** w
            else:
                f = w * (lo if d == "down" else hi)
            pos += UN[i]["tok"]
            val += [f] * len(UN[i]["tok"])
        comps.append(Comp("key" if mag == "power" else "bias", torch.tensor(pos, dtype=torch.long),
                          torch.tensor(val, dtype=torch.float32), hsets[d]))
    return Edit8(comps, T) if comps else None


# ================================================================================================ stage 1
def signal_item(rn, it):
    import torch
    import p56_ascale as A
    import p57_ascale_r2 as P57
    t0 = time.time()
    rn.n_prefill = 0
    r_, g = it["r"], it["g"]
    user, ids, offs, r0, qend, reg = prep(rn, r_)
    L = rn.L
    _, _, t_star = E.full_pass(rn, ids, max(1, 3 * L // 16))
    cap = rn.capture(ids, qend, t_star)
    b = np.clip(cap["B"].numpy().astype(float), 0, None)
    bsh = np.zeros(len(ids))
    if b[reg].sum() > 0:
        bsh[reg] = b[reg] / b[reg].sum()
    UN = M5.unit_tokens(user, r_, offs, r0)
    draft = rn.answer_ids(g["final"] or " ")
    band = [1.0 if BAND[0] <= l * 64.0 / L <= BAND[1] else 0.0 for l in range(L)]
    l0 = P57.lp_seq(rn, ids, draft, None)
    units = []
    for un in UN:
        pt = torch.tensor(un["tok"], dtype=torch.long)
        ld = P57.lp_seq(rn, ids, draft, A.Edit(pt, [-math.log(KAPPA) * w for w in band]))
        lu = P57.lp_seq(rn, ids, draft, A.Edit(pt, [math.log(KAPPA) * w for w in band]))
        units.append({"uid": un["uid"], "doc": un["doc"], "r": round((lu - ld) / 2, 5), "c": round((lu + ld) / 2 - l0, 5),
                      "req": bool(float(bsh[un["tok"]].mean()) >= 1.0 / len(reg))})
    return {"id": r_["id"], "l0": l0, "units": units, "n_prefill": rn.n_prefill, "seconds": round(time.time() - t0, 1)}


def wrong_items():
    return [x for x in E.load_items() if not x["base_right"]]


def cmd_signal(a):
    os.makedirs(OUT, exist_ok=True)
    items = [x for i, x in enumerate(wrong_items()) if i % a.nparts == a.part][: a.limit or None]
    out = os.path.join(OUT, f"signal.part{a.part}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["r"]["id"] not in done]
    print(f"[signal] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    rn = make_runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = signal_item(rn, it)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['r']['id']} {len(rec['units'])} units {rec['seconds']}s (total {time.time() - t0:.0f}s)", flush=True)


# ================================================================================================ stage 2
def signals():
    return {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "signal.part*.jsonl"))) for l in open(f)}


def edit_item(rn, it, sig, cls):
    import torch
    t0 = time.time()
    rn.n_prefill = 0
    r_, g = it["r"], it["g"]
    user, ids, offs, r0, qend, reg = prep(rn, r_)
    T = len(ids)
    UN = M5.unit_tokens(user, r_, offs, r0)
    assert [u["uid"] for u in UN] == [u["uid"] for u in sig["units"]] == [c["uid"] for c in cls], r_["id"]
    _, _, t_star = E.full_pass(rn, ids, max(1, 3 * rn.L // 16))
    cap = rn.capture(ids, qend, t_star)
    tf = (rn.answer_ids(g["final"] or " "), rn.answer_ids(r_["answer"]))
    plain = E.evaluate2(rn, ids, None, tf)
    rec = {"id": r_["id"], "plain": {"answer": plain["final"], "margin": plain["lp_tf"][1] - plain["lp_tf"][0],
                                     "same_as_baseline": m0.norm(plain["final"]) == m0.norm(g["final"])}, "arms": {}, "sel": {}}
    sels = {"outlier": outlier_sel(sig), "soft p8": soft_sel(cls)}
    for rule, sel in sels.items():
        rec["sel"][rule] = {str(i): [d, round(w, 5)] for i, (d, w) in sel.items()}
        for h in HEADS:
            hs = head_sets(cap["AV"], UN, sel, h)
            for mg in MAGS:
                arm = f"{rule} | {h} heads | {mg}"
                ed = build_edit(UN, sel, mg, hs, T, rule)
                if ed is None:
                    rec["arms"][arm] = dict(rec["plain"], no_edit=True)
                    continue
                ev = E.evaluate2(rn, ids, ed, tf)
                rec["arms"][arm] = {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0]}
    sel6 = M6.selections(r_["id"], cls)["soft p8"]
    if sel6:
        pos, kv = [], []
        for i, kk in sel6:
            pos += UN[i]["tok"]
            kv += [kk] * len(UN[i]["tok"])
        ev = E.evaluate2(rn, ids, M5.Combo(None, torch.tensor(pos, dtype=torch.long), torch.tensor(kv, dtype=torch.float32)), tf)
        rec["arms"][ARMS[-1]] = {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0]}
    else:
        rec["arms"][ARMS[-1]] = dict(rec["plain"], no_edit=True)
    rec.update(n_prefill=rn.n_prefill, seconds=round(time.time() - t0, 1))
    return rec


def cmd_edit(a):
    S = signals()
    C = M6.stored()
    items = [x for x in wrong_items() if x["r"]["id"] in S]
    items = [x for i, x in enumerate(items) if i % a.nparts == a.part][: a.limit or None]
    # nparts 1 (default) = the pre-registered single job; more parts (nlpgpu port, 2026-12-15) write records.partN.jsonl
    out = os.path.join(OUT, "records.jsonl" if a.nparts == 1 else f"records.part{a.part}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["r"]["id"] not in done]
    print(f"[edit] part {a.part}/{a.nparts}: {len(items)} items with a signal, {len(todo)} to do", flush=True)
    if not todo:
        return
    rn = make_runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = edit_item(rn, it, S[it["r"]["id"]], C[it["r"]["id"]]["classes"])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['r']['id']} {rec['seconds']}s prefills={rec['n_prefill']} (total {time.time() - t0:.0f}s)", flush=True)


# ================================================================================================ report
def cmd_report(a):
    from m1_olmo_cause import boot, holds
    items = {x["r"]["id"]: x for x in E.load_items()}
    S = signals()
    C = M6.stored()
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "records*.jsonl"))) for l in open(f)]
    T6 = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(HERE, "out_target", "records.jsonl"))}
    fam = lambda i: i.split("__")[1].split("_")[-1]

    def status(it, ans):
        if m0.norm(ans) == m0.norm(it["g"]["final"]):
            return it["base_right"]
        return m0.correct(ans, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0]

    def split(arm):
        fx = ch = un = 0
        for r in recs:
            it = items[r["id"]]
            ans = r["arms"][arm]["answer"]
            if m0.norm(ans) == m0.norm(it["g"]["final"]):
                un += 1
            elif status(it, ans):
                fx += 1
            else:
                ch += 1
        return fx, ch, un
    L = []
    P = L.append
    P("# Combinations: outlier or soft selection x heads x magnitude (OLMo-3.1-32B-Instruct, MuSiQue dev, wrong answers)\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Combinations: outlier or soft selection x heads x magnitude\". Items {len(recs)} "
      f"of 128 wrong. Plain = baseline on {sum(r['plain']['same_as_baseline'] for r in recs)}. Numbers only.\n")
    rp = sum(m0.norm(r["arms"][ARMS[-1]]["answer"]) == m0.norm(T6[r["id"]]["arms"]["soft p8"]["answer"]) for r in recs if r["id"] in T6)
    P(f"Reproduction: soft p = 8 original = the targeted run on {rp}/{len(recs)}.\n")
    # stage 1 / selection
    allr = np.array([u["r"] for s in S.values() for u in s["units"]])
    P("## Two-way reliance of clauses (stage 1)\n")
    P(f"Clauses {len(allr)}; |r| percentiles 50 / 90 / 99: {np.percentile(np.abs(allr), 50):.3f} / {np.percentile(np.abs(allr), 90):.3f} / "
      f"{np.percentile(np.abs(allr), 99):.3f} nats; requested (question reads above average) "
      f"{np.mean([u['req'] for s in S.values() for u in s['units']]):.1%}.\n")
    P("| r_min | prompts with an outlier | O clauses per prompt (median, where any) | E clauses per prompt (median, where any) |")
    P("|---|---|---|---|")
    for rm in (0.05, 0.1, 0.2):
        ss = [outlier_sel(s, rm) for s in S.values()]
        o = [sum(d == "down" for d, _ in x.values()) for x in ss]
        e_ = [sum(d == "up" for d, _ in x.values()) for x in ss]
        P(f"| {rm} | {sum(bool(x) for x in ss)}/{len(ss)} | {np.median([x for x in o if x] or [0]):.0f} | {np.median([x for x in e_ if x] or [0]):.0f} |")
    # where they land
    P("\n## Where the selections land\n")
    P("| rule | clauses suppressed: in a paragraph holding the wrong answer | clauses amplified: in a supporting paragraph | per prompt (median) |")
    P("|---|---|---|---|")
    for rule in RULES:
        dn, up, per = [], [], []
        for r in recs:
            it = items[r["id"]]
            ps = it["r"]["paragraphs"]
            sel = r["sel"][rule]
            per.append(len(sel))
            for i, (d, w) in sel.items():
                doc = S[r["id"]]["units"][int(i)]["doc"]
                if d == "down":
                    dn.append(((not ps[doc]["is_supporting"]) and holds(ps[doc], it["g"]["final"]), w))
                else:
                    up.append((ps[doc]["is_supporting"], w))
        wm = lambda xs: (sum(x * w for x, w in xs) / max(1e-9, sum(w for _, w in xs))) if xs else float("nan")
        P(f"| {rule} | {wm(dn):.0%} (weighted by w; {len(dn)} clauses) | {wm(up):.0%} ({len(up)} clauses) | {np.median(per):.0f} |")
    # main table
    P("\n## Results on the wrong answers\n")
    P("| arm | fixed | changed, still wrong | unchanged | margin change (95% CI) | prompts edited |")
    P("|---|---|---|---|---|---|")
    for arm in ARMS:
        fx, ch, un = split(arm)
        m, lo, hi = boot([r["arms"][arm]["margin"] - r["plain"]["margin"] for r in recs], [fam(r["id"]) for r in recs])
        P(f"| {arm} | {fx} | {ch} | {un} | {m:+.2f} ({lo:+.2f} to {hi:+.2f}) | {sum(not r['arms'][arm].get('no_edit') for r in recs)} |")
    for rule in RULES:
        P(f"\n### {rule}: fixed, heads x magnitude\n")
        P("| heads | " + " | ".join(MAGS) + " |\n|---|" + "---|" * len(MAGS))
        for h in HEADS:
            P(f"| {h} | " + " | ".join(f"{split(f'{rule} | {h} heads | {mg}')[0]}" for mg in MAGS) + " |")
    P("\nReferences (earlier runs, same 128): paragraph-level outlier rule, hard z0 2.5 + check 12 fixed; soft p = 8 21; "
      "option 2 λ 1 attention 28; gold supporting paragraphs x3 39.\n")
    groups = ["confirmed overshadowing", "other overshadowing (K5 stands)", "stopped short", "cannot use the evidence", "other", "perturbation"]

    def grp(it):
        if it["confirmed"]:
            return groups[0]
        if it["loose_stands"] or it["cause"] == "overshadowing by a distractor":
            return groups[1]
        return it["cause"]
    G = collections.defaultdict(list)
    for r in recs:
        G[grp(items[r["id"]])].append(r)
    P("## Fixed by cause label\n")
    P("| arm | " + " | ".join(f"{g_} ({len(G[g_])})" for g_ in groups) + " |\n|---|" + "---|" * len(groups))
    for arm in ARMS:
        P(f"| {arm} | " + " | ".join(str(sum(status(items[r['id']], r['arms'][arm]['answer']) for r in G[g_])) for g_ in groups) + " |")
    P("\n## The 5 confirmed overshadowing cases\n")
    for r in recs:
        it = items[r["id"]]
        if not it["confirmed"]:
            continue
        ps = it["r"]["paragraphs"]
        cls = C[r["id"]]["classes"]
        osel = r["sel"]["outlier"]
        lab = lambda i, d: f"{cls[int(i)]['text'].strip()[:50]!r} (doc {cls[int(i)]['doc'] + 1}{', supporting' if ps[cls[int(i)]['doc']]['is_supporting'] else ''}, {d})"
        P(f"**{it['r']['question']}** gold {it['r']['answer']!r}; baseline {it['g']['final']!r}. Outlier clauses: "
          + ("; ".join(lab(i, d) for i, (d, w) in osel.items()) or "none") + ".\n")
        P("| arm | answer | margin |\n|---|---|---|")
        for arm in ARMS:
            x = r["arms"][arm]
            P(f"| {arm} | {x['answer'][:36]}{' ✓' if status(it, x['answer']) else ''} | {x['margin']:+.1f} |")
        P("")
    txt = "\n".join(L)
    open(os.path.join(OUT, "report.md"), "w").write(txt + "\n")
    print(txt)


# ================================================================================================ selftest
def cmd_selftest(a):
    import torch
    import p56_ascale as A
    import p58_ascale_r3 as R3
    import m4_olmo_global as M4
    from transformers import AttentionInterface
    R3.register3()
    m, tok = A.tiny_model()
    rn = make_runner(m, tok)
    ok = True
    ids, _ = rn.encode(rn.chat("Document one says Paris is in France and Lyon is in France too. Question: where is Lyon?"))
    T = len(ids)
    tf = (ids[-3:],)
    lp = lambda ed: E.evaluate2(rn, ids, ed, tf)["lp_tf"][0]
    U, U2 = torch.arange(20, 30), torch.arange(35, 45)
    lw, kv = torch.linspace(-2.0, -0.1, 10), torch.linspace(0.3, 3.0, 10)
    # 1. all heads = the earlier edits
    for nm, a8, ref in (("bias = VecEdit", Edit8([Comp("bias", U, lw)], T), M4.VecEdit(U, lw)),
                        ("key = Combo", Edit8([Comp("key", U2, kv)], T), M5.Combo(None, U2, kv)),
                        ("phi = PhiEdit log", Edit8([Comp("phi", U)], T), R3.PhiEdit(U, "log", Tp=T))):
        d = abs(lp(a8) - lp(ref))
        print(("PASS" if d < 1e-5 else "FAIL"), f"all heads: {nm} |d| {d:.2e}")
        ok &= d < 1e-5
    # 2. head-restricted mixtures = an explicit-weights reference
    L, H = rn.L, m.config.num_attention_heads
    hA = {0: torch.tensor([0, 2]), 2: torch.tensor([1])}
    hB = {0: torch.tensor([2, 3]), 1: torch.tensor([0])}
    calls = [0]

    def ref(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None, **kw):
        calls[0] += 1
        e = A.STATE.edit
        l = module.layer_idx
        rep = query.shape[1] // key.shape[1]
        k = key.repeat_interleave(rep, 1).clone()
        v = value.repeat_interleave(rep, 1)
        Hh, Q, KV = query.shape[1], query.shape[2], k.shape[2]
        q0 = KV - Q
        qp = torch.arange(q0, KV)[:, None]
        kp = torch.arange(KV)[None, :]
        okm = kp <= qp
        if sliding_window is not None:
            okm = okm & (kp > qp - sliding_window)
        heads_of = lambda c: list(range(Hh)) if c.heads is None else (c.heads[l].tolist() if l in c.heads else [])
        for c in e.comps:
            if c.kind == "key":
                for h in heads_of(c):
                    k[:, h, c.pos] = k[:, h, c.pos] * c.val[:, None]
        s = torch.einsum("bhqd,bhtd->bhqt", query.float(), k.float()) * scaling
        s = s.masked_fill(~okm, float("-inf"))
        for c in e.comps:
            if c.kind == "bias":
                for h in heads_of(c):
                    for j, t in enumerate(c.pos.tolist()):
                        s[:, h, :, t] = s[:, h, :, t] + torch.where(qp[:, 0] > t, c.val[j], torch.tensor(0.0))
        W = s.softmax(-1)
        for c in e.comps:
            if c.kind == "phi":
                hs = heads_of(c)
                if not hs:
                    continue
                p = c.pos
                for h in hs:
                    Am = W[:, h][..., p].sum(-1)                                # [B, Q]
                    key_ = ("ref", l, h)
                    if q0 == 0 and Q >= e.Tp:
                        rows = okm[:, p].any(-1) & (qp[:, 0] > p.max()) & (qp[:, 0] < e.Tp)
                        e.c[key_] = Am[0][rows].mean() if rows.any() else torch.tensor(1.0)
                    cc = e.c[key_].clamp_min(1e-6)
                    ph = cc * torch.log1p(Am / cc)
                    fu = torch.where(Am > 0, ph / Am.clamp_min(1e-30), torch.zeros_like(Am))
                    fr = (1 - ph) / (1 - Am).clamp_min(1e-30)
                    sc = fr[..., None].expand(-1, -1, KV).clone()
                    sc[..., p] = fu[..., None]
                    W[:, h] = W[:, h] * sc
        out = torch.einsum("bhqt,bhtd->bhqd", W, v.float()).to(query.dtype)
        return out.transpose(1, 2).contiguous(), None
    AttentionInterface.register("ref8", ref)
    mixes = {"bias down + bias up, different heads": lambda: Edit8([Comp("bias", U, lw, hA), Comp("bias", U2, -lw, hB)], T),
             "key down + bias up, different heads": lambda: Edit8([Comp("key", U, torch.full((10,), 0.1), hA), Comp("bias", U2, -lw, hB)], T),
             "phi down + bias up, overlapping heads": lambda: Edit8([Comp("phi", U, None, hA), Comp("bias", U2, -lw, hB)], T),
             "key down + key up, all heads": lambda: Edit8([Comp("key", U, torch.full((10,), 0.1)), Comp("key", U2, torch.full((10,), 3.0))], T)}
    for nm, mk in mixes.items():
        z1 = lp(mk())
        z2 = R3._with_impl(rn, "ref8", lambda: lp(mk()))
        moved = abs(z1 - lp(None))
        g = abs(z1 - z2) < 1e-4 and moved > 1e-4
        print(("PASS" if g else "FAIL"), f"{nm} = explicit reference |d| {abs(z1 - z2):.2e} (moves log p by {moved:.2e})")
        ok &= g
    print(("PASS" if calls[0] > 0 else "FAIL"), f"reference ran in {calls[0]} attention calls")
    ok &= calls[0] > 0
    # 3. selection rules
    sig = {"units": [{"r": 0.0, "req": False} for _ in range(30)]}
    for i, x in ((3, 0.5), (4, 0.4), (5, 0.35), (6, 0.08), (7, -0.4), (8, -0.3)):
        sig["units"][i]["r"] = x
    sig["units"][4]["req"] = True
    for i in range(10, 30):
        sig["units"][i]["r"] = 0.002 * (i % 5 - 2)
    s = outlier_sel(sig)
    want = {3: ("down", 1.0), 5: ("down", 1.0), 7: ("up", 1.0), 8: ("up", 1.0)}
    print(("PASS" if s == want else "FAIL"), f"outlier rule, no cap, r_min floor, unrequested drop: {s}")
    ok &= s == want
    # 4. end to end on 2 wrong items (structure)
    items = wrong_items()
    C = M6.stored()
    for it in [next(x for x in items if x["confirmed"]), items[1]]:
        sg = signal_item(rn, it)
        rec = edit_item(rn, it, sg, C[it["r"]["id"]]["classes"])
        good = set(rec["arms"]) == set(ARMS) and len(sg["units"]) == len(C[it["r"]["id"]]["classes"])
        print(("PASS" if good else "FAIL"), it["r"]["id"], f"signal {sg['n_prefill']} passes {sg['seconds']}s; edits {rec['n_prefill']} passes "
              f"{rec['seconds']}s; outlier selects {len(rec['sel']['outlier'])}, soft {len(rec['sel']['soft p8'])}")
        ok &= good
    print("[selftest] PASS" if ok else "[selftest] FAIL")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("signal")
    s.add_argument("--part", type=int, default=0)
    s.add_argument("--nparts", type=int, default=1)
    s.add_argument("--limit", type=int, default=0)
    e = sp.add_parser("edit")
    e.add_argument("--part", type=int, default=0)
    e.add_argument("--nparts", type=int, default=1)
    e.add_argument("--limit", type=int, default=0)
    sp.add_parser("report")
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"signal": cmd_signal, "edit": cmd_edit, "report": cmd_report, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
