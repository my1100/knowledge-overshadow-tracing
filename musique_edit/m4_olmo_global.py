"""Global influence-weighted edits on OLMo-3.1-32B-Instruct's MuSiQue dev (PREREG_MUSIQUE.md, "Global influence-weighted
edits", pre-registered 2026-12-12 before any code or run).

  python m4_olmo_global.py run --part i --nparts n   # GPU (resumes)
  python m4_olmo_global.py report                    # CPU: out_global/report.md
  python m4_olmo_global.py selftest                  # CPU: tiny random OLMo-3

Option 2: α_t = exp(-λ max(0, z_t - 1)), z_t = (s share - b share) x region size, region tokens outside the subject.
Option 3: α_p = exp(-max(0, reliance_p) / τ) on every token of paragraph p; reliance = drop of log p(draft) when p's
attention logits get + log 0.1 at layers 24-36 (round 2's reliance).
Attention version: + log α_t on token t's attention logits (all layers, heads, later queries). MLP version: the post-norm
MLP output at t (blocks 0-31) x β_t = β + (1 - β) α_t, β in {0, 0.25}.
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

OUT = os.path.join(HERE, "out_global")
LAMBDAS = (0.1, 0.3, 1.0)
TAUS = (0.5, 1.0, 2.0)
BETAS = (0.0, 0.25)
REL_ALPHA, REL_LO, REL_HI = 0.1, 24, 36
MLP_BLOCKS = (0, 32)
UNTOUCHED = 0.9
ARMS = ([f"o2 l{l:g} {v}" for l in LAMBDAS for v in ("attn", "mlp0", "mlp0.25")] +
        [f"o3 t{t:g} {v}" for t in TAUS for v in ("attn", "mlp0", "mlp0.25")])
REFS = ["k1 a0.5", "k1 a0.1", "k1 mlp 0", "k5 log"]


# ------------------------------------------------------------------------------------------------ per-token edits
class VecEdit:
    """+ lw[i] on the attention logits of key pos[i], for every strictly later query, every layer and head."""

    def __init__(self, pos, lw):
        self.pos, self.lw = pos, lw
        self._dev = {}

    def get(self, device):
        k = str(device)
        if k not in self._dev:
            self._dev[k] = (self.pos.to(device), self.lw.to(device, dtype=__import__("torch").float32))
        return self._dev[k]


class VecMLP:
    """MLP output at pos[i] x beta[i] (blocks in layers; prefill only), via p58's post-norm hook."""

    def __init__(self, pos, beta, layers, Tp, device, dtype):
        self.pos, self.layers, self.Tp = pos, set(layers), Tp
        self.beta = beta.to(device, dtype=dtype)[:, None]


def attn4(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None, **kwargs):
    import torch
    import p56_ascale as A
    import p58_ascale_r3 as R3
    e = A.STATE.edit
    if not isinstance(e, VecEdit):
        return R3.attn3(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout,
                        sliding_window=sliding_window, **kwargs)
    B, H, Q, D = query.shape
    KV = key.shape[2]
    rep = H // key.shape[1]
    k = key.repeat_interleave(rep, 1) if rep > 1 else key
    v = value.repeat_interleave(rep, 1) if rep > 1 else value
    q0 = KV - Q
    sw = sliding_window if (sliding_window is not None and KV > sliding_window) else None
    pos, lw = e.get(query.device)
    base, qpos = A._base_mask(Q, KV, q0, sw, query.device, query.dtype)
    strict = pos[None, :] < qpos[:, None]
    bias = base.clone()
    bias[:, pos] = bias[:, pos] + torch.where(strict, lw[None, :], torch.zeros((), device=query.device)).to(query.dtype)
    out = torch.nn.functional.scaled_dot_product_attention(query, k, v, attn_mask=bias[None, None], scale=scaling)
    return out.transpose(1, 2).contiguous(), None


def make_runner(model=None, tok=None):
    import p56_ascale as A
    from transformers import AttentionInterface
    rn = E.make_runner(model, tok)
    A.scaled_attention = attn4
    AttentionInterface.register("ascale", attn4)
    return rn


# ------------------------------------------------------------------------------------------------ per item
def para_tokens(user, r, offs, r0):
    import p56_ascale as A
    out, cur = [], user.find("# Documents")
    for i, p in enumerate(r["paragraphs"]):
        s = f"Document {i + 1}: {p['title']}\n{p['paragraph_text']}"
        a = user.find(s, cur)
        assert a >= 0, (r["id"], i)
        out.append(A.tokens_in(offs, r0 + a, r0 + a + len(s)))
        cur = a + len(s)
    return out


def run_item(rn, it):
    import torch
    import p56_ascale as A
    import p57_ascale_r2 as P57
    import p58_ascale_r3 as R3
    t0 = time.time()
    rn.n_prefill = 0
    r, g = it["r"], it["g"]
    user = m0.build_prompt(r)
    prompt = rn.chat(user)
    ids, offs = rn.encode(prompt)
    T, L = len(ids), rn.L
    r0 = prompt.find(user)
    qs = r0 + user.rindex(r["question"])
    qe = qs + len(r["question"].rstrip()) - 1
    qend = A.tokens_in(offs, qe, qe + 1)[-1]
    reg = [i for i, (s, e) in enumerate(offs) if s >= r0 and i < qend and e > s]
    p_next, pred, t_star = E.full_pass(rn, ids, max(1, 3 * L // 16))
    cap = rn.capture(ids, qend, t_star)

    def share(v):
        v = np.clip(np.asarray(v, float), 0, None)
        o = np.zeros(T)
        tot = v[reg].sum()
        if tot > 0:
            o[reg] = v[reg] / tot
        return o
    bshare, sshare = share(cap["B"].numpy()), share(cap["s2"].numpy())
    score = sshare - bshare
    tok_s = [rn.tok.decode([i]) for i in ids]
    piece = lambda t: bool(tok_s[t]) and not tok_s[t][0].isspace() and tok_s[t][0].isalnum()
    _, grow = E.candidates(reg, score, bshare, p_next, pred, piece, set())
    R_all, r_span, src, reply = E.subject(rn, user, offs, r0, reg, ids, score, grow)
    draft = rn.answer_ids(g["final"] or " ")
    tf = (draft, rn.answer_ids(r["answer"]))
    plain = E.evaluate2(rn, ids, None, tf)
    rec = {"id": r["id"], "T": T, "subject": rn.tok.decode([ids[i] for i in r_span]), "subject_src": src,
           "plain": {"answer": plain["final"], "margin": plain["lp_tf"][1] - plain["lp_tf"][0],
                     "same_as_baseline": m0.norm(plain["final"]) == m0.norm(g["final"])}}
    # option 2 weights
    z = score * len(reg)
    o2 = {}
    regs = np.array([i for i in reg if i not in R_all])
    for lam in LAMBDAS:
        a = np.ones(T)
        a[regs] = np.exp(-lam * np.clip(z[regs] - 1, 0, None))
        o2[lam] = a
    # option 3 reliance
    P = para_tokens(user, r, offs, r0)
    w = [math.log(REL_ALPHA) if REL_LO <= l * 64.0 / L <= REL_HI else 0.0 for l in range(L)]
    lp0 = P57.lp_seq(rn, ids, draft, None)
    rel = [lp0 - P57.lp_seq(rn, ids, draft, A.Edit(torch.tensor(tk, dtype=torch.long), w)) for tk in P]
    rec["reliance"] = [round(x, 4) for x in rel]
    o3 = {}
    for tau in TAUS:
        a = np.ones(T)
        for tk, x in zip(P, rel):
            a[tk] = math.exp(-max(0.0, x) / tau)
        o3[tau] = a
    layers = R3.blocks(L, MLP_BLOCKS)
    dtype = rn.model.dtype

    def run_w(a):
        pos = np.nonzero(a < 1.0)[0]
        if len(pos) == 0:
            return {"attn": dict(rec["plain"], no_edit=True), "mlp0": dict(rec["plain"], no_edit=True),
                    "mlp0.25": dict(rec["plain"], no_edit=True)}
        pt = torch.tensor(pos, dtype=torch.long)
        av = torch.tensor(a[pos], dtype=torch.float32)
        out = {}
        ev = E.evaluate2(rn, ids, VecEdit(pt, torch.log(av)), tf)
        out["attn"] = {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0]}
        for bt in BETAS:
            me = VecMLP(pt, bt + (1 - bt) * av, layers, T, rn.dev, dtype)
            ev = E.evaluate2(rn, ids, None, tf, mlp=me)
            out[f"mlp{bt:g}"] = {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0]}
        return out
    arms, stats = {}, {}
    for lam, a in o2.items():
        for v_, x in run_w(a).items():
            arms[f"o2 l{lam:g} {v_}"] = x
        stats[f"o2 l{lam:g}"] = {"min": float(a[reg].min()), "mean": float(a[reg].mean()),
                                 "para_mean": [float(a[tk].mean()) for tk in P]}
    for tau, a in o3.items():
        for v_, x in run_w(a).items():
            arms[f"o3 t{tau:g} {v_}"] = x
        stats[f"o3 t{tau:g}"] = {"min": float(a[reg].min()), "mean": float(a[reg].mean()),
                                 "para_mean": [float(a[tk].mean()) for tk in P]}
    rec.update(arms=arms, stats=stats, n_prefill=rn.n_prefill, seconds=round(time.time() - t0, 1))
    return rec


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    items = E.load_items()
    items = [x for i, x in enumerate(items) if i % a.nparts == a.part][: a.limit or None]
    out = os.path.join(OUT, f"records.part{a.part}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["r"]["id"] not in done]
    print(f"[global] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    rn = make_runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = run_item(rn, it)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['r']['id']} T={rec['T']} {rec['seconds']}s prefills={rec['n_prefill']} "
                  f"(total {time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------ report
def cmd_report(a):
    from m1_olmo_cause import boot, holds
    items = {x["r"]["id"]: x for x in E.load_items()}
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "records.part*.jsonl"))) for l in open(f)]
    e2e = {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(E.OUT, "records.part*.jsonl")))
           for l in open(f)}
    fam = lambda i: i.split("__")[1].split("_")[-1]

    def status(it, ans):
        if m0.norm(ans) == m0.norm(it["g"]["final"]):
            return it["base_right"]
        return m0.correct(ans, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0]
    W = [r for r in recs if not items[r["id"]]["base_right"]]
    Rt = [r for r in recs if items[r["id"]]["base_right"]]
    L = []
    P = L.append
    P("# Global influence-weighted edits on OLMo-3.1-32B-Instruct's MuSiQue dev\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Global influence-weighted edits\". Items {len(recs)} of {len(items)} "
      f"({len(Rt)} right, {len(W)} wrong). Numbers only. Plain = baseline on {sum(r['plain']['same_as_baseline'] for r in recs)}.\n")
    P("## All items\n")
    P("| arm | accuracy | fixed (of wrong) | broken (of right) | net | answers changed | margin change on wrong (95% CI) | "
      "nearly untouched: right / wrong | mean α: right / wrong |")
    P("|---|---|---|---|---|---|---|---|---|")

    def row(name, get, stat=None):
        st = {r["id"]: status(items[r["id"]], get(r)["answer"]) for r in recs}
        fx = sum(st[r["id"]] for r in W)
        br = sum(not st[r["id"]] for r in Rt)
        ch = sum(m0.norm(get(r)["answer"]) != m0.norm(items[r["id"]]["g"]["final"]) for r in recs)
        m, lo, hi = boot([get(r)["margin"] - r["plain"]["margin"] for r in W], [fam(r["id"]) for r in W])
        if stat:
            un = f"{sum(r['stats'][stat]['min'] >= UNTOUCHED for r in Rt)} / {sum(r['stats'][stat]['min'] >= UNTOUCHED for r in W)}"
            mu = f"{np.mean([r['stats'][stat]['mean'] for r in Rt]):.3f} / {np.mean([r['stats'][stat]['mean'] for r in W]):.3f}"
        else:
            un = mu = "-"
        P(f"| {name} | {sum(st.values())}/{len(recs)} | {fx}/{len(W)} | {br}/{len(Rt)} | {fx - br:+d} | {ch} | "
          f"{m:+.2f} ({lo:+.2f} to {hi:+.2f}) | {un} | {mu} |")
    for arm in ARMS:
        row(arm, lambda r, arm=arm: r["arms"][arm], " ".join(arm.split()[:2]))
    for ref in REFS:
        if all(r["id"] in e2e for r in recs):
            row(f"{ref} (end-to-end run)", lambda r, ref=ref: {"answer": e2e[r["id"]]["arms"][ref]["answer"],
                                                                 "margin": e2e[r["id"]]["arms"][ref]["margin"] -
                                                                 e2e[r["id"]]["plain"]["margin"] + r["plain"]["margin"]})
    P("\n## By cause label (fixed / items; right: broken / items)\n")
    groups = ["confirmed overshadowing", "other overshadowing (K5 stands)", "stopped short", "cannot use the evidence",
              "other", "perturbation", "right"]

    def grp(it):
        if it["confirmed"]:
            return groups[0]
        if it["cause"] == "right":
            return "right"
        if it["loose_stands"] or it["cause"] == "overshadowing by a distractor":
            return groups[1]
        return it["cause"]
    G = collections.defaultdict(list)
    for r in recs:
        G[grp(items[r["id"]])].append(r)
    P("| arm | " + " | ".join(f"{g_} ({len(G[g_])})" for g_ in groups) + " |\n|---|" + "---|" * len(groups))
    for arm in ARMS:
        cells = [str(sum((not status(items[r["id"]], r["arms"][arm]["answer"])) if g_ == "right" else
                         status(items[r["id"]], r["arms"][arm]["answer"]) for r in G[g_])) for g_ in groups]
        P(f"| {arm} | " + " | ".join(cells) + " |")
    # borrowed paragraph lowest mean α (distractor-source)
    D = [r for r in recs if items[r["id"]]["a"]["cat"] == "distractor-source"]
    P(f"\nBorrowed paragraph gets the lowest mean α of the 20, distractor-source items ({len(D)}): " + ", ".join(
        f"{s}: {sum(holds(items[r['id']]['r']['paragraphs'][int(np.argmin(r['stats'][s]['para_mean']))], items[r['id']]['g']['final']) and not items[r['id']]['r']['paragraphs'][int(np.argmin(r['stats'][s]['para_mean']))]['is_supporting'] for r in D)}"
        for s in [f"o2 l{l:g}" for l in LAMBDAS] + [f"o3 t{t:g}" for t in TAUS]) + ".\n")
    P("## The 5 confirmed overshadowing cases\n")
    for r in recs:
        it = items[r["id"]]
        if not it["confirmed"]:
            continue
        bor = [i for i, p in enumerate(it["r"]["paragraphs"]) if not p["is_supporting"] and holds(p, it["g"]["final"])]
        rel = r["reliance"]
        rk = sorted(range(len(rel)), key=lambda i: -rel[i])
        P(f"**{it['r']['question']}** gold {it['r']['answer']!r}; baseline {it['g']['final']!r}. Borrowed paragraph(s): "
          f"{[i + 1 for i in bor]}; their reliance {[round(rel[i], 2) for i in bor]} (rank {[rk.index(i) + 1 for i in bor]} of 20); "
          f"top reliance: paragraph {rk[0] + 1} ({rel[rk[0]]:.2f}). Mean α of the borrowed paragraph: "
          + ", ".join(f"{s} {np.mean([r['stats'][s]['para_mean'][i] for i in bor]):.2f}" for s in
                      [f"o2 l{l:g}" for l in LAMBDAS] + [f"o3 t{t:g}" for t in TAUS]) + ".\n")
        P("| arm | attention | mlp 0 | mlp 0.25 |\n|---|---|---|---|")
        for s in [f"o2 l{l:g}" for l in LAMBDAS] + [f"o3 t{t:g}" for t in TAUS]:
            cells = []
            for v_ in ("attn", "mlp0", "mlp0.25"):
                x = r["arms"][f"{s} {v_}"]
                cells.append(f"{x['answer'][:24]}{' ✓' if status(it, x['answer']) else ''} ({x['margin']:+.1f})")
            P(f"| {s} | " + " | ".join(cells) + " |")
        P("")
    txt = "\n".join(L)
    open(os.path.join(OUT, "report.md"), "w").write(txt + "\n")
    print(txt)


# ------------------------------------------------------------------------------------------------ selftest
def cmd_selftest(a):
    import torch
    import p56_ascale as A
    import p58_ascale_r3 as R3
    R3.register3()
    m, tok = A.tiny_model()
    rn = make_runner(m, tok)
    ok = True
    ids, _ = rn.encode(rn.chat("Document one says Paris is in France and Lyon is in France too. Question: where is Lyon?"))
    T = len(ids)
    # 1. VecEdit with one constant log α = the scalar logit edit (p56 Edit)
    U = torch.arange(20, 30)
    lw = torch.full((10,), math.log(0.2))
    z1 = E.evaluate2(rn, ids, VecEdit(U, lw), (ids[-3:],))["lp_tf"][0]
    z2 = E.evaluate2(rn, ids, A.Edit(U, [math.log(0.2)] * rn.L), (ids[-3:],))["lp_tf"][0]
    print(("PASS" if abs(z1 - z2) < 1e-5 else "FAIL"), f"VecEdit(constant) = scalar logit edit |d| {abs(z1 - z2):.2e}")
    ok &= abs(z1 - z2) < 1e-5
    # 2. VecEdit with varying weights = the explicit-weights reference (p58 ref_attention via ReaderEdit pieces)
    lw2 = torch.linspace(-3.0, -0.1, 10)
    zv = E.evaluate2(rn, ids, VecEdit(U, lw2), (ids[-3:],))["lp_tf"][0]
    # reference: apply the 10 per-key biases one key at a time is not composable; build an explicit eager pass instead
    import p58_ascale_r3 as R3m
    from transformers import AttentionInterface

    def ref(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None, **kw):
        B, H, Q, D = query.shape
        KV = key.shape[2]
        rep = H // key.shape[1]
        k = key.repeat_interleave(rep, 1)
        v = value.repeat_interleave(rep, 1)
        q0 = KV - Q
        s = torch.einsum("bhqd,bhtd->bhqt", query.float(), k.float()) * scaling
        qp = torch.arange(q0, KV)[:, None]
        kp = torch.arange(KV)[None, :]
        okm = kp <= qp
        if sliding_window is not None:
            okm = okm & (kp > qp - sliding_window)
        s = s.masked_fill(~okm, float("-inf"))
        e = A.STATE.edit
        if isinstance(e, VecEdit):
            for j, t in enumerate(e.pos.tolist()):
                s[..., t] = s[..., t] + torch.where(qp[:, 0] > t, e.lw[j].float(), torch.tensor(0.0))
        out = torch.einsum("bhqt,bhtd->bhqd", s.softmax(-1), v.float()).to(query.dtype)
        return out.transpose(1, 2).contiguous(), None
    AttentionInterface.register("ref4", ref)
    zr = R3m._with_impl(rn, "ref4", lambda: E.evaluate2(rn, ids, VecEdit(U, lw2), (ids[-3:],))["lp_tf"][0])
    print(("PASS" if abs(zv - zr) < 1e-4 else "FAIL"), f"VecEdit(varying) = explicit reference |d| {abs(zv - zr):.2e}")
    ok &= abs(zv - zr) < 1e-4
    # 3. VecMLP with constant beta = p58 MLPEdit; with beta 1 = plain
    layers = R3.blocks(rn.L, MLP_BLOCKS)
    zm1 = E.evaluate2(rn, ids, None, (ids[-3:],), mlp=VecMLP(U, torch.full((10,), 0.25), layers, T, rn.dev, rn.model.dtype))["lp_tf"][0]
    zm2 = E.evaluate2(rn, ids, None, (ids[-3:],), mlp=R3.MLPEdit(U, 0.25, layers, T))["lp_tf"][0]
    zp = E.evaluate2(rn, ids, None, (ids[-3:],))["lp_tf"][0]
    zm3 = E.evaluate2(rn, ids, None, (ids[-3:],), mlp=VecMLP(U, torch.ones(10), layers, T, rn.dev, rn.model.dtype))["lp_tf"][0]
    g3 = abs(zm1 - zm2) < 1e-5 and abs(zm3 - zp) < 1e-6 and abs(zm1 - zp) > 1e-5
    print(("PASS" if g3 else "FAIL"), f"VecMLP(0.25) = MLPEdit(0.25) |d| {abs(zm1 - zm2):.2e}; beta 1 = plain; edit moves output")
    ok &= g3
    # 4. end-to-end on 2 items (structure; weights in range; option 3 uses one reliance pass per paragraph)
    items = E.load_items()
    for it in [next(x for x in items if x["confirmed"]), next(x for x in items if x["base_right"])]:
        rec = run_item(rn, it)
        good = set(rec["arms"]) == set(ARMS) and len(rec["reliance"]) == len(it["r"]["paragraphs"])
        good &= all(0.0 < s_["min"] <= 1.0 and 0.0 < s_["mean"] <= 1.0 for s_ in rec["stats"].values())
        print(("PASS" if good else "FAIL"), it["r"]["id"], f"prefills {rec['n_prefill']}, {rec['seconds']}s, "
              f"o2 λ0.3 mean α {rec['stats']['o2 l0.3']['mean']:.3f}, o3 τ1 mean α {rec['stats']['o3 t1']['mean']:.3f}")
        ok &= good
    print("[selftest] PASS" if ok else "[selftest] FAIL")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--part", type=int, default=0)
    r.add_argument("--nparts", type=int, default=1)
    r.add_argument("--limit", type=int, default=0)
    sp.add_parser("report")
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
