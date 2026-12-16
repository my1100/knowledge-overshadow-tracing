"""Amplify overshadowees as well as suppress overshadowers, on OLMo-3.1-32B-Instruct's MuSiQue dev (PREREG_MUSIQUE.md,
"Amplify overshadowees as well as suppress overshadowers", pre-registered 2026-12-12 before any code or run).

  python m5_olmo_amp.py run --part i --nparts n   # GPU (resumes)
  python m5_olmo_amp.py report                    # CPU: out_amp/report.md
  python m5_olmo_amp.py selftest                  # CPU: tiny random OLMo-3

Classification: selfedit/tracer_app_v6 causal rule per paragraph, kappa method (post-RoPE keys x kappa, all layers),
kappa 0.3 / 3.0 on the teacher-forced draft: overshadower if d_down < 0 and d_up > 0, overshadowee if d_down > 0 and
d_up < 0, else not classified. Amplification = overshadowee keys x u (amplification wins on overlap with a base edit).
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
import m4_olmo_global as M4       # noqa: E402

OUT = os.path.join(HERE, "out_amp")
K_DOWN, K_UP = 0.3, 3.0           # tracer defaults (CONTRASTIVE_DEFAULT_KAPPA / _OVERSHADOWEE_KAPPA, scale factors)
US = (1.5, 3.0)
SMALL = 0.05
BASES = ["o2 l1 attn", "o2 l0.3 mlp0", "k5 log", "k5 mlp0"]
ARMS = ([f"base {b}" for b in BASES] + [f"{b} +amp{u:g}" for b in BASES for u in US] +
        [f"tracer u{u:g}" for u in US] + ["suppress osr", ] + [f"amp u{u:g}" for u in US] +
        ["gold amp3", "k5 log + gold amp3"])
EARLIER = {"o2 l1 attn": ("global", "o2 l1 attn"), "o2 l0.3 mlp0": ("global", "o2 l0.3 mlp0"),
           "k5 log": ("e2e", "k5 log"), "k5 mlp0": ("e2e", "k5 mlp 0")}


# ------------------------------------------------------------------------------------------------ clause units
_UNITS = {}


def units_of(rid):
    """The MuSiQue clause/phrase partition (m1_units.py): documents' title + text units."""
    if not _UNITS:
        for f in ("units_dev.jsonl", "units_olmo_extra.jsonl"):
            for l in open(os.path.join(HERE, f)):
                x = json.loads(l)
                _UNITS[x["id"]] = x
    return _UNITS[rid]


def unit_tokens(user, r, offs, r0):
    """-> list of {doc, uid, kind, text, tok} for every document unit (title + clauses), token positions in the prompt."""
    import p56_ascale as A
    U = units_of(r["id"])
    out, cur = [], user.find("# Documents")
    for i, (p, d) in enumerate(zip(r["paragraphs"], U["docs"])):
        head = f"Document {i + 1}: "
        s = f"{head}{p['title']}\n{p['paragraph_text']}"
        a = user.find(s, cur)
        assert a >= 0 and d["title"] == p["title"], (r["id"], i)
        spans = [(a + len(head), a + len(head) + len(p["title"]))]
        c = a + len(head) + len(p["title"]) + 1
        for u in d["units"][1:]:
            spans.append((c, c + len(u["text"])))
            c += len(u["text"])
        assert c == a + len(s), (r["id"], i)
        for u, (x, y) in zip(d["units"], spans):
            assert user[x:y] == u["text"], (r["id"], u["uid"])
            tk = A.tokens_in(offs, r0 + x, r0 + y)
            if tk:
                out.append({"doc": i, "uid": u["uid"], "kind": u["kind"], "text": u["text"], "tok": tk})
        cur = a + len(s)
    return out


# ------------------------------------------------------------------------------------------------ key scaling
class Combo:
    """Post-RoPE keys at pos x kvec (the tracer's kappa), then the base edit (or none) as usual."""

    def __init__(self, base, pos, kvec):
        self.base, self.pos, self.kvec = base, pos, kvec
        self._dev = {}

    def get(self, device, dtype):
        k = (str(device), str(dtype))
        if k not in self._dev:
            self._dev[k] = (self.pos.to(device), self.kvec.to(device, dtype=dtype))
        return self._dev[k]


def attn5(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None, **kwargs):
    import p56_ascale as A
    e = A.STATE.edit
    if isinstance(e, Combo):
        p, kv = e.get(key.device, key.dtype)
        key = key.clone()
        key[:, :, p] = key[:, :, p] * kv[None, None, :, None]
        A.STATE.edit = e.base
        try:
            return M4.attn4(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout,
                            sliding_window=sliding_window, **kwargs)
        finally:
            A.STATE.edit = e
    return M4.attn4(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout,
                    sliding_window=sliding_window, **kwargs)


def make_runner(model=None, tok=None):
    import p56_ascale as A
    from transformers import AttentionInterface
    rn = M4.make_runner(model, tok)
    A.scaled_attention = attn5
    AttentionInterface.register("ascale", attn5)
    return rn


def classify(d_down, d_up):
    """selfedit/tracer_app_v6 intervention.classify_token with one down and one up scale."""
    if d_down < 0 and d_up > 0:
        return "osr", (d_up - d_down) / 2
    if d_down > 0 and d_up < 0:
        return "ose", (d_down - d_up) / 2
    return "none", 0.0


# ------------------------------------------------------------------------------------------------ per item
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
    cands, _ = E.candidates(reg, score, bshare, p_next, pred, piece, R_all)
    U5 = sorted(set().union(*[set(c_) for c_ in cands[:5]])) if cands else []
    draft = rn.answer_ids(g["final"] or " ")
    tf = (draft, rn.answer_ids(r["answer"]))
    plain = E.evaluate2(rn, ids, None, tf)
    rec = {"id": r["id"], "T": T, "plain": {"answer": plain["final"], "margin": plain["lp_tf"][1] - plain["lp_tf"][0],
                                           "same_as_baseline": m0.norm(plain["final"]) == m0.norm(g["final"])}}
    # option 2 weights (as m4)
    z = score * len(reg)
    regs = np.array([i for i in reg if i not in R_all])
    o2 = {}
    for lam in (1.0, 0.3):
        a = np.ones(T)
        a[regs] = np.exp(-lam * np.clip(z[regs] - 1, 0, None))
        o2[lam] = a
    # ---- classification (tracer rule, kappa, per clause/phrase unit)
    P = M4.para_tokens(user, r, offs, r0)
    UN = unit_tokens(user, r, offs, r0)
    lp0 = P57.lp_seq(rn, ids, draft, None)
    cls = []
    for un in UN:
        tk = un["tok"]
        pt = torch.tensor(tk, dtype=torch.long)
        dd = P57.lp_seq(rn, ids, draft, Combo(None, pt, torch.full((len(tk),), K_DOWN))) - lp0
        du = P57.lp_seq(rn, ids, draft, Combo(None, pt, torch.full((len(tk),), K_UP))) - lp0
        c, s = classify(dd, du)
        cls.append({"doc": un["doc"], "uid": un["uid"], "kind": un["kind"], "text": un["text"][:120], "n_tok": len(tk),
                    "d_down": round(dd, 4), "d_up": round(du, 4), "cls": c, "score": round(s, 4)})
    rec["classes"] = cls
    ose = sorted({t for un, c in zip(UN, cls) if c["cls"] == "ose" for t in un["tok"]})
    osr = sorted({t for un, c in zip(UN, cls) if c["cls"] == "osr" for t in un["tok"]})
    sup = sorted({t for tk, p in zip(P, r["paragraphs"]) if p["is_supporting"] for t in tk})
    layers = R3.blocks(L, M4.MLP_BLOCKS)

    def base(name, excl):
        """-> (attention edit or None, MLP edit or None) for a base, without the tokens in excl."""
        ex = set(excl)
        if name.startswith("o2"):
            a = o2[1.0] if name == "o2 l1 attn" else o2[0.3]
            pos = [i for i in np.nonzero(a < 1.0)[0].tolist() if i not in ex]
            if not pos:
                return None, None
            pt = torch.tensor(pos, dtype=torch.long)
            av = torch.tensor(a[pos], dtype=torch.float32)
            if name == "o2 l1 attn":
                return M4.VecEdit(pt, torch.log(av)), None
            return None, M4.VecMLP(pt, av, layers, T, rn.dev, rn.model.dtype)          # mlp 0: beta_t = alpha_t
        pos = [i for i in U5 if i not in ex]
        if not pos:
            return None, None
        pt = torch.tensor(pos, dtype=torch.long)
        if name == "k5 log":
            return R3.PhiEdit(pt, "log", Tp=T), None
        return None, R3.MLPEdit(pt, 0.0, layers, T)

    def amp(edit, pos, u):
        if not pos:
            return edit
        return Combo(edit, torch.tensor(pos, dtype=torch.long), torch.full((len(pos),), float(u)))

    def go(edit, mlp, **kw):
        ev = E.evaluate2(rn, ids, edit, tf, mlp=mlp)
        return {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0], **kw}
    arms = {}
    for b in BASES:
        ae, me = base(b, ())
        arms[f"base {b}"] = go(ae, me)
        for u in US:
            if not ose:
                arms[f"{b} +amp{u:g}"] = dict(arms[f"base {b}"], no_ose=True)
                continue
            ae, me = base(b, ose)
            arms[f"{b} +amp{u:g}"] = go(amp(ae, ose, u), me)
    for u in US:
        pos = osr + ose
        if not pos:
            arms[f"tracer u{u:g}"] = dict(rec["plain"], no_class=True)
        else:
            kv = torch.tensor([K_DOWN] * len(osr) + [u] * len(ose), dtype=torch.float32)
            arms[f"tracer u{u:g}"] = go(Combo(None, torch.tensor(pos, dtype=torch.long), kv), None)
        arms[f"amp u{u:g}"] = go(amp(None, ose, u), None) if ose else dict(rec["plain"], no_ose=True)
    arms["suppress osr"] = (go(Combo(None, torch.tensor(osr, dtype=torch.long), torch.full((len(osr),), K_DOWN)), None)
                            if osr else dict(rec["plain"], no_osr=True))
    arms["gold amp3"] = go(amp(None, sup, 3.0), None)
    ae, _ = base("k5 log", sup)
    arms["k5 log + gold amp3"] = go(amp(ae, sup, 3.0), None)
    rec.update(arms=arms, n_ose=sum(c["cls"] == "ose" for c in cls), n_osr=sum(c["cls"] == "osr" for c in cls),
               n_prefill=rn.n_prefill, seconds=round(time.time() - t0, 1))
    return rec


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    items = [x for x in E.load_items() if not x["base_right"]]           # wrong items only (user, 2026-12-12)
    items = [x for i, x in enumerate(items) if i % a.nparts == a.part][: a.limit or None]
    out = os.path.join(OUT, f"records.part{a.part}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["r"]["id"] not in done]
    print(f"[amp] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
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
                  f"osr={rec['n_osr']} ose={rec['n_ose']} (total {time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------ report
def cmd_report(a):
    from m1_olmo_cause import boot, holds
    items = {x["r"]["id"]: x for x in E.load_items()}
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "records.part*.jsonl"))) for l in open(f)]
    earlier = {"e2e": {}, "global": {}}
    for key, d in (("e2e", E.OUT), ("global", M4.OUT)):
        for f in sorted(glob.glob(os.path.join(d, "records.part*.jsonl"))):
            for l in open(f):
                x = json.loads(l)
                earlier[key][x["id"]] = x
    fam = lambda i: i.split("__")[1].split("_")[-1]
    golds = lambda it: [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or [])

    def status(it, ans):
        if m0.norm(ans) == m0.norm(it["g"]["final"]):
            return it["base_right"]
        return m0.correct(ans, golds(it))[0]
    W = [r for r in recs if not items[r["id"]]["base_right"]]
    L = []
    P = L.append
    P("# Amplify overshadowees as well as suppress overshadowers (OLMo-3.1-32B-Instruct, MuSiQue dev, wrong answers)\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Amplify overshadowees as well as suppress overshadowers\" and its "
      f"amendments (wrong items only; clause/phrase units). Items {len(W)} of "
      f"{sum(not x['base_right'] for x in items.values())} wrong. Numbers only. Plain = baseline on "
      f"{sum(r['plain']['same_as_baseline'] for r in W)}.\n")
    rep = []
    for b in BASES:
        k, arm = EARLIER[b]
        rr = [r for r in W if r["id"] in earlier[k]]
        rep.append(f"{b} {sum(m0.norm(r['arms'][f'base {b}']['answer']) == m0.norm(earlier[k][r['id']]['arms'][arm]['answer']) for r in rr)}/{len(rr)}")
    P("Base reproduction (same answer as the earlier run): " + ", ".join(rep) + ".\n")
    # ---- classification
    cs = [c for r in W for c in r["classes"]]
    n = len(cs)
    P("## Classification (tracer rule, kappa 0.3 / 3.0, per clause/phrase unit)\n")
    P(f"Units {n} ({n / len(W):.0f} per item): overshadowers {sum(c['cls'] == 'osr' for c in cs)} "
      f"({sum(c['cls'] == 'osr' for c in cs) / n:.0%}), overshadowees {sum(c['cls'] == 'ose' for c in cs)} "
      f"({sum(c['cls'] == 'ose' for c in cs) / n:.0%}), not classified {sum(c['cls'] == 'none' for c in cs)} "
      f"({sum(c['cls'] == 'none' for c in cs) / n:.0%}). Classified with both |d| below {SMALL} nats: "
      f"{sum(c['cls'] != 'none' and abs(c['d_down']) < SMALL and abs(c['d_up']) < SMALL for c in cs)}. Per item: overshadowers "
      f"median {np.median([r['n_osr'] for r in W]):.0f}, overshadowees median {np.median([r['n_ose'] for r in W]):.0f}; "
      f"items with no overshadowee {sum(r['n_ose'] == 0 for r in W)}.\n")
    sup = [c for r in W for c in r["classes"] if items[r["id"]]["r"]["paragraphs"][c["doc"]]["is_supporting"]]
    oth = [c for r in W for c in r["classes"] if not items[r["id"]]["r"]["paragraphs"][c["doc"]]["is_supporting"]]
    P("| units | n | overshadower | overshadowee | not classified |\n|---|---|---|---|---|")
    for nm, xs in (("in supporting paragraphs", sup), ("in other paragraphs", oth)):
        P(f"| {nm} | {len(xs)} | {sum(c['cls'] == 'osr' for c in xs)} | {sum(c['cls'] == 'ose' for c in xs)} | "
          f"{sum(c['cls'] == 'none' for c in xs)} |")
    hold = [c for r in W for c in r["classes"] if m0.norm(items[r["id"]]["g"]["final"]) and
            f" {m0.norm(items[r['id']]['g']['final'])} " in f" {m0.norm(c['text'])} "]
    P(f"| containing the wrong answer | {len(hold)} | {sum(c['cls'] == 'osr' for c in hold)} | "
      f"{sum(c['cls'] == 'ose' for c in hold)} | {sum(c['cls'] == 'none' for c in hold)} |")
    goldu = [c for r in W for c in r["classes"] if any(m0.norm(g_) and f" {m0.norm(g_)} " in f" {m0.norm(c['text'])} "
                                                       for g_ in golds(items[r["id"]]))]
    P(f"| containing a gold answer | {len(goldu)} | {sum(c['cls'] == 'osr' for c in goldu)} | "
      f"{sum(c['cls'] == 'ose' for c in goldu)} | {sum(c['cls'] == 'none' for c in goldu)} |")
    P("\nUnit text is stored to 120 characters, so a match past that is missed (rows 3-4 are lower bounds).\n")
    # ---- results
    P("## Results on the wrong answers\n")
    P("| arm | fixed | changed, still wrong | unchanged | margin change (95% CI) |\n|---|---|---|---|---|")
    for arm in ARMS:
        fx = ch = un = 0
        for r in W:
            it = items[r["id"]]
            ans = r["arms"][arm]["answer"]
            if m0.norm(ans) == m0.norm(it["g"]["final"]):
                un += 1
            elif status(it, ans):
                fx += 1
            else:
                ch += 1
        m, lo, hi = boot([r["arms"][arm]["margin"] - r["plain"]["margin"] for r in W], [fam(r["id"]) for r in W])
        P(f"| {arm} | {fx} | {ch} | {un} | {m:+.2f} ({lo:+.2f} to {hi:+.2f}) |")
    P("\n## Amplification against its base (paired, wrong answers)\n")
    P("| arm | newly fixed | newly unfixed | margin change vs base (95% CI) |\n|---|---|---|---|")
    for b in BASES:
        for u in US:
            arm = f"{b} +amp{u:g}"
            sb = {r["id"]: status(items[r["id"]], r["arms"][f"base {b}"]["answer"]) for r in W}
            sa = {r["id"]: status(items[r["id"]], r["arms"][arm]["answer"]) for r in W}
            m, lo, hi = boot([r["arms"][arm]["margin"] - r["arms"][f"base {b}"]["margin"] for r in W], [fam(r["id"]) for r in W])
            P(f"| {arm} | {sum(sa[i] and not sb[i] for i in sa)} | {sum(sb[i] and not sa[i] for i in sa)} | "
              f"{m:+.2f} ({lo:+.2f} to {hi:+.2f}) |")
    # ---- by cause label
    groups = ["confirmed overshadowing", "other overshadowing (K5 stands)", "stopped short", "cannot use the evidence",
              "other", "perturbation"]

    def grp(it):
        if it["confirmed"]:
            return groups[0]
        if it["loose_stands"] or it["cause"] == "overshadowing by a distractor":
            return groups[1]
        return it["cause"]
    G = collections.defaultdict(list)
    for r in W:
        G[grp(items[r["id"]])].append(r)
    P("\n## Fixed by cause label\n")
    P("| arm | " + " | ".join(f"{g_} ({len(G[g_])})" for g_ in groups) + " |\n|---|" + "---|" * len(groups))
    for arm in ARMS:
        P(f"| {arm} | " + " | ".join(str(sum(status(items[r['id']], r['arms'][arm]['answer']) for r in G[g_])) for g_ in groups) + " |")
    # ---- confirmed cases
    P("\n## The 5 confirmed overshadowing cases\n")
    for r in W:
        it = items[r["id"]]
        if not it["confirmed"]:
            continue
        ps = it["r"]["paragraphs"]
        bor = {i for i, p in enumerate(ps) if not p["is_supporting"] and holds(p, it["g"]["final"])}
        per = collections.defaultdict(collections.Counter)
        for c in r["classes"]:
            per[c["doc"]][c["cls"]] += 1
        desc = "; ".join(f"{'supporting' if ps[i]['is_supporting'] else 'borrowed'} {i + 1}: {per[i]['osr']} osr / "
                         f"{per[i]['ose']} ose / {per[i]['none']} none" for i in sorted(per) if ps[i]["is_supporting"] or i in bor)
        top = lambda k: sorted([c for c in r["classes"] if c["cls"] == k], key=lambda c: -c["score"])[:3]
        P(f"**{it['r']['question']}** gold {it['r']['answer']!r}; baseline {it['g']['final']!r}. Units: {desc}. "
          f"Total {r['n_osr']} osr, {r['n_ose']} ose of {len(r['classes'])}.\n")
        P("Top overshadowers: " + "; ".join(f"{c['text'].strip()[:60]!r} (doc {c['doc'] + 1}, {c['score']:.2f})" for c in top('osr')))
        P("\nTop overshadowees: " + "; ".join(f"{c['text'].strip()[:60]!r} (doc {c['doc'] + 1}, {c['score']:.2f})" for c in top('ose')) + "\n")
        P("| arm | answer | margin |\n|---|---|---|")
        for arm in ARMS:
            x = r["arms"][arm]
            P(f"| {arm} | {x['answer'][:40]}{' ✓' if status(it, x['answer']) else ''} | {x['margin']:+.1f} |")
        P("")
    txt = "\n".join(L)
    open(os.path.join(OUT, "report.md"), "w").write(txt + "\n")
    print(txt)


# ------------------------------------------------------------------------------------------------ selftest
def cmd_selftest(a):
    import torch
    import p56_ascale as A
    import p58_ascale_r3 as R3
    from transformers import AttentionInterface
    R3.register3()
    m, tok = A.tiny_model()
    rn = make_runner(m, tok)
    ok = True
    ids, _ = rn.encode(rn.chat("Document one says Paris is in France and Lyon is in France too. Question: where is Lyon?"))
    tf = (ids[-3:],)
    U = torch.arange(20, 30)
    # 1. Combo with a constant kappa = p58's power edit (key scaling) on the same tokens
    z1 = E.evaluate2(rn, ids, Combo(None, U, torch.full((10,), 0.5)), tf)["lp_tf"][0]
    z2 = E.evaluate2(rn, ids, R3.PowerEdit(U, 0.5), tf)["lp_tf"][0]
    print(("PASS" if abs(z1 - z2) < 1e-5 else "FAIL"), f"Combo(const kappa) = power edit |d| {abs(z1 - z2):.2e}")
    ok &= abs(z1 - z2) < 1e-5
    # 2. Combo(base = VecEdit) with varying kappa = explicit reference (keys scaled, then per-key bias)
    U2 = torch.arange(35, 45)
    kv = torch.linspace(0.3, 3.0, 10)
    lw = torch.linspace(-2.0, -0.1, 10)

    calls = [0]

    def ref(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None, **kw):
        calls[0] += 1
        e = A.STATE.edit
        key = key.clone()
        key[:, :, e.pos] = key[:, :, e.pos] * e.kvec[None, None, :, None]
        rep = query.shape[1] // key.shape[1]
        k = key.repeat_interleave(rep, 1)
        v = value.repeat_interleave(rep, 1)
        Q, KV = query.shape[2], k.shape[2]
        s = torch.einsum("bhqd,bhtd->bhqt", query.float(), k.float()) * scaling
        qp = torch.arange(KV - Q, KV)[:, None]
        kp = torch.arange(KV)[None, :]
        okm = kp <= qp
        if sliding_window is not None:
            okm = okm & (kp > qp - sliding_window)
        s = s.masked_fill(~okm, float("-inf"))
        b = e.base
        for j, t in enumerate(b.pos.tolist()):
            s[..., t] = s[..., t] + torch.where(qp[:, 0] > t, b.lw[j].float(), torch.tensor(0.0))
        out = torch.einsum("bhqt,bhtd->bhqd", s.softmax(-1), v.float()).to(query.dtype)
        return out.transpose(1, 2).contiguous(), None
    AttentionInterface.register("ref5", ref)
    cmb = lambda: Combo(M4.VecEdit(U, lw), U2, kv)
    zc = E.evaluate2(rn, ids, cmb(), tf)["lp_tf"][0]
    zr = R3._with_impl(rn, "ref5", lambda: E.evaluate2(rn, ids, cmb(), tf)["lp_tf"][0])
    zn = E.evaluate2(rn, ids, None, tf)["lp_tf"][0]
    g2 = abs(zc - zr) < 1e-4 and calls[0] > 0 and abs(zc - zn) > 1e-4
    print(("PASS" if g2 else "FAIL"), f"Combo(VecEdit, varying kappa) = explicit reference |d| {abs(zc - zr):.2e} "
          f"(reference ran in {calls[0]} attention calls; the edit moves log p by {abs(zc - zn):.2e})")
    ok &= g2
    # 3. kappa 1 with a base = the base alone (log and the logit edit)
    for nm, mk in (("log", lambda: R3.PhiEdit(U, "log", Tp=len(ids))), ("vec", lambda: M4.VecEdit(U, lw))):
        za = E.evaluate2(rn, ids, Combo(mk(), U2, torch.ones(10)), tf)["lp_tf"][0]
        zb = E.evaluate2(rn, ids, mk(), tf)["lp_tf"][0]
        print(("PASS" if abs(za - zb) < 1e-5 else "FAIL"), f"Combo({nm}, kappa 1) = {nm} alone |d| {abs(za - zb):.2e}")
        ok &= abs(za - zb) < 1e-5
    # 4. the tracer's rule
    cases = [((-0.5, 0.4), "osr"), ((0.3, -0.2), "ose"), ((-0.5, -0.4), "none"), ((0.2, 0.1), "none"), ((0.0, 0.5), "none")]
    g = all(classify(*x)[0] == want for x, want in cases)
    print(("PASS" if g else "FAIL"), "classification rule (tracer): consistent signs only")
    ok &= g
    # 5. clause units map exactly onto the prompt text for every wrong item (asserts inside unit_tokens)
    items = E.load_items()
    W = [x for x in items if not x["base_right"]]
    nun = []
    for it in W:
        user = m0.build_prompt(it["r"])
        prompt = rn.chat(user)
        _, offs = rn.encode(prompt)
        nun.append(len(unit_tokens(user, it["r"], offs, prompt.find(user))))
    print("PASS", f"clause units map onto the prompt for all {len(W)} wrong items: units per item min {min(nun)}, "
          f"median {int(np.median(nun))}, max {max(nun)}, total {sum(nun)}")
    # 6. end-to-end on 2 items + report dry run
    recs = []
    for it in [next(x for x in items if x["confirmed"]), next(x for x in items if not x["base_right"] and not x["confirmed"])]:
        rec = run_item(rn, it)
        recs.append(rec)
        nu = sum(1 for d in units_of(it["r"]["id"])["docs"] for u in d["units"])
        good = set(rec["arms"]) == set(ARMS) and 0.9 * nu <= len(rec["classes"]) <= nu
        print(("PASS" if good else "FAIL"), it["r"]["id"], f"prefills {rec['n_prefill']}, {rec['seconds']}s, "
              f"osr {rec['n_osr']}, ose {rec['n_ose']}, unclassified {sum(c['cls'] == 'none' for c in rec['classes'])}")
        ok &= good
    global OUT
    real, OUT = OUT, os.path.join(OUT, "_dry")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "records.part0.jsonl"), "w") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    try:
        cmd_report(None)
        rp = open(os.path.join(OUT, "report.md")).read()
        good = "Classification" in rp and "k5 log + gold amp3" in rp and "Amplification against its base" in rp and "Top overshadowers" in rp
    finally:
        OUT = real
    print(("PASS" if good else "FAIL"), "report dry run")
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
