"""Amplification variants for the clause outlier rule (PREREG_MUSIQUE.md, "Amplification variants for the clause outlier
rule", pre-registered 2026-12-15 before any code or run). 128 wrong items; selection, suppression and head choice as
m8_olmo_combo's clause outlier | 64 heads | power; only the amplification side changes.

  python m11_olmo_amprules.py run --part i --nparts n   # GPU (resumes)
  python m11_olmo_amprules.py report                    # CPU: out_amprules/report.md
  python m11_olmo_amprules.py selftest                  # CPU: tiny random OLMo-3
"""
import argparse
import collections
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m8_olmo_combo as C8        # noqa: E402  (sets up PHASE0 on sys.path)
import m0_baseline as m0          # noqa: E402
import m3_olmo_e2e as E           # noqa: E402

OUT = os.path.join(HERE, "out_amprules")
K = 64
DOWN, UP = 0.1, 3.0
Z_HI = 12.0
ARMS = ["power (rerun)", "suppress only", "subject x3", "subject x1.5", "subject redirect", "top-1 amplification",
        "amplify |z| >= 12"]
COMBO = "outlier | 64 heads | power"


# ================================================================================================ redirect edit
class RComp(C8.Comp):
    """Mass-matched redirect: in `heads`, src tokens get their probability under keys x kappa; the mass removed goes to
    pos (the subject) in proportion to its plain attention; all else keeps its plain probability. Queries that see no
    pos token get the plain key-scaling control. force=True: always the control (selftest of the explicit path)."""

    def __init__(self, pos, src, kappa, heads, force=False):
        super().__init__("redirect", pos, None, heads)
        self.src, self.kappa, self.force = src, kappa, force
        self._src = {}
        self.mass = []          # mean moved mass over this layer's heads at the last prompt row (prefill only)

    def src_at(self, device):
        k = str(device)
        if k not in self._src:
            self._src[k] = self.src.to(device)
        return self._src[k]


def redirect_probs(raw, base, src, dst, kappa, force=False):
    """raw [.., Q, KV] scaled logits (fp32), base [Q, KV] 0/-inf -> (probabilities, moved mass [.., Q])."""
    import torch
    S = raw + base
    p = torch.softmax(S, -1)
    raw2 = raw.clone()
    raw2[..., src] = raw[..., src] * kappa
    p2 = torch.softmax(raw2 + base, -1)
    if force:
        return p2, torch.zeros(p.shape[:-1], device=p.device)
    M = (p[..., src] - p2[..., src]).sum(-1, keepdim=True)
    Sd = p[..., dst].sum(-1, keepdim=True)
    fin = p.clone()
    fin[..., src] = p2[..., src]
    fin[..., dst] = p[..., dst] * (1 + M / Sd.clamp_min(1e-30))
    ok = torch.isfinite(base[:, dst]).any(-1)[(None,) * (p.dim() - 2) + (slice(None), None)] & (Sd > 1e-30)
    return torch.where(ok, fin, p2), torch.where(ok[..., 0], M[..., 0], torch.zeros((), device=p.device))


def attn11(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None, **kwargs):
    import torch
    import p56_ascale as A
    e = A.STATE.edit
    if not isinstance(e, C8.Edit8) or not any(c.kind == "redirect" for c in e.comps):
        return C8.attn8(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout,
                        sliding_window=sliding_window, **kwargs)
    l = module.layer_idx
    dev = query.device
    rd = [(c, c.at(l, dev, query.dtype)) for c in e.comps if c.kind == "redirect"]
    rd = [(c, a) for c, a in rd if a is not None]
    sub = C8.Edit8([c for c in e.comps if c.kind != "redirect"], e.Tp)
    sub.c = e.c
    A.STATE.edit = sub
    try:
        out, _ = C8.attn8(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout,
                          sliding_window=sliding_window, **kwargs)
    finally:
        A.STATE.edit = e
    if not rd:
        return out, None
    B, H, Q, D = query.shape
    KV = key.shape[2]
    rep = H // key.shape[1]
    q0 = KV - Q
    sw = sliding_window if (sliding_window is not None and KV > sliding_window) else None
    base, qpos = A._base_mask(Q, KV, q0, sw, dev, torch.float32)
    sc = scaling if scaling is not None else D ** -0.5
    last = (qpos == e.Tp - 1).nonzero().flatten()
    for c, (dst, _, hs) in rd:
        src = c.src_at(dev)
        hs = torch.arange(H, device=dev) if hs is None else hs
        ms = []
        for j in range(0, len(hs), 4):
            h = hs[j:j + 4]
            qh, kh, vh = query[:, h].float(), key[:, h // rep].float(), value[:, h // rep]
            fin, M = redirect_probs(torch.matmul(qh, kh.transpose(-1, -2)) * sc, base, src, dst, c.kappa, c.force)
            out[:, :, h] = torch.matmul(fin.to(vh.dtype), vh).transpose(1, 2).to(out.dtype)
            if len(last) and Q > 1:
                ms += M[0, :, last[0]].tolist()
        if ms:
            c.mass.append(float(np.mean(ms)))
    return out, None


def make_runner(model=None, tok=None):
    import p56_ascale as A
    from transformers import AttentionInterface
    rn = C8.make_runner(model, tok)
    A.scaled_attention = attn11
    AttentionInterface.register("ascale", attn11)
    return rn


# ================================================================================================ arms
def question_subject(rn, r_, user, offs):
    """Self-query on the question alone; -> (reply, located text or None, token positions)."""
    import p56_ascale as A
    q = r_["question"]
    sq = rn.encode(rn.chat(E.SELFQ.format(u=q)))[0]
    reply = rn.tok.decode(E.mo.greedy(rn, sq, 24), skip_special_tokens=True)
    rep = reply.strip().strip('"').strip("'").rstrip(".").rstrip("?").strip()
    a = q.find(rep) if rep else -1
    if a < 0 and rep:
        m_ = re.search(re.escape(rep), q, flags=re.I)
        a = m_.start() if m_ else -1
    if a < 0:
        return reply, None, []
    prompt = rn.chat(user)
    qs = prompt.find(user) + user.rindex(q)
    return reply, q[a:a + len(rep)], A.tokens_in(offs, qs + a, qs + a + len(rep))


def build_arms(UN, sel, z, AV, subj, force=False):
    """-> {arm: [Comp]} (empty list = no edit)."""
    import torch
    T_ = lambda xs, dt=torch.long: torch.tensor(xs, dtype=dt)
    O = {i: v for i, v in sel.items() if v[0] == "down"}
    Es = sorted([i for i, v in sel.items() if v[0] == "up"], key=lambda i: z[i])
    otok = sorted({t for i in O for t in UN[i]["tok"]})
    subj = [t for t in subj if t not in set(otok)]
    sup = []
    if O:
        hsO = C8.head_sets(AV, UN, O, K)["down"]
        sup = [C8.Comp("key", T_(otok), T_([DOWN] * len(otok), torch.float32), hsO)]

    def amp(us):
        if not us:
            return []
        tok = [t for i in us for t in UN[i]["tok"]]
        hs = C8.head_sets(AV, UN, {i: ("up", 1.0) for i in us}, K)["up"]
        return [C8.Comp("key", T_(tok), T_([UP] * len(tok), torch.float32), hs)]

    def boost(f):
        if not subj:
            return []
        hs = C8.head_sets(AV, UN + [{"tok": subj}], {len(UN): ("up", 1.0)}, K)["up"]
        return [C8.Comp("key", T_(subj), T_([f] * len(subj), torch.float32), hs)]
    a = {"power (rerun)": sup + amp(Es), "suppress only": list(sup), "subject x3": sup + boost(3.0),
         "subject x1.5": sup + boost(1.5),
         "subject redirect": ([RComp(T_(subj), T_(otok), DOWN, sup[0].heads, force)] if (O and subj) else list(sup)),
         "top-1 amplification": sup + amp(Es[:1]),
         "amplify |z| >= 12": sup + amp([i for i in Es if z[i] <= -Z_HI])}
    return a


def run_item(rn, it, sig):
    import m5_olmo_amp as M5
    t0 = time.time()
    rn.n_prefill = 0
    r_, g = it["r"], it["g"]
    user, ids, offs, r0, qend, reg = C8.prep(rn, r_)
    T = len(ids)
    UN = M5.unit_tokens(user, r_, offs, r0)
    assert [u["uid"] for u in UN] == [u["uid"] for u in sig["units"]], r_["id"]
    reply, stext, subj = question_subject(rn, r_, user, offs)
    _, _, t_star = E.full_pass(rn, ids, max(1, 3 * rn.L // 16))
    cap = rn.capture(ids, qend, t_star)
    tf = (rn.answer_ids(g["final"] or " "), rn.answer_ids(r_["answer"]))
    plain = E.evaluate2(rn, ids, None, tf)
    rec = {"id": r_["id"], "subject": {"reply": reply, "text": stext, "n_tok": len(subj)},
           "plain": {"answer": plain["final"], "margin": plain["lp_tf"][1] - plain["lp_tf"][0],
                     "same_as_baseline": m0.norm(plain["final"]) == m0.norm(g["final"])}, "arms": {}}
    sel = C8.outlier_sel(sig)
    z = C8.robust_z([u["r"] for u in sig["units"]])
    rec["sel"] = {str(i): [d, round(float(z[i]), 3)] for i, (d, _) in sel.items()}
    for arm, cs in build_arms(UN, sel, z, cap["AV"], subj).items():
        if not cs:
            rec["arms"][arm] = dict(rec["plain"], no_edit=True)
            continue
        ev = E.evaluate2(rn, ids, C8.Edit8(cs, T), tf)
        rec["arms"][arm] = {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0]}
        if isinstance(cs[0], RComp):
            rec["arms"][arm]["mass_last_row"] = round(float(np.mean(cs[0].mass)), 5) if cs[0].mass else None
    rec.update(n_prefill=rn.n_prefill, seconds=round(time.time() - t0, 1))
    return rec


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    S = C8.signals()
    items = [x for x in C8.wrong_items() if x["r"]["id"] in S]
    items = [x for i, x in enumerate(items) if i % a.nparts == a.part][: a.limit or None]
    out = os.path.join(OUT, f"records.part{a.part}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["r"]["id"] not in done]
    print(f"[amprules] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    rn = make_runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = run_item(rn, it, S[it["r"]["id"]])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['r']['id']} {rec['seconds']}s prefills={rec['n_prefill']} subject="
                  f"{rec['subject']['text']!r} (total {time.time() - t0:.0f}s)", flush=True)


# ================================================================================================ report
def cmd_report(a):
    from m1_olmo_cause import boot
    import m6_olmo_target as M6
    items = {x["r"]["id"]: x for x in E.load_items()}
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "records.part*.jsonl"))) for l in open(f)]
    Cb = {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, "out_combo/records*.jsonl")))
          for l in open(f)}
    Cl = M6.stored()
    fam = lambda i: i.split("__")[1].split("_")[-1]

    def right(it, ans):
        if m0.norm(ans) == m0.norm(it["g"]["final"]):
            return it["base_right"]
        return bool(m0.correct(ans, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0])

    def st(it, ans):
        if m0.norm(ans) == m0.norm(it["g"]["final"]):
            return "unchanged"
        return "fixed" if right(it, ans) else "changed"
    inc = lambda x, t: bool(m0.norm(x)) and (m0.norm(x) in m0.norm(t) or (len(m0.norm(t).split()) >= 2 and m0.norm(t) in m0.norm(x)))
    fixed = lambda arm: {r["id"] for r in recs if right(items[r["id"]], r["arms"][arm]["answer"])}
    ref = fixed("power (rerun)")
    L = []
    P = L.append
    P("# Amplification variants for the clause outlier rule (OLMo-3.1-32B-Instruct, MuSiQue dev, wrong answers)\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Amplification variants for the clause outlier rule\". Items {len(recs)} of "
      f"128 wrong. Plain = baseline on {sum(r['plain']['same_as_baseline'] for r in recs)}. All arms at 64 heads. Numbers only.\n")
    same = sum(m0.norm(r["arms"]["power (rerun)"]["answer"]) == m0.norm(Cb[r["id"]]["arms"][COMBO]["answer"]) for r in recs)
    P(f"Reproduction: power (rerun) = combo run's {COMBO} on {same}/{len(recs)}.\n")
    ns = [r["subject"]["n_tok"] for r in recs if r["subject"]["text"]]
    P(f"Question subject located on {len(ns)} of {len(recs)} items; tokens per subject median "
      f"{np.median(ns) if ns else 0:.0f} (max {max(ns) if ns else 0}). Items with a suppressed clause and a subject "
      f"(the redirect acts): {sum(bool(r['subject']['text']) and any(v[0] == 'down' for v in r['sel'].values()) for r in recs)}.\n")
    P("| arm | fixed | changed, still wrong | unchanged | margin change (95% CI) | prompts edited | shared with rerun | gained | lost | changed answers copied from an amplified clause |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        c = collections.Counter(st(items[r["id"]], r["arms"][arm]["answer"]) for r in recs)
        fs = fixed(arm)
        m, lo, hi = boot([r["arms"][arm]["margin"] - r["plain"]["margin"] for r in recs], [fam(r["id"]) for r in recs])
        cp = "-"
        if arm in ("power (rerun)", "top-1 amplification", "amplify |z| >= 12"):
            n = 0
            for r in recs:
                if st(items[r["id"]], r["arms"][arm]["answer"]) != "changed":
                    continue
                ups = sorted([int(u) for u, (d, _) in r["sel"].items() if d == "up"], key=lambda u: r["sel"][str(u)][1])
                ups = {"power (rerun)": ups, "top-1 amplification": ups[:1],
                       "amplify |z| >= 12": [u for u in ups if r["sel"][str(u)][1] <= -Z_HI]}[arm]
                n += any(inc(r["arms"][arm]["answer"], Cl[r["id"]]["classes"][u]["text"]) for u in ups)
            cp = str(n)
        P(f"| {arm} | {c['fixed']} | {c['changed']} | {c['unchanged']} | {m:+.2f} ({lo:+.2f} to {hi:+.2f}) | "
          f"{sum(not r['arms'][arm].get('no_edit') for r in recs)} | {len(fs & ref)} | {len(fs - ref)} | {len(ref - fs)} | {cp} |")
    ms = [r["arms"]["subject redirect"].get("mass_last_row") for r in recs]
    ms = [x for x in ms if x is not None]
    if ms:
        P(f"\nRedirect: attention mass moved onto the subject at the last prompt row, mean over the selected heads: median "
          f"{np.median(ms):.3f} (p10 {np.percentile(ms, 10):.3f}, p90 {np.percentile(ms, 90):.3f}) over {len(ms)} items.")
    P("\n## Subject arms: changed answers that sit in a clause containing the subject\n")
    for arm in ("subject x3", "subject x1.5", "subject redirect"):
        n = tot = 0
        for r in recs:
            if not r["subject"]["text"] or st(items[r["id"]], r["arms"][arm]["answer"]) != "changed":
                continue
            tot += 1
            n += any(inc(r["subject"]["text"], c["text"]) and inc(r["arms"][arm]["answer"], c["text"]) for c in Cl[r["id"]]["classes"])
        P(f"- {arm}: {n} of {tot}")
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
    P("\n## Fixed by cause label\n")
    P("| arm | " + " | ".join(f"{g_} ({len(G[g_])})" for g_ in groups) + " |\n|---|" + "---|" * len(groups))
    for arm in ARMS:
        P(f"| {arm} | " + " | ".join(str(sum(right(items[r['id']], r['arms'][arm]['answer']) for r in G[g_])) for g_ in groups) + " |")
    P("\n## The 5 confirmed overshadowing cases\n")
    P("| question | subject | " + " | ".join(ARMS) + " |\n|---|---|" + "---|" * len(ARMS))
    for r in recs:
        it = items[r["id"]]
        if it["confirmed"]:
            P(f"| {it['r']['question'][:45]} (gold {it['r']['answer'][:18]!r}) | {r['subject']['text']!r} | " + " | ".join(
                f"{r['arms'][a]['answer'][:22]}{' ✓' if right(it, r['arms'][a]['answer']) else ''}" for a in ARMS) + " |")
    P("\n## Subjects (first 15)\n")
    for r in recs[:15]:
        P(f"- {items[r['id']]['r']['question']!r} -> {r['subject']['text']!r} (reply {r['subject']['reply'][:40]!r})")
    txt = "\n".join(L)
    open(os.path.join(OUT, "report.md"), "w").write(txt + "\n")
    print(txt)


# ================================================================================================ selftest
def cmd_selftest(a):
    import torch
    import p56_ascale as A
    import p58_ascale_r3 as R3
    R3.register3()
    ok = True
    # 1. redirect_probs on random rows
    torch.manual_seed(0)
    Q, KV = 12, 12
    raw = torch.randn(2, Q, KV) * 3
    base, _ = A._base_mask(Q, KV, 0, None, "cpu", torch.float32)
    src, dst = torch.tensor([1, 2, 3]), torch.tensor([6, 7])
    p = torch.softmax(raw + base, -1)
    raw2 = raw.clone()
    raw2[..., src] *= 0.1
    p2 = torch.softmax(raw2 + base, -1)
    fin, M = redirect_probs(raw, base, src, dst, 0.1)
    vis = torch.arange(Q) >= 6
    oth = torch.tensor([i for i in range(KV) if i not in (1, 2, 3, 6, 7)])
    g = (torch.allclose(fin.sum(-1), torch.ones(2, Q), atol=1e-5) and torch.allclose(fin[:, vis][..., src], p2[:, vis][..., src])
         and torch.allclose(fin[:, vis][..., oth], p[:, vis][..., oth])
         and torch.allclose(fin[:, vis][..., dst].sum(-1) - p[:, vis][..., dst].sum(-1), (p - p2)[:, vis][..., src].sum(-1), atol=1e-6)
         and torch.allclose(fin[:, ~vis], p2[:, ~vis]) and bool((M[:, ~vis] == 0).all()))
    print(("PASS" if g else "FAIL"), "redirect rows: sum 1; O = control; others = plain; subject gain = M; unseen rows = control")
    ok &= g
    m, tok = A.tiny_model()
    rn = make_runner(m, tok)
    ids, _ = rn.encode(rn.chat("Document one says Paris is in France and Lyon is in France too. Question: where is Lyon?"))
    T = len(ids)
    tf = (ids[-3:],)
    lp = lambda cs: E.evaluate2(rn, ids, C8.Edit8(cs, T) if cs else None, tf)["lp_tf"][0]
    L_, H_ = rn.L, m.config.num_attention_heads
    hs = {0: torch.tensor([0, 1]), L_ - 1: torch.tensor([H_ - 1])}
    sp, dp = torch.arange(20, 25), torch.arange(30, 34)
    ctrl = [C8.Comp("key", sp, torch.full((5,), 0.1), hs)]
    # 2. explicit redirect path forced to the control = SDPA key-scaling control (head indexing, GQA, decode steps)
    d = abs(lp([RComp(dp, sp, 0.1, hs, force=True)]) - lp(ctrl))
    print(("PASS" if d < 1e-4 else "FAIL"), f"redirect forced to control = key x 0.1 control |d| {d:.1e}")
    ok &= d < 1e-4
    # 3. the redirect differs from the control and from plain
    d1, d2 = abs(lp([RComp(dp, sp, 0.1, hs)]) - lp(ctrl)), abs(lp([RComp(dp, sp, 0.1, hs)]) - lp([]))
    print(("PASS" if d1 > 1e-6 and d2 > 1e-6 else "FAIL"), f"redirect moves log p (vs control {d1:.1e}, vs plain {d2:.1e})")
    ok &= d1 > 1e-6 and d2 > 1e-6
    # 4. rerun arm = combo power arm; suppress only = combo power arm restricted to O
    UN = [{"tok": list(range(20, 25))}, {"tok": list(range(30, 34))}, {"tok": list(range(36, 38))}]
    sel = {0: ("down", 1.0), 1: ("up", 1.0), 2: ("up", 1.0)}
    z = np.array([6.0, -4.0, -13.0])
    AV = torch.rand(L_, H_, T)
    arms = build_arms(UN, sel, z, AV, list(range(40, 43)))
    hs8 = C8.head_sets(AV, UN, sel, K)
    d = abs(lp(arms["power (rerun)"]) - lp(C8.build_edit(UN, sel, "power", hs8, T, "outlier").comps))
    d2 = abs(lp(arms["suppress only"]) - lp(C8.build_edit(UN, {0: sel[0]}, "power", hs8, T, "outlier").comps))
    print(("PASS" if max(d, d2) < 1e-6 else "FAIL"), f"rerun = combo power arm |d| {d:.1e}; suppress only = combo O part |d| {d2:.1e}")
    ok &= max(d, d2) < 1e-6
    # 5. arm structure: top-1 = most negative z (unit 2); |z| >= 12 keeps unit 2 only; subject arms boost 40-42
    g = (arms["top-1 amplification"][1].pos.tolist() == [36, 37] and arms["amplify |z| >= 12"][1].pos.tolist() == [36, 37]
         and arms["subject x3"][1].pos.tolist() == [40, 41, 42] and float(arms["subject x1.5"][1].val[0]) == 1.5
         and isinstance(arms["subject redirect"][0], RComp) and len(arms["subject redirect"]) == 1
         and build_arms(UN, {1: sel[1]}, z, AV, [40])["subject redirect"] == [])
    print(("PASS" if g else "FAIL"), "arm components as pre-registered")
    ok &= g
    # 6. end to end on 2 wrong items (structure), stored stage-1 signals
    S = C8.signals()
    for it in [x for x in C8.wrong_items() if x["r"]["id"] in S][:2]:
        rec = run_item(rn, it, S[it["r"]["id"]])
        good = set(rec["arms"]) == set(ARMS)
        print(("PASS" if good else "FAIL"), it["r"]["id"], f"{rec['n_prefill']} passes {rec['seconds']}s, {len(rec['sel'])} clauses, "
              f"subject {rec['subject']['text']!r} ({rec['subject']['n_tok']} tok)")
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
