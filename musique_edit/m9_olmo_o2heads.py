"""Option 2 on selected heads, OLMo-3.1-32B-Instruct, MuSiQue dev, all 254 items (PREREG_MUSIQUE.md, "Option 2 on
selected heads", pre-registered 2026-12-15 before any code or run).

  python m9_olmo_o2heads.py run --part i --nparts n   # GPU (resumes)
  python m9_olmo_o2heads.py report                    # CPU: out_o2heads/report.md
  python m9_olmo_o2heads.py selftest                  # CPU: tiny random OLMo-3

Weights as option 2 (m4_olmo_global): alpha_t = exp(-lam max(0, z_t - 1)); edit + log alpha_t on token t's attention logits
for strictly later queries, in the selected heads only (m8's head-restricted 'bias' component).
Heads: top k (layer, head) by sum_t (z_t - 1)+ x direct answer supply of t (cap["AV"], signed, largest).
"""
import argparse
import collections
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE0 = os.environ.get("SELFEDIT_PHASE0", "/blue/schroedern/mariey.upenn/selfedit/phase0")
sys.path.insert(0, HERE)
sys.path.insert(0, PHASE0)
import m0_baseline as m0          # noqa: E402
import m3_olmo_e2e as E           # noqa: E402
import m4_olmo_global as M4       # noqa: E402
import m8_olmo_combo as C8        # noqa: E402

OUT = os.path.join(HERE, "out_o2heads")
LAMBDAS = (0.3, 1.0)
HEADS = ("all", 256, 64)
ARMS = [f"o2 l{l:g} | {h} heads" for l in LAMBDAS for h in HEADS]


def head_set(AV, pos, wt, k):
    """{layer: LongTensor heads} of the top k (layer, head) by sum_t wt_t x AV[l, h, t]; None = all heads."""
    import torch
    if k == "all":
        return None
    L, H = AV.shape[0], AV.shape[1]
    score = (AV[:, :, pos].float() * torch.as_tensor(wt, dtype=torch.float32)[None, None, :]).sum(-1).flatten()
    idx = torch.topk(score, min(int(k), L * H)).indices.tolist()
    hd = collections.defaultdict(list)
    for f in idx:
        hd[f // H].append(f % H)
    return {l: torch.tensor(sorted(v), dtype=torch.long) for l, v in hd.items()}


def weights(rn, it):
    """Option 2 signals exactly as m4_olmo_global.run_item: -> ids, z, region, subject tokens, capture, plain record, tf."""
    import p56_ascale as A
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
    z = score * len(reg)
    regs = np.array([i for i in reg if i not in R_all], dtype=int)
    return user, offs, r0, ids, z, reg, regs, cap, rn.tok.decode([ids[i] for i in r_span]), src


def run_item(rn, it):
    import torch
    t0 = time.time()
    rn.n_prefill = 0
    r, g = it["r"], it["g"]
    user, offs, r0, ids, z, reg, regs, cap, subj, src = weights(rn, it)
    T, L = len(ids), rn.L
    tf = (rn.answer_ids(g["final"] or " "), rn.answer_ids(r["answer"]))
    plain = E.evaluate2(rn, ids, None, tf)
    rec = {"id": r["id"], "T": T, "subject": subj, "subject_src": src,
           "plain": {"answer": plain["final"], "margin": plain["lp_tf"][1] - plain["lp_tf"][0],
                     "same_as_baseline": m0.norm(plain["final"]) == m0.norm(g["final"])}, "arms": {}, "heads": {}}
    ex = np.clip(z[regs] - 1, 0, None) if len(regs) else np.zeros(0)
    pos = regs[ex > 0]
    wt = ex[ex > 0]
    rec["n_edited_tokens"] = int(len(pos))
    hsets = {h: (head_set(cap["AV"], torch.tensor(pos, dtype=torch.long), wt, h) if len(pos) else None) for h in HEADS}
    for h, hs in hsets.items():
        if hs is not None:
            rec["heads"][str(h)] = {str(l): v.tolist() for l, v in hs.items()}
    P = M4.para_tokens(user, r, offs, r0)
    rec["para_mean"] = {}
    for lam in LAMBDAS:
        a = np.ones(T)
        if len(regs):
            a[regs] = np.exp(-lam * np.clip(z[regs] - 1, 0, None))
        rec["para_mean"][f"{lam:g}"] = [float(a[tk].mean()) for tk in P]
        for h in HEADS:
            arm = f"o2 l{lam:g} | {h} heads"
            if not len(pos):
                rec["arms"][arm] = dict(rec["plain"], no_edit=True)
                continue
            lw = torch.tensor(np.log(np.maximum(a[pos], 1e-300)), dtype=torch.float32)
            ed = C8.Edit8([C8.Comp("bias", torch.tensor(pos, dtype=torch.long), lw, hsets[h])], T)
            ev = E.evaluate2(rn, ids, ed, tf)
            rec["arms"][arm] = {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0]}
    rec.update(n_prefill=rn.n_prefill, seconds=round(time.time() - t0, 1))
    return rec


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    items = E.load_items()
    items = [x for i, x in enumerate(items) if i % a.nparts == a.part][: a.limit or None]
    out = os.path.join(OUT, f"records.part{a.part}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["r"]["id"] not in done]
    print(f"[o2heads] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    rn = C8.make_runner()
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
    from m1_olmo_cause import boot
    items = {x["r"]["id"]: x for x in E.load_items()}
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "records.part*.jsonl"))) for l in open(f)]
    Gl = {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(M4.OUT, "records.part*.jsonl"))) for l in open(f)}
    fam = lambda i: i.split("__")[1].split("_")[-1]

    def status(it, ans):
        if m0.norm(ans) == m0.norm(it["g"]["final"]):
            return it["base_right"]
        return m0.correct(ans, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0]
    W = [r for r in recs if not items[r["id"]]["base_right"]]
    Rt = [r for r in recs if items[r["id"]]["base_right"]]
    L = []
    P = L.append
    P("# Option 2 on selected heads (OLMo-3.1-32B-Instruct, MuSiQue dev)\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Option 2 on selected heads\". Items {len(recs)} of {len(items)} ({len(Rt)} right, "
      f"{len(W)} wrong). Plain = baseline on {sum(r['plain']['same_as_baseline'] for r in recs)}. Numbers only.\n")
    for lam in LAMBDAS:
        ref = f"o2 l{lam:g} attn"
        same = sum(m0.norm(r["arms"][f"o2 l{lam:g} | all heads"]["answer"]) == m0.norm(Gl[r["id"]]["arms"][ref]["answer"])
                   for r in recs if r["id"] in Gl)
        P(f"Reproduction: o2 l{lam:g} | all heads = global run's {ref} on {same}/{len(recs)}.\n")
    P("| arm | accuracy | fixed (of wrong) | broken (of right) | net | fixed / broken | answers changed | margin change on wrong (95% CI) | prompts edited |")
    P("|---|---|---|---|---|---|---|---|---|")

    def row(name, get, edited=None):
        st = {r["id"]: status(items[r["id"]], get(r)["answer"]) for r in recs}
        fx = sum(st[r["id"]] for r in W)
        br = sum(not st[r["id"]] for r in Rt)
        ch = sum(m0.norm(get(r)["answer"]) != m0.norm(items[r["id"]]["g"]["final"]) for r in recs)
        m, lo, hi = boot([get(r)["margin"] - r["plain"]["margin"] for r in W], [fam(r["id"]) for r in W])
        P(f"| {name} | {sum(st.values())}/{len(recs)} | {fx}/{len(W)} | {br}/{len(Rt)} | {fx - br:+d} | "
          f"{fx / max(br, 1):.2f} | {ch} | {m:+.2f} ({lo:+.2f} to {hi:+.2f}) | {edited if edited is not None else '-'} |")
    for arm in ARMS:
        row(arm, lambda r, arm=arm: r["arms"][arm], sum(not r["arms"][arm].get("no_edit") for r in recs))
    for lam in LAMBDAS:
        ref = f"o2 l{lam:g} attn"
        if all(r["id"] in Gl for r in recs):
            row(f"{ref} (global run, B200)", lambda r, ref=ref: {"answer": Gl[r["id"]]["arms"][ref]["answer"],
                                                                "margin": Gl[r["id"]]["arms"][ref]["margin"] - Gl[r["id"]]["plain"]["margin"] + r["plain"]["margin"]})
    P("\nReferences: best net so far k1 α 0.5 (-10, end-to-end run); clause outlier | 64 heads | power 23 fixed (wrong items only).\n")
    # head sets by depth
    P("## Selected heads by depth quarter (share of the set, pooled over items)\n")
    P("| heads | layers 0-15 | 16-31 | 32-47 | 48-63 | layers touched (median) |\n|---|---|---|---|---|---|")
    for h in ("256", "64"):
        q = np.zeros(4)
        nl = []
        for r in recs:
            hs = r["heads"].get(h)
            if not hs:
                continue
            nl.append(len(hs))
            for l, v in hs.items():
                q[min(3, int(l) * 4 // 64)] += len(v)
        q = q / max(q.sum(), 1)
        P(f"| {h} | " + " | ".join(f"{x:.0%}" for x in q) + f" | {np.median(nl) if nl else 0:.0f} |")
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
    P("\n## By cause label (fixed of items; right: broken of items)\n")
    P("| arm | " + " | ".join(f"{g_} ({len(G[g_])})" for g_ in groups) + " |\n|---|" + "---|" * len(groups))
    for arm in ARMS:
        cells = [str(sum((not status(items[r["id"]], r["arms"][arm]["answer"])) if g_ == "right" else
                         status(items[r["id"]], r["arms"][arm]["answer"]) for r in G[g_])) for g_ in groups]
        P(f"| {arm} | " + " | ".join(cells) + " |")
    P("\n## The 5 confirmed overshadowing cases\n")
    P("| question | " + " | ".join(ARMS) + " |\n|---|" + "---|" * len(ARMS))
    for r in recs:
        it = items[r["id"]]
        if it["confirmed"]:
            P(f"| {it['r']['question'][:50]} (gold {it['r']['answer'][:20]!r}) | " + " | ".join(
                f"{r['arms'][a]['answer'][:24]}{' ✓' if status(it, r['arms'][a]['answer']) else ''}" for a in ARMS) + " |")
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
    rn = C8.make_runner(m, tok)
    ok = True
    ids, _ = rn.encode(rn.chat("Document one says Paris is in France and Lyon is in France too. Question: where is Lyon?"))
    T = len(ids)
    tf = (ids[-3:],)
    lp = lambda ed: E.evaluate2(rn, ids, ed, tf)["lp_tf"][0]
    U = torch.arange(20, 30)
    lw = torch.linspace(-30.0, -0.1, 10)
    # 1. all heads = option 2's VecEdit (through M4's attention function)
    import p56_ascale as A2
    from transformers import AttentionInterface
    d1 = lp(C8.Edit8([C8.Comp("bias", U, lw)], T))
    A2.scaled_attention = M4.attn4
    AttentionInterface.register("ascale", M4.attn4)
    d2 = lp(M4.VecEdit(U, lw))
    A2.scaled_attention = C8.attn8
    AttentionInterface.register("ascale", C8.attn8)
    g = abs(d1 - d2) < 1e-5
    print(("PASS" if g else "FAIL"), f"all heads = option 2 VecEdit |d| {abs(d1 - d2):.2e}")
    ok &= g
    # 2. head set: top-k ranking on a hand-made AV
    AV = torch.zeros(3, 4, 12)
    AV[1, 2, 5] = 5.0
    AV[0, 1, 6] = 3.0
    AV[2, 3, 5] = -4.0
    AV[2, 0, 7] = 1.0
    hs = head_set(AV, torch.tensor([5, 6, 7]), np.array([1.0, 2.0, 0.5]), 2)
    want = {0: [1], 1: [2]}
    g = {l: v.tolist() for l, v in hs.items()} == want and head_set(AV, torch.tensor([5]), np.array([1.0]), "all") is None
    print(("PASS" if g else "FAIL"), f"head ranking by weighted signed supply: {({l: v.tolist() for l, v in hs.items()})}")
    ok &= g
    # 3. selected heads move log p less than all heads but more than nothing; empty selection = plain
    hsel = {0: torch.tensor([0]), 1: torch.tensor([1])}
    z0, za, zs = lp(None), lp(C8.Edit8([C8.Comp("bias", U, lw)], T)), lp(C8.Edit8([C8.Comp("bias", U, lw, hsel)], T))
    ze = lp(C8.Edit8([C8.Comp("bias", U, lw, {})], T))
    g = abs(zs - z0) > 1e-5 and abs(zs - za) > 1e-5 and abs(ze - z0) < 1e-6
    print(("PASS" if g else "FAIL"), f"selected heads change log p ({abs(zs - z0):.2e}) and differ from all heads ({abs(zs - za):.2e}); empty set = plain ({abs(ze - z0):.1e})")
    ok &= g
    # 4. end to end on 2 items
    items = E.load_items()
    for it in [next(x for x in items if x["confirmed"]), next(x for x in items if x["base_right"])]:
        rec = run_item(rn, it)
        good = set(rec["arms"]) == set(ARMS)
        nh = {h: sum(len(v) for v in rec["heads"].get(h, {}).values()) for h in ("256", "64")}
        good &= rec["n_edited_tokens"] == 0 or all(nh[h] == min(int(h), rn.L * m.config.num_attention_heads) for h in nh)
        print(("PASS" if good else "FAIL"), it["r"]["id"], f"prefills {rec['n_prefill']}, {rec['seconds']}s, "
              f"edited tokens {rec['n_edited_tokens']}, heads {nh}")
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
