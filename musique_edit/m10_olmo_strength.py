"""Clause outlier rule at option-2 strength (PREREG_MUSIQUE.md, "Clause outlier rule at option-2 strength", pre-registered
2026-12-15 before any code or run). 128 wrong items; selection and head sets as m8_olmo_combo; only the strength changes.

  python m10_olmo_strength.py run --part i --nparts n   # GPU (resumes)
  python m10_olmo_strength.py report                    # CPU: out_strength/report.md
  python m10_olmo_strength.py selftest                  # CPU: tiny random OLMo-3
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
sys.path.insert(0, HERE)
import m8_olmo_combo as C8        # noqa: E402  (sets up PHASE0 on sys.path)
import m0_baseline as m0          # noqa: E402
import m3_olmo_e2e as E           # noqa: E402

OUT = os.path.join(HERE, "out_strength")
REMOVE = -1e4
HEADS = (64, "all")
STRENGTHS = ("exp + power", "removal + power", "exp + exp", "exp, suppress only", "power (rerun)")
ARMS = [f"outlier | {h} heads | {s}" for h in HEADS for s in STRENGTHS]
COMBO = {64: "outlier | 64 heads | power", "all": "outlier | all heads | power"}


def comps_for(UN, sel, z, hs, strength):
    """-> list of C8.Comp for one strength; sel = {unit: (dir, w)}; z = robust z per unit; hs = C8.head_sets output."""
    import torch
    out = []
    for d in ("down", "up"):
        us = [i for i, (dd, _) in sel.items() if dd == d]
        if not us:
            continue
        if d == "up" and strength == "exp, suppress only":
            continue
        pos, val = [], []
        for i in us:
            if d == "down":
                f = {"exp + power": -(abs(z[i]) - 1), "removal + power": REMOVE, "exp + exp": -(abs(z[i]) - 1),
                     "exp, suppress only": -(abs(z[i]) - 1), "power (rerun)": 0.1}[strength]
            else:
                f = abs(z[i]) - 1 if strength == "exp + exp" else 3.0
            pos += UN[i]["tok"]
            val += [f] * len(UN[i]["tok"])
        kind = "key" if (strength == "power (rerun)" or (d == "up" and strength != "exp + exp")) else "bias"
        out.append(C8.Comp(kind, torch.tensor(pos, dtype=torch.long), torch.tensor(val, dtype=torch.float32), hs[d]))
    return out


def run_item(rn, it, sig):
    import m5_olmo_amp as M5
    t0 = time.time()
    rn.n_prefill = 0
    r_, g = it["r"], it["g"]
    user, ids, offs, r0, qend, reg = C8.prep(rn, r_)
    T = len(ids)
    UN = M5.unit_tokens(user, r_, offs, r0)
    assert [u["uid"] for u in UN] == [u["uid"] for u in sig["units"]], r_["id"]
    _, _, t_star = E.full_pass(rn, ids, max(1, 3 * rn.L // 16))
    cap = rn.capture(ids, qend, t_star)
    tf = (rn.answer_ids(g["final"] or " "), rn.answer_ids(r_["answer"]))
    plain = E.evaluate2(rn, ids, None, tf)
    rec = {"id": r_["id"], "plain": {"answer": plain["final"], "margin": plain["lp_tf"][1] - plain["lp_tf"][0],
                                     "same_as_baseline": m0.norm(plain["final"]) == m0.norm(g["final"])}, "arms": {}}
    sel = C8.outlier_sel(sig)
    z = C8.robust_z([u["r"] for u in sig["units"]])
    rec["sel"] = {str(i): [d, round(float(z[i]), 3)] for i, (d, _) in sel.items()}
    for h in HEADS:
        hs = C8.head_sets(cap["AV"], UN, sel, h)
        for s in STRENGTHS:
            arm = f"outlier | {h} heads | {s}"
            cs = comps_for(UN, sel, z, hs, s)
            if not cs:
                rec["arms"][arm] = dict(rec["plain"], no_edit=True)
                continue
            ev = E.evaluate2(rn, ids, C8.Edit8(cs, T), tf)
            rec["arms"][arm] = {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0]}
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
    print(f"[strength] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    rn = C8.make_runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = run_item(rn, it, S[it["r"]["id"]])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['r']['id']} {rec['seconds']}s prefills={rec['n_prefill']} (total {time.time() - t0:.0f}s)", flush=True)


def cmd_report(a):
    from m1_olmo_cause import boot
    items = {x["r"]["id"]: x for x in E.load_items()}
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "records.part*.jsonl"))) for l in open(f)]
    ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
    Cb, Gl = ld("out_combo/records*.jsonl"), ld("out_global/records.part*.jsonl")
    fam = lambda i: i.split("__")[1].split("_")[-1]

    def right(it, ans):
        if m0.norm(ans) == m0.norm(it["g"]["final"]):
            return it["base_right"]
        return bool(m0.correct(ans, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0])
    fixed = lambda get: {r["id"] for r in recs if right(items[r["id"]], get(r)["answer"])}
    fo2 = fixed(lambda r: Gl[r["id"]]["arms"]["o2 l1 attn"])
    fcb = fixed(lambda r: Cb[r["id"]]["arms"][COMBO[64]])
    gap = fo2 - fcb
    L = []
    P = L.append
    P("# Clause outlier rule at option-2 strength (OLMo-3.1-32B-Instruct, MuSiQue dev, wrong answers)\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Clause outlier rule at option-2 strength\". Items {len(recs)} of 128 wrong. "
      f"Plain = baseline on {sum(r['plain']['same_as_baseline'] for r in recs)}. Numbers only.\n")
    for h in HEADS:
        arm = f"outlier | {h} heads | power (rerun)"
        same = sum(m0.norm(r["arms"][arm]["answer"]) == m0.norm(Cb[r["id"]]["arms"][COMBO[h]]["answer"]) for r in recs)
        P(f"Reproduction: {arm} = combo run's {COMBO[h]} on {same}/{len(recs)}.\n")
    P(f"Option 2 λ 1 attention fixes {len(fo2)}; the combo arm {COMBO[64]} {len(fcb)}; fixed by option 2 only: {len(gap)}.\n")
    P("| arm | fixed | changed, still wrong | unchanged | margin change (95% CI) | prompts edited | shared with option 2 | of the option-2-only fixes |")
    P("|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        fx = ch = un = 0
        for r in recs:
            it = items[r["id"]]
            ans = r["arms"][arm]["answer"]
            if m0.norm(ans) == m0.norm(it["g"]["final"]):
                un += 1
            elif right(it, ans):
                fx += 1
            else:
                ch += 1
        fs = fixed(lambda r, arm=arm: r["arms"][arm])
        m, lo, hi = boot([r["arms"][arm]["margin"] - r["plain"]["margin"] for r in recs], [fam(r["id"]) for r in recs])
        P(f"| {arm} | {fx} | {ch} | {un} | {m:+.2f} ({lo:+.2f} to {hi:+.2f}) | {sum(not r['arms'][arm].get('no_edit') for r in recs)} | "
          f"{len(fs & fo2)} | {len(fs & gap)} of {len(gap)} |")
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
    P("| question | " + " | ".join(ARMS) + " |\n|---|" + "---|" * len(ARMS))
    for r in recs:
        it = items[r["id"]]
        if it["confirmed"]:
            P(f"| {it['r']['question'][:45]} (gold {it['r']['answer'][:18]!r}) | " + " | ".join(
                f"{r['arms'][a]['answer'][:22]}{' ✓' if right(it, r['arms'][a]['answer']) else ''}" for a in ARMS) + " |")
    txt = "\n".join(L)
    open(os.path.join(OUT, "report.md"), "w").write(txt + "\n")
    print(txt)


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
    UN = [{"tok": list(range(20, 25))}, {"tok": list(range(30, 34))}]
    sel = {0: ("down", 1.0), 1: ("up", 1.0)}
    z = np.array([6.0, -4.0])
    hs = {"down": None, "up": None}
    # 1. power (rerun) = the combo build_edit power arm
    ref = C8.build_edit(UN, sel, "power", hs, T, "outlier")
    d = abs(lp(C8.Edit8(comps_for(UN, sel, z, hs, "power (rerun)"), T)) - lp(ref))
    print(("PASS" if d < 1e-6 else "FAIL"), f"power (rerun) = combo power arm |d| {d:.1e}")
    ok &= d < 1e-6
    # 2. exp suppression = additive bias of -(z-1) = -5 (build_edit additive with lo = -5 on down only)
    c = comps_for(UN, {0: ("down", 1.0)}, z, hs, "exp, suppress only")
    d = abs(lp(C8.Edit8(c, T)) - lp(C8.Edit8([C8.Comp("bias", torch.arange(20, 25), torch.full((5,), -5.0))], T)))
    g = d < 1e-6 and len(comps_for(UN, sel, z, hs, "exp, suppress only")) == 1
    print(("PASS" if g else "FAIL"), f"exp suppress = bias -(z-1), amplification dropped |d| {d:.1e}")
    ok &= g
    # 3. removal = masking the tokens out (explicit -inf via a huge bias reference: -1e4 vs -1e9 identical)
    a1 = lp(C8.Edit8(comps_for(UN, {0: ("down", 1.0)}, z, hs, "removal + power"), T))
    a2 = lp(C8.Edit8([C8.Comp("bias", torch.arange(20, 25), torch.full((5,), -1e9))], T))
    print(("PASS" if abs(a1 - a2) < 1e-5 else "FAIL"), f"removal -1e4 = -1e9 |d| {abs(a1 - a2):.1e}")
    ok &= abs(a1 - a2) < 1e-5
    # 4. exp + exp amplification = bias +(|z|-1) = +3 on E; strengths ordered: removal moves log p at least as much as exp
    c = comps_for(UN, sel, z, hs, "exp + exp")
    g = c[1].kind == "bias" and float(c[1].val[0]) == 3.0 and c[0].kind == "bias" and float(c[0].val[0]) == -5.0
    print(("PASS" if g else "FAIL"), "exp + exp components: down bias -5, up bias +3")
    ok &= g
    # 5. end to end on 2 wrong items (structure), using stored stage-1 signals
    S = C8.signals()
    for it in [x for x in C8.wrong_items() if x["r"]["id"] in S][:2]:
        rec = run_item(rn, it, S[it["r"]["id"]])
        good = set(rec["arms"]) == set(ARMS)
        print(("PASS" if good else "FAIL"), it["r"]["id"], f"{rec['n_prefill']} passes {rec['seconds']}s, {len(rec['sel'])} clauses selected")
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
