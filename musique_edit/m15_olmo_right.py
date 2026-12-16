"""Clause outlier rule on the right items (PREREG_MUSIQUE.md, "Clause outlier rule on the right items", pre-registered
2026-12-16 before any code or run). Stage 1 and the edits exactly as m8_olmo_combo's outlier | 64 heads arms.

  python m15_olmo_right.py signal --part i --nparts n   # GPU stage 1 (resumes)
  python m15_olmo_right.py edit --part i --nparts n     # GPU stage 2 (resumes)
  python m15_olmo_right.py report                       # CPU: out_right/report.md
  python m15_olmo_right.py selftest                     # CPU: tiny random OLMo-3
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
import m5_olmo_amp as M5          # noqa: E402

OUT = os.path.join(HERE, "out_right")
K = 64
ARMS = ["power", "additive", "suppress only"]
WRONG_REF = {"power": ("out_combo", "outlier | 64 heads | power"), "additive": ("out_combo", "outlier | 64 heads | additive"),
             "suppress only": ("out_amprules", "suppress only")}


def has_units(rid):
    try:
        M5.units_of(rid)
        return True
    except KeyError:
        return False


def right_items():
    return [x for x in E.load_items() if x["base_right"]]


def arm_edits(UN, sel, AV, T):
    """-> {arm: Edit8 or None}, as the combo run (power, additive) and m11 (suppress only = power's O part)."""
    hs = C8.head_sets(AV, UN, sel, K)
    O = {i: v for i, v in sel.items() if v[0] == "down"}
    return {"power": C8.build_edit(UN, sel, "power", hs, T, "outlier"),
            "additive": C8.build_edit(UN, sel, "additive", hs, T, "outlier"),
            "suppress only": C8.build_edit(UN, O, "power", hs, T, "outlier")}


def edit_item(rn, it, sig):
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
    P = {"answer": plain["final"], "margin": plain["lp_tf"][1] - plain["lp_tf"][0],
         "same_as_baseline": m0.norm(plain["final"]) == m0.norm(g["final"])}
    sel = C8.outlier_sel(sig)
    z = C8.robust_z([u["r"] for u in sig["units"]])
    rec = {"id": r_["id"], "plain": P, "arms": {},
           "sel": {str(i): [d, round(float(z[i]), 3), sig["units"][i]["doc"]] for i, (d, _) in sel.items()}}
    for arm, ed in arm_edits(UN, sel, cap["AV"], T).items():
        if ed is None:
            rec["arms"][arm] = dict(P, no_edit=True)
            continue
        ev = E.evaluate2(rn, ids, ed, tf)
        rec["arms"][arm] = {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0]}
    rec.update(n_prefill=rn.n_prefill, seconds=round(time.time() - t0, 1))
    return rec


def _loop(a, kind):
    os.makedirs(OUT, exist_ok=True)
    items = [x for x in right_items() if has_units(x["r"]["id"])]
    S = signals() if kind == "edit" else None
    if kind == "edit":
        items = [x for x in items if x["r"]["id"] in S]
    items = [x for i, x in enumerate(items) if i % a.nparts == a.part][: a.limit or None]
    out = os.path.join(OUT, f"{'signal' if kind == 'signal' else 'records'}.part{a.part}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["r"]["id"] not in done]
    print(f"[right {kind}] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    rn = C8.make_runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = C8.signal_item(rn, it) if kind == "signal" else edit_item(rn, it, S[it["r"]["id"]])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['r']['id']} {rec['seconds']}s (total {time.time() - t0:.0f}s)", flush=True)


def signals():
    return {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "signal.part*.jsonl"))) for l in open(f)}


# ================================================================================================ report
def cmd_report(a):
    from m1_olmo_cause import boot
    items = {x["r"]["id"]: x for x in E.load_items()}
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "records.part*.jsonl"))) for l in open(f)]
    fam = lambda i: i.split("__")[1].split("_")[-1]
    golds = lambda it: [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or [])

    def right(it, ans):
        if m0.norm(ans) == m0.norm(it["g"]["final"]):
            return it["base_right"]
        return bool(m0.correct(ans, golds(it))[0])

    def st(it, ans):
        same = m0.norm(ans) == m0.norm(it["g"]["final"])
        if it["base_right"]:
            return "unchanged" if same else ("still right" if right(it, ans) else "broken")
        return "unchanged" if same else ("fixed" if right(it, ans) else "changed")
    miss = [i for i, x in items.items() if x["base_right"] and not has_units(i)]
    L = []
    P = L.append
    P("# Clause outlier rule on the right items (OLMo-3.1-32B-Instruct, MuSiQue dev)\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Clause outlier rule on the right items\". Right items run {len(recs)} of "
      f"{sum(x['base_right'] for x in items.values())} (no clause units: {', '.join(miss) or 'none'}). Plain = baseline on "
      f"{sum(r['plain']['same_as_baseline'] for r in recs)}. All arms at 64 heads. Numbers only.\n")
    nO = [sum(v[0] == "down" for v in r["sel"].values()) for r in recs]
    nE = [sum(v[0] == "up" for v in r["sel"].values()) for r in recs]
    sup = lambda r, d: [items[r["id"]]["r"]["paragraphs"][v[2]]["is_supporting"] for v in r["sel"].values() if v[0] == d]
    so, se = [x for r in recs for x in sup(r, "down")], [x for r in recs for x in sup(r, "up")]
    P(f"Selection on right items: prompts with an O clause {sum(n > 0 for n in nO)}, with an E clause {sum(n > 0 for n in nE)}; "
      f"O clauses {sum(nO)} (in a supporting paragraph {np.mean(so) if so else 0:.0%}), E clauses {sum(nE)} (supporting "
      f"{np.mean(se) if se else 0:.0%}).\n")
    P("## Right items\n")
    P("| arm | prompts edited | broken | changed, still right | unchanged | margin change (95% CI) |\n|---|---|---|---|---|---|")
    for arm in ARMS:
        c = collections.Counter(st(items[r["id"]], r["arms"][arm]["answer"]) for r in recs)
        m, lo, hi = boot([r["arms"][arm]["margin"] - r["plain"]["margin"] for r in recs], [fam(r["id"]) for r in recs])
        P(f"| {arm} | {sum(not r['arms'][arm].get('no_edit') for r in recs)} / {len(recs)} | {c['broken']} | "
          f"{c['still right']} | {c['unchanged']} | {m:+.2f} ({lo:+.2f} to {hi:+.2f}) |")
    same = [r for r in recs if r["plain"]["same_as_baseline"]]
    P(f"\nDiagnostic (not pre-registered): on the {len(same)} right items whose unedited rerun = baseline, broken: "
      + "; ".join(f"{arm} {sum(st(items[r['id']], r['arms'][arm]['answer']) == 'broken' for r in same)}" for arm in ARMS)
      + f". Unedited rerun already wrong on {sum(not right(items[r['id']], r['plain']['answer']) for r in recs)} right items.")
    P("\n## With the stored wrong-item results\n")
    P("| arm | wrong: fixed (of 128) | right: broken (of " + str(len(recs)) + ") | net | mean per-item net (95% CI) |\n|---|---|---|---|---|")
    for arm in ARMS:
        d, key = WRONG_REF[arm]
        Wr = {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, d, "records*.jsonl"))) for l in open(f)}
        per = [{"fixed": 1}.get(st(items[i], w["arms"][key]["answer"]), 0) for i, w in Wr.items()]
        per += [{"broken": -1}.get(st(items[r["id"]], r["arms"][arm]["answer"]), 0) for r in recs]
        cl = [fam(i) for i in Wr] + [fam(r["id"]) for r in recs]
        m, lo, hi = boot(per, cl)
        fx, br = sum(x == 1 for x in per), -sum(x == -1 for x in per)
        P(f"| {arm} | {fx} | {-br} | {fx + br:+d} | {m:+.3f} ({lo:+.3f} to {hi:+.3f}) |")
    P("\n## Breaks under power: what was edited\n")
    B = [r for r in recs if st(items[r["id"]], r["arms"]["power"]["answer"]) == "broken"]
    kinds = collections.Counter(("O" if any(v[0] == "down" for v in r["sel"].values()) else "") +
                                ("E" if any(v[0] == "up" for v in r["sel"].values()) else "") for r in B)
    P(f"Broken prompts {len(B)}: with O only {kinds['O']}, E only {kinds['E']}, both {kinds['OE']}. Broken by suppress only "
      f"(O part alone): {sum(st(items[r['id']], r['arms']['suppress only']['answer']) == 'broken' for r in B)}.\n")
    for r in B[:15]:
        it = items[r["id"]]
        P(f"- {it['r']['question'][:80]!r}: {it['g']['final'][:30]!r} -> {r['arms']['power']['answer'][:40]!r} "
          f"(O {sum(v[0] == 'down' for v in r['sel'].values())}, E {sum(v[0] == 'up' for v in r['sel'].values())})")
    txt = "\n".join(L)
    open(os.path.join(OUT, "report.md"), "w").write(txt + "\n")
    print(txt)


# ================================================================================================ selftest
def cmd_selftest(a):
    import torch
    import p56_ascale as A
    import p58_ascale_r3 as R3
    import m11_olmo_amprules as M11
    R3.register3()
    ok = True
    m, tok = A.tiny_model()
    rn = C8.make_runner(m, tok)
    its = [x for x in right_items() if has_units(x["r"]["id"])]
    print(f"right items with units: {len(its)}; without: {[x['r']['id'] for x in right_items() if not has_units(x['r']['id'])]}")
    it = its[0]
    sig = C8.signal_item(rn, it)
    g = len(sig["units"]) > 0 and all(set(u) >= {"uid", "doc", "r", "c", "req"} for u in sig["units"])
    print(("PASS" if g else "FAIL"), f"stage 1 = C8.signal_item: {len(sig['units'])} units, {sig['n_prefill']} passes, {sig['seconds']}s")
    ok &= g
    # arms = the combo arms / m11 suppress only on a forced selection
    r_ = it["r"]
    user, ids, offs, r0, qend, reg = C8.prep(rn, r_)
    T = len(ids)
    UN = M5.unit_tokens(user, r_, offs, r0)
    _, _, t_star = E.full_pass(rn, ids, max(1, 3 * rn.L // 16))
    AV = rn.capture(ids, qend, t_star)["AV"]
    sel = {3: ("down", 1.0), 7: ("up", 1.0), 9: ("up", 1.0)}
    z = np.zeros(len(UN))
    z[3], z[7], z[9] = 6.0, -4.0, -5.0
    tf = (ids[-3:],)
    lp = lambda ed: E.evaluate2(rn, ids, ed, tf)["lp_tf"][0]
    mine = arm_edits(UN, sel, AV, T)
    hs = C8.head_sets(AV, UN, sel, K)
    m11 = M11.build_arms(UN, sel, z, AV, [])
    ds = {"power": abs(lp(mine["power"]) - lp(C8.build_edit(UN, sel, "power", hs, T, "outlier"))),
          "additive": abs(lp(mine["additive"]) - lp(C8.build_edit(UN, sel, "additive", hs, T, "outlier"))),
          "suppress only": abs(lp(mine["suppress only"]) - lp(C8.Edit8(m11["suppress only"], T))),
          "power vs m11 rerun": abs(lp(mine["power"]) - lp(C8.Edit8(m11["power (rerun)"], T)))}
    g = max(ds.values()) < 1e-6 and abs(lp(mine["power"]) - lp(None)) > 1e-6 and arm_edits(UN, {}, AV, T)["power"] is None
    print(("PASS" if g else "FAIL"), "arms = combo / m11 arms: " + ", ".join(f"{k} |d| {v:.1e}" for k, v in ds.items()))
    ok &= g
    # end to end + report dry run
    global OUT
    real, OUT = OUT, os.path.join(OUT, "_dry")
    os.makedirs(OUT, exist_ok=True)
    rec = edit_item(rn, it, sig)
    g = set(rec["arms"]) == set(ARMS)
    print(("PASS" if g else "FAIL"), it["r"]["id"], f"edit stage {rec['n_prefill']} passes, {len(rec['sel'])} selected clauses")
    ok &= g
    with open(os.path.join(OUT, "records.part0.jsonl"), "w") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    try:
        cmd_report(None)
        good = "With the stored wrong-item results" in open(os.path.join(OUT, "report.md")).read()
    finally:
        OUT = real
    print(("PASS" if good else "FAIL"), "report dry run")
    ok &= good
    print("[selftest] PASS" if ok else "[selftest] FAIL")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("signal", "edit"):
        r = sp.add_parser(c)
        r.add_argument("--part", type=int, default=0)
        r.add_argument("--nparts", type=int, default=1)
        r.add_argument("--limit", type=int, default=0)
    sp.add_parser("report")
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"signal": lambda a: _loop(a, "signal"), "edit": lambda a: _loop(a, "edit"), "report": cmd_report,
     "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
