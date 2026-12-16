"""Outlier units by two-way reliance on OLMo-3.1-32B-Instruct's MuSiQue dev (PREREG_MUSIQUE.md, "Outlier units by two-way
reliance", pre-registered 2026-12-12 before any code or run; the plan doc's "Proposed: edit only the outlier units").

  python m7_olmo_outlier.py run --part i --nparts n   # GPU (resumes)
  python m7_olmo_outlier.py report                    # CPU: out_outlier/report.md
  python m7_olmo_outlier.py selftest                  # CPU: tiny random OLMo-3

Units = the 20 paragraphs. r_u = (l_up - l_down)/2, c_u = (l_up + l_down)/2 - l0, logits of u's keys -/+ log 4 at layers
24-36; z_u = (r_u - med r) / (1.4826 MAD r). Hard: O (z >= z0, r >= 0.3, <= 2) -log 10, E (z <= -z0, r <= -0.3, <= 1)
+log 2. Sigmoid: log α_u = -B σ(k(z - z0)) + B_up σ(k(-z - z0)) for |r| >= 0.3. Unrequested check: no down edit on a unit
the question reads at or above the region average.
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
PHASE0 = "/blue/schroedern/mariey.upenn/selfedit/phase0"
sys.path.insert(0, HERE)
sys.path.insert(0, PHASE0)
import m0_baseline as m0          # noqa: E402
import m3_olmo_e2e as E           # noqa: E402
import m4_olmo_global as M4       # noqa: E402

OUT = os.path.join(HERE, "out_outlier")
KAPPA = 4.0
BAND = (24, 36)
R_MIN = 0.3
Z0S = (3.5, 2.5)
N_O, N_E = 2, 1
B_DOWN, B_UP, K_SIG = math.log(10), math.log(2), 4.0
ARMS = [f"{rule} z{z0:g}{' unreq' if u else ''}" for z0 in Z0S for rule in ("hard", "sigmoid") for u in (False, True)]


def robust_z(r):
    r = np.asarray(r, float)
    med = float(np.median(r))
    mad = max(float(np.median(np.abs(r - med))), 1e-6)
    return (r - med) / (1.4826 * mad)


def select(r, z, req, z0, unreq):
    """Hard rule -> (O, E) unit indices."""
    O = [i for i in range(len(r)) if z[i] >= z0 and r[i] >= R_MIN and not (unreq and req[i])]
    E_ = [i for i in range(len(r)) if z[i] <= -z0 and r[i] <= -R_MIN]
    O = sorted(O, key=lambda i: (-abs(z[i]), i))[:N_O]
    E_ = sorted(E_, key=lambda i: (-abs(z[i]), i))[:N_E]
    return O, E_


def sig(x):
    return 1.0 / (1.0 + math.exp(-x))


def unit_logw(r, z, req, z0, rule, unreq):
    """-> per-unit log weight added to the unit's attention logits (0 = untouched)."""
    lw = [0.0] * len(r)
    if rule == "hard":
        O, E_ = select(r, z, req, z0, unreq)
        for i in O:
            lw[i] = -B_DOWN
        for i in E_:
            lw[i] = B_UP
        return lw
    for i in range(len(r)):
        if abs(r[i]) < R_MIN:
            continue
        down = 0.0 if (unreq and req[i]) else -B_DOWN * sig(K_SIG * (z[i] - z0))
        x = down + B_UP * sig(K_SIG * (-z[i] - z0))
        lw[i] = x if abs(x) > 1e-4 else 0.0
    return lw


def run_item(rn, it):
    import torch
    import p56_ascale as A
    import p57_ascale_r2 as P57
    t0 = time.time()
    rn.n_prefill = 0
    r_, g = it["r"], it["g"]
    user = m0.build_prompt(r_)
    prompt = rn.chat(user)
    ids, offs = rn.encode(prompt)
    T, L = len(ids), rn.L
    r0 = prompt.find(user)
    qs = r0 + user.rindex(r_["question"])
    qe = qs + len(r_["question"].rstrip()) - 1
    qend = A.tokens_in(offs, qe, qe + 1)[-1]
    reg = [i for i, (s, e) in enumerate(offs) if s >= r0 and i < qend and e > s]
    _, _, t_star = E.full_pass(rn, ids, max(1, 3 * L // 16))
    cap = rn.capture(ids, qend, t_star)
    b = np.clip(cap["B"].numpy().astype(float), 0, None)
    bsh = np.zeros(T)
    if b[reg].sum() > 0:
        bsh[reg] = b[reg] / b[reg].sum()
    P = M4.para_tokens(user, r_, offs, r0)
    req = [float(bsh[tk].mean()) >= 1.0 / len(reg) for tk in P]
    draft = rn.answer_ids(g["final"] or " ")
    tf = (draft, rn.answer_ids(r_["answer"]))
    band = [1.0 if BAND[0] <= l * 64.0 / L <= BAND[1] else 0.0 for l in range(L)]
    l0 = P57.lp_seq(rn, ids, draft, None)
    rr, cc = [], []
    for tk in P:
        pt = torch.tensor(tk, dtype=torch.long)
        ld = P57.lp_seq(rn, ids, draft, A.Edit(pt, [-math.log(KAPPA) * w for w in band]))
        lu = P57.lp_seq(rn, ids, draft, A.Edit(pt, [math.log(KAPPA) * w for w in band]))
        rr.append((lu - ld) / 2)
        cc.append((lu + ld) / 2 - l0)
    z = robust_z(rr)
    plain = E.evaluate2(rn, ids, None, tf)
    rec = {"id": r_["id"], "T": T, "r": [round(x, 4) for x in rr], "c": [round(x, 4) for x in cc],
           "z": [round(float(x), 3) for x in z], "req": req,
           "plain": {"answer": plain["final"], "margin": plain["lp_tf"][1] - plain["lp_tf"][0],
                     "same_as_baseline": m0.norm(plain["final"]) == m0.norm(g["final"])}, "arms": {}}
    done = {}
    for z0 in Z0S:
        for rule in ("hard", "sigmoid"):
            for unreq in (False, True):
                arm = f"{rule} z{z0:g}{' unreq' if unreq else ''}"
                lw = unit_logw(rr, z, req, z0, rule, unreq)
                O, E_ = select(rr, z, req, z0, unreq)
                key = tuple(round(x, 6) for x in lw)
                info = {"lw": [round(x, 4) for x in lw], "O": O, "E": E_}
                if not any(lw):
                    rec["arms"][arm] = dict(rec["plain"], no_edit=True, **info)
                    continue
                if key not in done:
                    pos, w = [], []
                    for tk, x in zip(P, lw):
                        if x:
                            pos += tk
                            w += [x] * len(tk)
                    ev = E.evaluate2(rn, ids, M4.VecEdit(torch.tensor(pos, dtype=torch.long), torch.tensor(w)), tf)
                    done[key] = {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0]}
                rec["arms"][arm] = dict(done[key], **info)
    rec.update(n_prefill=rn.n_prefill, seconds=round(time.time() - t0, 1))
    return rec


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    items = E.load_items()
    items = [x for i, x in enumerate(items) if i % a.nparts == a.part][: a.limit or None]
    out = os.path.join(OUT, f"records.part{a.part}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["r"]["id"] not in done]
    print(f"[outlier] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    rn = M4.make_runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = run_item(rn, it)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['r']['id']} {rec['seconds']}s prefills={rec['n_prefill']} (total {time.time() - t0:.0f}s)", flush=True)


def cmd_report(a):
    from m1_olmo_cause import boot, holds
    items = {x["r"]["id"]: x for x in E.load_items()}
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "records.part*.jsonl"))) for l in open(f)]
    fam = lambda i: i.split("__")[1].split("_")[-1]

    def status(it, ans):
        if m0.norm(ans) == m0.norm(it["g"]["final"]):
            return it["base_right"]
        return m0.correct(ans, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0]
    W = [r for r in recs if not items[r["id"]]["base_right"]]
    Rt = [r for r in recs if items[r["id"]]["base_right"]]
    L = []
    P = L.append
    P("# Outlier units by two-way reliance (OLMo-3.1-32B-Instruct, MuSiQue dev)\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Outlier units by two-way reliance\". Items {len(recs)} ({len(Rt)} right, "
      f"{len(W)} wrong). Units = paragraphs. Plain = baseline on {sum(r['plain']['same_as_baseline'] for r in recs)}. Numbers only.\n")
    allr = np.array([x for r in recs for x in r["r"]])
    allc = np.array([x for r in recs for x in r["c"]])
    sup_c = [c for r in recs for c, p in zip(r["c"], items[r["id"]]["r"]["paragraphs"]) if p["is_supporting"]]
    P(f"r (nats), all paragraphs: median {np.median(allr):+.3f}, 90th / 99th percentile of |r| {np.percentile(np.abs(allr), 90):.2f} / "
      f"{np.percentile(np.abs(allr), 99):.2f}; |r| >= {R_MIN}: {np.mean(np.abs(allr) >= R_MIN):.1%} of paragraphs. c: median "
      f"{np.median(allc):+.3f}; supporting paragraphs with c < 0: {np.mean(np.array(sup_c) < 0):.0%} (all paragraphs "
      f"{np.mean(allc < 0):.0%}). Paragraphs the question reads above average: {np.mean([x for r in recs for x in r['req']]):.0%}.\n")
    P("## Gate check and results\n")
    P("| arm | prompts edited: right / wrong | wrong: fixed | wrong: changed, still wrong | wrong: unchanged | right: broken | net | margin change on wrong (95% CI) |")
    P("|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        ed = lambda rs: sum(not r["arms"][arm].get("no_edit") for r in rs)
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
        br = sum(not status(items[r["id"]], r["arms"][arm]["answer"]) for r in Rt)
        m, lo, hi = boot([r["arms"][arm]["margin"] - r["plain"]["margin"] for r in W], [fam(r["id"]) for r in W])
        P(f"| {arm} | {ed(Rt)}/{len(Rt)} ({ed(Rt) / len(Rt):.0%}) / {ed(W)}/{len(W)} ({ed(W) / len(W):.0%}) | {fx} | {ch} | {un} | "
          f"{br} | {fx - br:+d} | {m:+.2f} ({lo:+.2f} to {hi:+.2f}) |")
    P("\n## Where the outliers land (hard rule)\n")
    P("| arm | wrong distractor-source edited: O holds the borrowed paragraph | wrong: E is supporting | right edited: O includes a supporting paragraph | O size (mean) |")
    P("|---|---|---|---|---|")
    D = [r for r in W if items[r["id"]]["a"]["cat"] == "distractor-source"]
    for arm in [a_ for a_ in ARMS if a_.startswith("hard")]:
        dd = [r for r in D if r["arms"][arm]["O"]]
        hit = sum(any((not items[r["id"]]["r"]["paragraphs"][i]["is_supporting"]) and holds(items[r["id"]]["r"]["paragraphs"][i], items[r["id"]]["g"]["final"])
                      for i in r["arms"][arm]["O"]) for r in dd)
        ee = [r for r in W if r["arms"][arm]["E"]]
        es = sum(items[r["id"]]["r"]["paragraphs"][r["arms"][arm]["E"][0]]["is_supporting"] for r in ee)
        ro = [r for r in Rt if r["arms"][arm]["O"]]
        rs = sum(any(items[r["id"]]["r"]["paragraphs"][i]["is_supporting"] for i in r["arms"][arm]["O"]) for r in ro)
        osz = np.mean([len(r["arms"][arm]["O"]) for r in recs if r["arms"][arm]["O"]]) if any(r["arms"][arm]["O"] for r in recs) else 0
        P(f"| {arm} | {hit}/{len(dd)} | {es}/{len(ee)} | {rs}/{len(ro)} | {osz:.2f} |")
    groups = ["confirmed overshadowing", "other overshadowing (K5 stands)", "stopped short", "cannot use the evidence", "other", "perturbation"]

    def grp(it):
        if it["confirmed"]:
            return groups[0]
        if it["loose_stands"] or it["cause"] == "overshadowing by a distractor":
            return groups[1]
        return it["cause"]
    G = collections.defaultdict(list)
    for r in W:
        G[grp(items[r["id"]])].append(r)
    P("\n## Wrong answers fixed by cause label (edited / items in parentheses for the first arm)\n")
    P("| arm | " + " | ".join(f"{g_} ({len(G[g_])})" for g_ in groups) + " |\n|---|" + "---|" * len(groups))
    for arm in ARMS:
        P(f"| {arm} | " + " | ".join(f"{sum(status(items[r['id']], r['arms'][arm]['answer']) for r in G[g_])} "
                                    f"(ed {sum(not r['arms'][arm].get('no_edit') for r in G[g_])})" for g_ in groups) + " |")
    P("\n## The 5 confirmed overshadowing cases\n")
    for r in W:
        it = items[r["id"]]
        if not it["confirmed"]:
            continue
        ps = it["r"]["paragraphs"]
        tag = lambda i: ("supporting" if ps[i]["is_supporting"] else ("borrowed" if holds(ps[i], it["g"]["final"]) else "other"))
        top = sorted(range(len(r["r"])), key=lambda i: -abs(r["z"][i]))[:4]
        P(f"**{it['r']['question']}** gold {it['r']['answer']!r}; baseline {it['g']['final']!r}. Largest |z|: "
          + "; ".join(f"paragraph {i + 1} ({tag(i)}) r {r['r'][i]:+.2f}, c {r['c'][i]:+.2f}, z {r['z'][i]:+.1f}" for i in top) + ".\n")
        P("| arm | O | E | answer | margin |\n|---|---|---|---|---|")
        for arm in ARMS:
            x = r["arms"][arm]
            P(f"| {arm} | {[i + 1 for i in x['O']]} | {[i + 1 for i in x['E']]} | {x['answer'][:36]}{' ✓' if status(it, x['answer']) else ''} | {x['margin']:+.1f} |")
        P("")
    txt = "\n".join(L)
    open(os.path.join(OUT, "report.md"), "w").write(txt + "\n")
    print(txt)


def cmd_selftest(a):
    import p56_ascale as A
    import p58_ascale_r3 as R3
    ok = True
    # 1. the proposal's example: most r ~ 0.2 (MAD 0.03), one at 0.4 is picked, one at 0.25 is not
    rng = np.random.default_rng(0)
    r = list(0.2 + rng.choice([-0.03, 0.0, 0.03], 18)) + [0.4, 0.25]
    z = robust_z(r)
    O, E_ = select(r, z, [False] * 20, 3.5, False)
    g1 = O == [18] and E_ == [] and z[19] < 3.5
    print(("PASS" if g1 else "FAIL"), f"proposal example: z(0.4) = {z[18]:.1f} picked, z(0.25) = {z[19]:.1f} not; O {O} E {E_}")
    ok &= g1
    # 2. r_min floor, the caps, the unrequested check, E
    r2 = [0.0] * 16 + [0.29, 0.9, 0.8, 0.7]
    r2[0] = -0.6
    z2 = robust_z(r2)
    O2, E2 = select(r2, z2, [False] * 17 + [True, False, False], 3.5, True)
    g2 = 16 not in O2 and O2 == [18, 19] and E2 == [0]
    print(("PASS" if g2 else "FAIL"), f"floor, cap 2, unrequested drop, E: O {O2} E {E2}")
    ok &= g2
    # 3. the sigmoid's stated values: z0 - 1 -> alpha about 0.96, z0 + 1 -> about 0.10; units below r_min untouched
    lw = unit_logw([0.5, 0.5, 0.1], [2.5, 4.5, 9.0], [False] * 3, 3.5, "sigmoid", False)
    a_ = [math.exp(x) for x in lw]
    g3 = abs(a_[0] - 0.96) < 0.01 and abs(a_[1] - 0.10) < 0.01 and lw[2] == 0.0
    print(("PASS" if g3 else "FAIL"), f"sigmoid alphas {[round(x, 3) for x in a_]} (want 0.96, 0.10, 1)")
    ok &= g3
    # 4. end to end on the tiny model (structure) + report dry run
    R3.register3()
    m, tok = A.tiny_model()
    rn = M4.make_runner(m, tok)
    items = E.load_items()
    recs = []
    for it in [next(x for x in items if x["confirmed"]), next(x for x in items if x["base_right"])]:
        rec = run_item(rn, it)
        recs.append(rec)
        good = set(rec["arms"]) == set(ARMS) and len(rec["r"]) == len(it["r"]["paragraphs"])
        print(("PASS" if good else "FAIL"), it["r"]["id"], f"{rec['n_prefill']} prefills, {rec['seconds']}s, max |z| {max(abs(x) for x in rec['z']):.1f}")
        ok &= good
    global OUT
    real, OUT = OUT, os.path.join(OUT, "_dry")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "records.part0.jsonl"), "w") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    try:
        cmd_report(None)
        good = "Gate check" in open(os.path.join(OUT, "report.md")).read()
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
