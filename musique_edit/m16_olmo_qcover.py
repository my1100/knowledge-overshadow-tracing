"""Question coverage (PREREG_MUSIQUE.md, "Question coverage: does the draft depend on every condition of the question?",
pre-registered 2026-12-16 before any code or run). Two-way reliance of the draft on every question unit, all layers and
the 24-36 band; plus the gold x3 amplification arm on the right items (break count). Measurement only.

  python m16_olmo_qcover.py run --part i --nparts n   # GPU (resumes)
  python m16_olmo_qcover.py report                    # CPU: out_qcover/report.md
  python m16_olmo_qcover.py selftest                  # CPU: tiny random OLMo-3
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
sys.path.insert(0, HERE)
import m8_olmo_combo as C8        # noqa: E402  (sets up PHASE0 on sys.path)
import m0_baseline as m0          # noqa: E402
import m3_olmo_e2e as E           # noqa: E402
import m4_olmo_global as M4       # noqa: E402
import m5_olmo_amp as M5          # noqa: E402

OUT = os.path.join(HERE, "out_qcover")
KAPPA = 4.0
SETTINGS = ("all", "band")
GROUPS = ["confirmed overshadowing", "other overshadowing (K5 stands)", "stopped short", "cannot use the evidence", "other",
          "perturbation"]


def q_units(rid):
    """Question units; [] for the 2 items with no unit file (spaCy not on nlpgpu), which are left out of the AUCs."""
    try:
        return M5.units_of(rid)["question_units"]
    except KeyError:
        return []


def q_unit_tokens(user, r_, offs, r0):
    """-> [{uid, text, tok}] for each question unit (tokens inside its characters of the question at the end of user)."""
    import p56_ascale as A
    qs = user.rindex(r_["question"])
    if not q_units(r_["id"]):
        return []
    out, c = [], qs
    for u in q_units(r_["id"]):
        a, b = c, c + len(u["text"])
        assert user[a:b] == u["text"], (r_["id"], u["uid"])
        out.append({"uid": u["uid"], "text": u["text"], "tok": A.tokens_in(offs, r0 + a, r0 + b)})
        c = b
    assert c == qs + len(r_["question"]), r_["id"]
    return out


def layer_w(L, setting):
    return [1.0] * L if setting == "all" else [1.0 if C8.BAND[0] <= l * 64.0 / L <= C8.BAND[1] else 0.0 for l in range(L)]


def two_way(rn, ids, draft, tok, w, l0):
    import torch
    import p56_ascale as A
    import p57_ascale_r2 as P57
    pt = torch.tensor(tok, dtype=torch.long)
    ld = P57.lp_seq(rn, ids, draft, A.Edit(pt, [-math.log(KAPPA) * x for x in w]))
    lu = P57.lp_seq(rn, ids, draft, A.Edit(pt, [math.log(KAPPA) * x for x in w]))
    return round((lu - ld) / 2, 5), round((lu + ld) / 2 - l0, 5)


def run_item(rn, it):
    import torch
    import p57_ascale_r2 as P57
    t0 = time.time()
    rn.n_prefill = 0
    r_, g = it["r"], it["g"]
    user = m0.build_prompt(r_)
    prompt = rn.chat(user)
    ids, offs = rn.encode(prompt)
    r0 = prompt.find(user)
    QU = q_unit_tokens(user, r_, offs, r0)
    draft = rn.answer_ids(g["final"] or " ")
    l0 = P57.lp_seq(rn, ids, draft, None)
    units = []
    for u in QU:
        x = {"uid": u["uid"], "text": u["text"], "n_tok": len(u["tok"])}
        for s in SETTINGS:
            if u["tok"]:
                x[f"r_{s}"], x[f"c_{s}"] = two_way(rn, ids, draft, u["tok"], layer_w(rn.L, s), l0)
            else:
                x[f"r_{s}"], x[f"c_{s}"] = None, None
        units.append(x)
    rec = {"id": r_["id"], "right": it["base_right"], "l0": l0, "units": units}
    if it["base_right"]:
        P = M4.para_tokens(user, r_, offs, r0)
        sup = sorted({t for tk, p in zip(P, r_["paragraphs"]) if p["is_supporting"] for t in tk})
        tf = (draft, rn.answer_ids(r_["answer"]))
        ev = E.evaluate2(rn, ids, M5.Combo(None, torch.tensor(sup, dtype=torch.long), torch.full((len(sup),), 3.0)), tf)
        pl = E.evaluate2(rn, ids, None, tf)
        rec["gold_amp3"] = {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0]}
        rec["plain"] = {"answer": pl["final"], "same_as_baseline": m0.norm(pl["final"]) == m0.norm(g["final"])}
    rec.update(n_prefill=rn.n_prefill, seconds=round(time.time() - t0, 1))
    return rec


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    items = [x for i, x in enumerate(E.load_items()) if i % a.nparts == a.part][: a.limit or None]
    out = os.path.join(OUT, f"records.part{a.part}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["r"]["id"] not in done]
    print(f"[qcover] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    rn = C8.make_runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = run_item(rn, it)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['r']['id']} {len(rec['units'])} units {rec['seconds']}s (total {time.time() - t0:.0f}s)",
                  flush=True)


# ================================================================================================ report
def auc(pos, neg):
    a, b = np.asarray(pos, float), np.asarray(neg, float)
    if not len(a) or not len(b):
        return float("nan")
    return float(np.mean([(x > b).mean() + 0.5 * (x == b).mean() for x in a]))


def auc_ci(pos, neg, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(pos, float), np.asarray(neg, float)
    s = [auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(n)]
    return auc(a, b), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def grp(it):
    if it["confirmed"]:
        return GROUPS[0]
    if it["loose_stands"] or it["cause"] == "overshadowing by a distractor":
        return GROUPS[1]
    return it["cause"]


def rs(rec, s, skip_first=False):
    xs = [u[f"r_{s}"] for k, u in enumerate(rec["units"]) if u[f"r_{s}"] is not None and not (skip_first and k == 0)]
    return xs or [0.0]


FEATS = {  # name -> f(rec); larger = more likely wrong
    "q_min, all layers (primary)": lambda r: -min(rs(r, "all")),
    "q_min, band 24-36": lambda r: -min(rs(r, "band")),
    "q_min over units after the first, all layers": lambda r: -min(rs(r, "all", True)),
    "relative q_min = min r / max |r|, all layers": lambda r: -min(rs(r, "all")) / max(max(abs(x) for x in rs(r, "all")), 1e-9),
    "units with r < 0.1 nats, all layers": lambda r: float(sum(x < 0.1 for x in rs(r, "all"))),
    "draft log p l0 (reference)": lambda r: -r["l0"],
}


def cmd_report(a):
    items = {x["r"]["id"]: x for x in E.load_items()}
    allr = [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "records.part*.jsonl"))) for l in open(f)]
    recs = [r for r in allr if r["units"]]
    W = [r for r in recs if not items[r["id"]]["base_right"]]
    Rt = [r for r in recs if items[r["id"]]["base_right"]]
    L = []
    P = L.append
    P("# Question coverage (OLMo-3.1-32B-Instruct, MuSiQue dev)\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Question coverage\". Items {len(recs)} ({len(Rt)} right, {len(W)} wrong). "
      f"Without question units (left out): {', '.join(r['id'] for r in allr if not r['units']) or 'none'}. "
      f"Question units per item: median {np.median([len(r['units']) for r in recs]):.0f}. Numbers only.\n")
    P("## Signal\n")
    for s in SETTINGS:
        for nm, rr in (("right", Rt), ("wrong", W)):
            v = [min(rs(r, s)) for r in rr]
            P(f"- {s}, {nm}: q_min median {np.median(v):+.3f}, quartiles {np.percentile(v, 25):+.3f} / {np.percentile(v, 75):+.3f}; "
              f"all units r >= 0.1 on {sum(x >= 0.1 for x in v)}/{len(v)}")
    P("\n## AUC for telling wrong drafts from right ones (95% bootstrap)\n")
    P("| feature | AUC (95% CI) |\n|---|---|")
    for nm, f in FEATS.items():
        m, lo, hi = auc_ci([f(r) for r in W], [f(r) for r in Rt])
        P(f"| {nm} | {m:.3f} ({lo:.3f} to {hi:.3f}) |")
    P("\n## By cause label (primary feature, each wrong group against all right items)\n")
    P("| group | n | AUC (95% CI) | q_min median |\n|---|---|---|---|")
    f = FEATS["q_min, all layers (primary)"]
    G = collections.defaultdict(list)
    for r in W:
        G[grp(items[r["id"]])].append(r)
    G["all overshadowing (confirmed + K5 stands)"] = G[GROUPS[0]] + G[GROUPS[1]]
    for g_ in GROUPS + ["all overshadowing (confirmed + K5 stands)"]:
        if not G[g_]:
            continue
        m, lo, hi = auc_ci([f(r) for r in G[g_]], [f(r) for r in Rt])
        P(f"| {g_} | {len(G[g_])} | {m:.3f} ({lo:.3f} to {hi:.3f}) | {np.median([min(rs(r, 'all')) for r in G[g_]]):+.3f} |")
    P("\n## Least relied-on unit (descriptive)\n")
    P("| items | least relied-on unit is the first unit | contains the first hop's entity | example units |\n|---|---|---|---|")
    for nm, rr in (("right", Rt), ("wrong", W)):
        first = ent = 0
        ex = []
        for r in rr:
            v = [u["r_all"] if u["r_all"] is not None else 0.0 for u in r["units"]]
            k = int(np.argmin(v))
            first += k == 0
            dec = items[r["id"]]["r"].get("question_decomposition") or []
            e0 = dec[0]["question"].split(">>")[0].strip() if dec and ">>" in dec[0]["question"] else ""
            ent += bool(e0) and m0.norm(e0) in m0.norm(r["units"][k]["text"])
            if len(ex) < 3:
                ex.append(f"{r['units'][k]['text'].strip()!r} ({v[k]:+.2f})")
        P(f"| {nm} | {first}/{len(rr)} | {ent}/{len(rr)} | {'; '.join(ex)} |")
    P("\n## Gold x3 amplification on the right items (break count)\n")
    golds = lambda it: [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or [])
    c = collections.Counter()
    Rt = [r for r in allr if items[r["id"]]["base_right"]]
    for r in Rt:
        it = items[r["id"]]
        ans = r["gold_amp3"]["answer"]
        c["unchanged" if m0.norm(ans) == m0.norm(it["g"]["final"]) else ("still right" if m0.correct(ans, golds(it))[0] else "broken")] += 1
    P(f"Right items {len(Rt)}: broken {c['broken']}, changed but still right {c['still right']}, unchanged {c['unchanged']}. "
      f"With the stored 39 of 128 fixed (out_amp): net {39 - c['broken']:+d}. Unedited rerun = baseline on "
      f"{sum(r['plain']['same_as_baseline'] for r in Rt)}/{len(Rt)}.")
    txt = "\n".join(L)
    open(os.path.join(OUT, "report.md"), "w").write(txt + "\n")
    print(txt)


# ================================================================================================ selftest
def cmd_selftest(a):
    import torch
    import p56_ascale as A
    import p57_ascale_r2 as P57
    import p58_ascale_r3 as R3
    R3.register3()
    ok = True
    m, tok = A.tiny_model()
    rn = C8.make_runner(m, tok)
    items = E.load_items()
    # 1. unit tokens reproduce the question
    bad = 0
    items_u = [x for x in items if q_units(x["r"]["id"])]
    print(f"items without question units: {[x['r']['id'] for x in items if not q_units(x['r']['id'])]}")
    for it in items_u:
        r_ = it["r"]
        user = m0.build_prompt(r_)
        prompt = rn.chat(user)
        ids, offs = rn.encode(prompt)
        QU = q_unit_tokens(user, r_, offs, prompt.find(user))
        bad += "".join(u["text"] for u in QU) != r_["question"] or not all(u["tok"] for u in QU)
    print(("PASS" if bad == 0 else "FAIL"), f"question units reproduce the question and all have tokens: {len(items_u) - bad}/{len(items_u)}")
    ok &= bad == 0
    # 2. two-way signal = C8.signal_item's formula (band) on the same tokens
    it = items[0]
    r_ = it["r"]
    user = m0.build_prompt(r_)
    prompt = rn.chat(user)
    ids, offs = rn.encode(prompt)
    QU = q_unit_tokens(user, r_, offs, prompt.find(user))
    draft = rn.answer_ids(it["g"]["final"] or " ")
    l0 = P57.lp_seq(rn, ids, draft, None)
    band = [1.0 if C8.BAND[0] <= l * 64.0 / rn.L <= C8.BAND[1] else 0.0 for l in range(rn.L)]
    pt = torch.tensor(QU[1]["tok"], dtype=torch.long)
    ld = P57.lp_seq(rn, ids, draft, A.Edit(pt, [-math.log(C8.KAPPA) * w for w in band]))
    lu = P57.lp_seq(rn, ids, draft, A.Edit(pt, [math.log(C8.KAPPA) * w for w in band]))
    r1, c1 = two_way(rn, ids, draft, QU[1]["tok"], layer_w(rn.L, "band"), l0)
    ra, _ = two_way(rn, ids, draft, QU[1]["tok"], layer_w(rn.L, "all"), l0)
    g = abs(r1 - round((lu - ld) / 2, 5)) < 1e-6 and abs(c1 - round((lu + ld) / 2 - l0, 5)) < 1e-6 and layer_w(rn.L, "band") == band
    print(("PASS" if g else "FAIL"), f"two-way band = C8 formula (r {r1:+.5f}, c {c1:+.5f}); all layers r {ra:+.5f}")
    ok &= g
    # 3. gold amp = out_amp's arm (M5.Combo on supporting-paragraph tokens, x3)
    itr = next(x for x in items if x["base_right"])
    r_ = itr["r"]
    user = m0.build_prompt(r_)
    prompt = rn.chat(user)
    ids, offs = rn.encode(prompt)
    Pp = M4.para_tokens(user, r_, offs, prompt.find(user))
    sup = sorted({t for tk, p in zip(Pp, r_["paragraphs"]) if p["is_supporting"] for t in tk})
    tf = (ids[-3:],)
    lp = lambda ed: E.evaluate2(rn, ids, ed, tf)["lp_tf"][0]
    ed = M5.Combo(None, torch.tensor(sup, dtype=torch.long), torch.full((len(sup),), 3.0))
    d = abs(lp(ed) - lp(M5.Combo(None, torch.tensor(sup, dtype=torch.long), torch.full((len(sup),), 3.0))))
    d2 = abs(lp(ed) - lp(None))
    g = d < 1e-6 and d2 > 1e-6 and len(sup) > 0
    print(("PASS" if g else "FAIL"), f"gold amp3 deterministic |d| {d:.1e}, moves log p by {d2:.1e}, {len(sup)} supporting tokens")
    ok &= g
    # 4. end to end on 2 items (one right, one wrong) + report dry run
    recs = []
    for x in [itr, next(y for y in items if not y["base_right"])]:
        rec = run_item(rn, x)
        recs.append(rec)
        good = len(rec["units"]) == len(q_units(x["r"]["id"])) and (("gold_amp3" in rec) == x["base_right"])
        print(("PASS" if good else "FAIL"), x["r"]["id"], f"{len(rec['units'])} units, {rec['n_prefill']} passes, {rec['seconds']}s")
        ok &= good
    global OUT
    real, OUT = OUT, os.path.join(OUT, "_dry")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "records.part0.jsonl"), "w") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    try:
        cmd_report(None)
        good = "Gold x3 amplification" in open(os.path.join(OUT, "report.md")).read()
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
