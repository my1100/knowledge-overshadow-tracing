"""Targeted overshadower / overshadowee clauses on OLMo-3.1-32B-Instruct's MuSiQue dev wrong answers (PREREG_MUSIQUE.md,
"Targeted overshadower / overshadowee clauses", pre-registered 2026-12-12 before any code or run).

  python m6_olmo_target.py run        # GPU (resumes)
  python m6_olmo_target.py report     # CPU: out_target/report.md
  python m6_olmo_target.py selftest   # CPU: selection on the stored classification + tiny-model end to end

Reuses the tracer classification of every clause unit stored by m5_olmo_amp.py (out_amp). Magnitude m = min(|d_down|,
|d_up|). Scaling = the tracer's kappa (post-RoPE keys x kappa, all layers and heads), via m5_olmo_amp.Combo.
"""
import argparse
import collections
import glob
import hashlib
import json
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

OUT = os.path.join(HERE, "out_target")
UP, DOWN = 3.0, 0.3
ARMS = ["ose top1 x3", "ose top3 x3", "osr top1 x0.3", "osr top1 + ose top1", "osr top1 + ose top3",
        "soft p2", "soft p8", "ctrl ose top3 by tracer score", "ctrl ose 3 random"]
REFS = {"all ose x1.5": "amp u1.5", "all ose x3": "amp u3", "tracer fix u1.5": "tracer u1.5", "tracer fix u3": "tracer u3",
        "all osr x0.3": "suppress osr", "gold supporting x3": "gold amp3"}


def mag(c):
    return min(abs(c["d_down"]), abs(c["d_up"]))


def stored():
    return {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(M5.OUT, "records.part*.jsonl")))
            for l in open(f)}


def selections(rid, cls):
    """-> {arm: [(unit index, kappa), ...]} from the stored classes of one item (indices into cls)."""
    ose = [i for i, c in enumerate(cls) if c["cls"] == "ose"]
    osr = [i for i, c in enumerate(cls) if c["cls"] == "osr"]
    by_m = lambda xs: sorted(xs, key=lambda i: (-mag(cls[i]), i))
    by_s = lambda xs: sorted(xs, key=lambda i: (-cls[i]["score"], i))
    s = {"ose top1 x3": [(i, UP) for i in by_m(ose)[:1]], "ose top3 x3": [(i, UP) for i in by_m(ose)[:3]],
         "osr top1 x0.3": [(i, DOWN) for i in by_m(osr)[:1]]}
    s["osr top1 + ose top1"] = s["osr top1 x0.3"] + s["ose top1 x3"]
    s["osr top1 + ose top3"] = s["osr top1 x0.3"] + s["ose top3 x3"]
    M = max([mag(cls[i]) for i in ose + osr] or [0.0])
    for p in (2, 8):
        sel = []
        if M > 0:
            for i in ose + osr:
                w = (mag(cls[i]) / M) ** p
                k = 1 + 2 * w if cls[i]["cls"] == "ose" else 1 - 0.7 * w
                if abs(k - 1) > 1e-6:
                    sel.append((i, k))
        s[f"soft p{p}"] = sel
    s["ctrl ose top3 by tracer score"] = [(i, UP) for i in by_s(ose)[:3]]
    rng = np.random.default_rng(int(hashlib.md5(f"rand3:{rid}".encode()).hexdigest(), 16) % (2 ** 32))
    s["ctrl ose 3 random"] = [(int(i), UP) for i in (rng.choice(ose, min(3, len(ose)), replace=False) if ose else [])]
    return s


def run_item(rn, it, rec5):
    import torch
    t0 = time.time()
    rn.n_prefill = 0
    r, g = it["r"], it["g"]
    user = m0.build_prompt(r)
    prompt = rn.chat(user)
    ids, offs = rn.encode(prompt)
    UN = M5.unit_tokens(user, r, offs, prompt.find(user))
    cls = rec5["classes"]
    assert [u["uid"] for u in UN] == [c["uid"] for c in cls], r["id"]          # same units as the stored run
    tf = (rn.answer_ids(g["final"] or " "), rn.answer_ids(r["answer"]))
    plain = E.evaluate2(rn, ids, None, tf)
    rec = {"id": r["id"], "plain": {"answer": plain["final"], "margin": plain["lp_tf"][1] - plain["lp_tf"][0],
                                   "same_as_baseline": m0.norm(plain["final"]) == m0.norm(g["final"])}, "arms": {}, "sel": {}}
    for arm, sel in selections(r["id"], cls).items():
        rec["sel"][arm] = [[i, round(k, 4)] for i, k in sel]
        if not sel:
            rec["arms"][arm] = dict(rec["plain"], no_edit=True)
            continue
        pos, kv = [], []
        for i, k in sel:
            pos += UN[i]["tok"]
            kv += [k] * len(UN[i]["tok"])
        ev = E.evaluate2(rn, ids, M5.Combo(None, torch.tensor(pos, dtype=torch.long), torch.tensor(kv, dtype=torch.float32)), tf)
        rec["arms"][arm] = {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0], "n_units": len(sel)}
    rec.update(n_prefill=rn.n_prefill, seconds=round(time.time() - t0, 1))
    return rec


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    S = stored()
    items = [x for x in E.load_items() if not x["base_right"]][: a.limit or None]
    out = os.path.join(OUT, "records.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["r"]["id"] not in done]
    print(f"[target] {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    rn = M5.make_runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = run_item(rn, it, S[it["r"]["id"]])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['r']['id']} {rec['seconds']}s prefills={rec['n_prefill']} (total {time.time() - t0:.0f}s)", flush=True)


def cmd_report(a):
    from m1_olmo_cause import boot, holds
    items = {x["r"]["id"]: x for x in E.load_items()}
    S = stored()
    recs = [json.loads(l) for l in open(os.path.join(OUT, "records.jsonl"))]
    fam = lambda i: i.split("__")[1].split("_")[-1]

    def status(it, ans):
        if m0.norm(ans) == m0.norm(it["g"]["final"]):
            return it["base_right"]
        return m0.correct(ans, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0]
    W = [r for r in recs if not items[r["id"]]["base_right"]]
    e2e_g = {}
    for f in sorted(glob.glob(os.path.join(HERE, "out_global", "records.part*.jsonl"))):
        for l in open(f):
            x = json.loads(l)
            e2e_g[x["id"]] = x
    L = []
    P = L.append
    P("# Targeted overshadower / overshadowee clauses (OLMo-3.1-32B-Instruct, MuSiQue dev, wrong answers)\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Targeted overshadower / overshadowee clauses\". Items {len(W)}. "
      f"Plain = baseline on {sum(r['plain']['same_as_baseline'] for r in W)}. Magnitude m = min(|d_down|, |d_up|). Numbers only.\n")
    P("| arm | fixed | changed, still wrong | unchanged | margin change (95% CI) | items with no edit | clauses scaled (median) |")
    P("|---|---|---|---|---|---|---|")

    def row(name, get, extra=("-", "-")):
        fx = ch = un = 0
        for r in W:
            it = items[r["id"]]
            ans = get(r)["answer"]
            if m0.norm(ans) == m0.norm(it["g"]["final"]):
                un += 1
            elif status(it, ans):
                fx += 1
            else:
                ch += 1
        m, lo, hi = boot([get(r)["margin"] - r["plain"]["margin"] for r in W], [fam(r["id"]) for r in W])
        P(f"| {name} | {fx} | {ch} | {un} | {m:+.2f} ({lo:+.2f} to {hi:+.2f}) | {extra[0]} | {extra[1]} |")
    for arm in ARMS:
        row(arm, lambda r, arm=arm: r["arms"][arm],
            (sum(bool(r["arms"][arm].get("no_edit")) for r in W), f"{np.median([len(r['sel'][arm]) for r in W]):.0f}"))
    P("| *references from earlier runs* | | | | | | |")
    for nm, arm in REFS.items():
        row(nm + " (amplify run)", lambda r, arm=arm: {"answer": S[r["id"]]["arms"][arm]["answer"],
                                                         "margin": S[r["id"]]["arms"][arm]["margin"] - S[r["id"]]["plain"]["margin"] + r["plain"]["margin"]})
    if all(r["id"] in e2e_g for r in W):
        row("option 2 λ 1 attention (global run)", lambda r: {"answer": e2e_g[r["id"]]["arms"]["o2 l1 attn"]["answer"],
                                                               "margin": e2e_g[r["id"]]["arms"]["o2 l1 attn"]["margin"] - e2e_g[r["id"]]["plain"]["margin"] + r["plain"]["margin"]})
    # what was selected
    P("\n## What the selections pick\n")
    P("| arm | overshadowees selected: in a supporting paragraph | overshadowers selected: in a borrowed paragraph / holding the wrong answer |")
    P("|---|---|---|")
    for arm in ARMS:
        so, sr = [], []
        for r in W:
            it = items[r["id"]]
            cls = S[r["id"]]["classes"]
            ps = it["r"]["paragraphs"]
            w = m0.norm(it["g"]["final"])
            for i, k in r["sel"][arm]:
                c = cls[i]
                if c["cls"] == "ose" and k > 1.01:
                    so.append(ps[c["doc"]]["is_supporting"])
                elif c["cls"] == "osr" and k < 0.99:
                    p = ps[c["doc"]]
                    sr.append(((not p["is_supporting"]) and holds(p, it["g"]["final"]),
                               bool(w) and f" {w} " in f" {m0.norm(c['text'])} "))
        a_ = f"{np.mean(so):.0%} of {len(so)}" if so else "-"
        b_ = f"{np.mean([x for x, _ in sr]):.0%} / {np.mean([y for _, y in sr]):.0%} of {len(sr)}" if sr else "-"
        P(f"| {arm} | {a_} | {b_} |")
    # cause labels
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
    P("\n## Fixed by cause label\n")
    P("| arm | " + " | ".join(f"{g_} ({len(G[g_])})" for g_ in groups) + " |\n|---|" + "---|" * len(groups))
    for arm in ARMS:
        P(f"| {arm} | " + " | ".join(str(sum(status(items[r['id']], r['arms'][arm]['answer']) for r in G[g_])) for g_ in groups) + " |")
    # confirmed cases
    P("\n## The 5 confirmed overshadowing cases\n")
    for r in W:
        it = items[r["id"]]
        if not it["confirmed"]:
            continue
        cls = S[r["id"]]["classes"]
        ps = it["r"]["paragraphs"]
        lab = lambda i: f"{cls[i]['text'].strip()[:60]!r} (doc {cls[i]['doc'] + 1}{', supporting' if ps[cls[i]['doc']]['is_supporting'] else ''}, m {mag(cls[i]):.2f})"
        P(f"**{it['r']['question']}** gold {it['r']['answer']!r}; baseline {it['g']['final']!r}.\n")
        P("Top-3 overshadowees by m: " + "; ".join(lab(i) for i, _ in r["sel"]["ose top3 x3"]) + ".")
        P("\nTop overshadower by m: " + ("; ".join(lab(i) for i, _ in r["sel"]["osr top1 x0.3"]) or "none") + ".\n")
        P("| arm | answer | margin |\n|---|---|---|")
        for arm in ARMS:
            x = r["arms"][arm]
            P(f"| {arm} | {x['answer'][:40]}{' ✓' if status(it, x['answer']) else ''} | {x['margin']:+.1f} |")
        P("")
    txt = "\n".join(L)
    open(os.path.join(OUT, "report.md"), "w").write(txt + "\n")
    print(txt)


def cmd_selftest(a):
    import torch
    import p56_ascale as A
    import p58_ascale_r3 as R3
    ok = True
    S = stored()
    items = [x for x in E.load_items() if not x["base_right"]]
    # 1. selection rules on the stored classification of every wrong item
    bad = []
    for it in items:
        cls = S[it["r"]["id"]]["classes"]
        s = selections(it["r"]["id"], cls)
        ose = [i for i, c in enumerate(cls) if c["cls"] == "ose"]
        osr = [i for i, c in enumerate(cls) if c["cls"] == "osr"]
        top = max(ose, key=lambda i: mag(cls[i])) if ose else None
        chk = (len(s["ose top3 x3"]) == min(3, len(ose)) and (not ose or s["ose top1 x3"][0][0] == top)
               and all(cls[i]["cls"] == "ose" for i, _ in s["ctrl ose 3 random"])
               and len(s["osr top1 x0.3"]) == min(1, len(osr))
               and all(1.0 < k <= 3.0 for i, k in s["soft p8"] if cls[i]["cls"] == "ose")
               and all(0.3 <= k < 1.0 for i, k in s["soft p8"] if cls[i]["cls"] == "osr")
               and len(s["soft p8"]) <= len(s["soft p2"]) <= len(ose) + len(osr)
               and selections(it["r"]["id"], cls)["ctrl ose 3 random"] == s["ctrl ose 3 random"])
        if not chk:
            bad.append(it["r"]["id"])
    p8 = [len(selections(x["r"]["id"], S[x["r"]["id"]]["classes"])["soft p8"]) for x in items]
    p8e = [sum(1 for i, k in selections(x["r"]["id"], S[x["r"]["id"]]["classes"])["soft p8"] if abs(k - 1) > 0.1) for x in items]
    print(("PASS" if not bad else "FAIL"), f"selection rules on all {len(items)} wrong items {bad[:3]}; soft p8 clauses with "
          f"|kappa - 1| > 0.1: median {np.median(p8e):.0f} (of {np.median(p8):.0f} scaled at all)")
    ok &= not bad
    # 2. end to end on the tiny model (structure; token positions from the stored unit ids)
    R3.register3()
    m, tok = A.tiny_model()
    rn = M5.make_runner(m, tok)
    for it in [next(x for x in items if x["confirmed"]), items[1]]:
        rec = run_item(rn, it, S[it["r"]["id"]])
        good = set(rec["arms"]) == set(ARMS)
        print(("PASS" if good else "FAIL"), it["r"]["id"], f"{rec['n_prefill']} prefills, {rec['seconds']}s")
        ok &= good
    print("[selftest] PASS" if ok else "[selftest] FAIL")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--limit", type=int, default=0)
    sp.add_parser("report")
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
