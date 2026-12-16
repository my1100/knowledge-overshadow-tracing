"""Entity-filtered amplification and a self-check (PREREG_MUSIQUE.md, "Entity-filtered amplification and a self-check",
pre-registered 2026-12-15 before any code or run). 128 wrong items; selection and head choice as m8_olmo_combo at 64 heads.

  python m12_olmo_filter.py run --part i --nparts n   # GPU (resumes)
  python m12_olmo_filter.py report                    # CPU: out_filter/report.md
  python m12_olmo_filter.py selftest                  # CPU: tiny random OLMo-3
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

OUT = os.path.join(HERE, "out_filter")
K = 64
ARMS = ["additive (rerun)", "additive, filtered", "power, filtered", "additive, filtered + self-check"]
EDIT_ARMS = ARMS[:3]
CHECK_OF = "additive, filtered"
COMBO = {"additive (rerun)": "outlier | 64 heads | additive", "power": "outlier | 64 heads | power"}
CHECK = ("# Documents\n\n{docs}\n\n# Question\n\n{q}\n\n# Candidate answers\n\nA: {a}\nB: {b}\n\nWhich candidate answer do "
         "the documents support as the answer to the question? Reply with the single letter A or B and nothing else.")


def entities():
    """-> {id: named entity or None} from the stored self-query (documents included) of out_o2heads."""
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, "out_o2heads/records.part*.jsonl"))):
        for l in open(f):
            r = json.loads(l)
            out[r["id"]] = r["subject"].strip() if r["subject_src"] == "selfq" else None
    return out


def para_has(ent, p):
    return bool(ent) and bool(m0.norm(ent)) and m0.norm(ent) in m0.norm(p["title"] + " " + p["paragraph_text"])


def filt(sel, sig, r_, ent):
    """Keep every O clause; keep an E clause only if its paragraph contains the named entity."""
    ps = r_["paragraphs"]
    return {i: v for i, v in sel.items() if v[0] == "down" or para_has(ent, ps[sig["units"][i]["doc"]])}


def edit_for(UN, sel, mag, AV, T):
    if not sel:
        return None
    return C8.build_edit(UN, sel, mag, C8.head_sets(AV, UN, sel, K), T, "outlier")


def parse_ab(txt):
    t = txt.strip().lstrip("*\"'(").upper()
    return t[0] if t[:1] in ("A", "B") and (len(t) == 1 or not t[1].isalpha()) else None


def self_check(rn, r_, a_plain, a_edit):
    """Unedited model, both orders; -> {ab, ba, accept}: ab = choice with (A=plain, B=edit), ba with (A=edit, B=plain)."""
    docs = "\n\n".join(f"Document {i + 1}: {p['title']}\n{p['paragraph_text']}" for i, p in enumerate(r_["paragraphs"]))
    res = {}
    for key, (a, b) in (("ab", (a_plain, a_edit)), ("ba", (a_edit, a_plain))):
        ids = rn.encode(rn.chat(CHECK.format(docs=docs, q=r_["question"], a=a[:200], b=b[:200])))[0]
        rep = rn.tok.decode(E.mo.greedy(rn, ids, 4), skip_special_tokens=True)
        rn.n_prefill += 1
        res[key] = {"reply": rep, "choice": parse_ab(rep)}
    res["accept"] = res["ab"]["choice"] == "B" and res["ba"]["choice"] == "A"
    res["consistent"] = (res["ab"]["choice"], res["ba"]["choice"]) in (("A", "B"), ("B", "A"))
    return res


def run_item(rn, it, sig, ent):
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
    P = {"answer": plain["final"], "margin": plain["lp_tf"][1] - plain["lp_tf"][0],
         "same_as_baseline": m0.norm(plain["final"]) == m0.norm(g["final"])}
    sel = C8.outlier_sel(sig)
    fs = filt(sel, sig, r_, ent)
    z = C8.robust_z([u["r"] for u in sig["units"]])
    rec = {"id": r_["id"], "entity": ent, "plain": P, "arms": {},
           "sel": {str(i): [d, round(float(z[i]), 3), int(i in fs)] for i, (d, _) in sel.items()}}
    spec = {"additive (rerun)": (sel, "additive"), "additive, filtered": (fs, "additive"), "power, filtered": (fs, "power")}
    for arm, (s, mag) in spec.items():
        ed = edit_for(UN, s, mag, cap["AV"], T)
        if ed is None:
            rec["arms"][arm] = dict(P, no_edit=True)
            continue
        ev = E.evaluate2(rn, ids, ed, tf)
        rec["arms"][arm] = {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0]}
        if m0.norm(ev["final"]) != m0.norm(P["answer"]):
            rec["arms"][arm]["check"] = self_check(rn, r_, P["answer"], ev["final"])
    a = rec["arms"][CHECK_OF]
    rec["arms"][ARMS[3]] = (dict(a, checked=True) if a.get("check", {}).get("accept")
                            else dict(P, no_edit=a.get("no_edit", False), reverted="check" in a))
    rec.update(n_prefill=rn.n_prefill, seconds=round(time.time() - t0, 1))
    return rec


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    S, EN = C8.signals(), entities()
    items = [x for x in C8.wrong_items() if x["r"]["id"] in S]
    items = [x for i, x in enumerate(items) if i % a.nparts == a.part][: a.limit or None]
    out = os.path.join(OUT, f"records.part{a.part}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["r"]["id"] not in done]
    print(f"[filter] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    rn = C8.make_runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = run_item(rn, it, S[it["r"]["id"]], EN.get(it["r"]["id"]))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['r']['id']} {rec['seconds']}s prefills={rec['n_prefill']} (total {time.time() - t0:.0f}s)", flush=True)


# ================================================================================================ report
def cmd_report(a):
    from m1_olmo_cause import boot
    items = {x["r"]["id"]: x for x in E.load_items()}
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "records.part*.jsonl"))) for l in open(f)]
    S = C8.signals()
    Cb = {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, "out_combo/records*.jsonl")))
          for l in open(f)}
    fam = lambda i: i.split("__")[1].split("_")[-1]

    def right(it, ans):
        if m0.norm(ans) == m0.norm(it["g"]["final"]):
            return it["base_right"]
        return bool(m0.correct(ans, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0])

    def st(it, ans):
        if m0.norm(ans) == m0.norm(it["g"]["final"]):
            return "unchanged"
        return "fixed" if right(it, ans) else "changed"
    fixed = lambda get: {r["id"] for r in recs if right(items[r["id"]], get(r)["answer"])}
    f_add = fixed(lambda r: r["arms"]["additive (rerun)"])
    f_cur = fixed(lambda r: Cb[r["id"]]["arms"][COMBO["power"]])
    L = []
    P = L.append
    P("# Entity-filtered amplification and a self-check (OLMo-3.1-32B-Instruct, MuSiQue dev, wrong answers)\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Entity-filtered amplification and a self-check\". Items {len(recs)} of 128 "
      f"wrong. Plain = baseline on {sum(r['plain']['same_as_baseline'] for r in recs)}. All arms at 64 heads. Numbers only.\n")
    same = sum(m0.norm(r["arms"]["additive (rerun)"]["answer"]) == m0.norm(Cb[r["id"]]["arms"][COMBO["additive (rerun)"]]["answer"])
               for r in recs)
    P(f"Reproduction: additive (rerun) = combo run's {COMBO['additive (rerun)']} on {same}/{len(recs)}.\n")
    up = [(r, v) for r in recs for v in r["sel"].values() if v[0] == "up"]
    kept = [(r, v) for r, v in up if v[2]]
    supp = lambda xs: np.mean([items[r["id"]]["r"]["paragraphs"][S[r["id"]]["units"][int(u)]["doc"]]["is_supporting"]
                               for r, (u, v) in xs]) if xs else float("nan")
    upu = [(r, (u, v)) for r in recs for u, v in r["sel"].items() if v[0] == "up"]
    P(f"Entity available on {sum(bool(r['entity']) for r in recs)} items. Amplified clauses: {len(up)} unfiltered, {len(kept)} "
      f"kept by the filter; in a supporting paragraph {supp(upu):.0%} unfiltered, "
      f"{supp([x for x in upu if x[1][1][2]]):.0%} kept, {supp([x for x in upu if not x[1][1][2]]):.0%} dropped. Prompts with an "
      f"amplified clause: {len({r['id'] for r, _ in up})} unfiltered, {len({r['id'] for r, _ in kept})} filtered.\n")
    P("| arm | fixed | changed, still wrong | unchanged | precision | margin change (95% CI) | prompts edited | gained / lost vs additive (rerun) | gained / lost vs current arm (23) |")
    P("|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        c = collections.Counter(st(items[r["id"]], r["arms"][arm]["answer"]) for r in recs)
        fs = fixed(lambda r, arm=arm: r["arms"][arm])
        m, lo, hi = boot([r["arms"][arm]["margin"] - r["plain"]["margin"] for r in recs], [fam(r["id"]) for r in recs])
        P(f"| {arm} | {c['fixed']} | {c['changed']} | {c['unchanged']} | {c['fixed'] / max(1, c['fixed'] + c['changed']):.0%} | "
          f"{m:+.2f} ({lo:+.2f} to {hi:+.2f}) | {sum(not r['arms'][arm].get('no_edit') for r in recs)} | "
          f"{len(fs - f_add)} / {len(f_add - fs)} | {len(fs - f_cur)} / {len(f_cur - fs)} |")
    P("\n## Self-check on changed answers (accepted = edited answer chosen in both orders)\n")
    P("| arm checked | changed vs plain | accepted, right | accepted, wrong | rejected, right | rejected, wrong | both orders consistent | unparseable replies |")
    P("|---|---|---|---|---|---|---|---|")
    for arm in EDIT_ARMS:
        xs = [(r, r["arms"][arm]) for r in recs if "check" in r["arms"][arm]]
        rt = lambda r, x: right(items[r["id"]], x["answer"])
        acc = [(r, x) for r, x in xs if x["check"]["accept"]]
        rej = [(r, x) for r, x in xs if not x["check"]["accept"]]
        unp = sum((x["check"]["ab"]["choice"] is None) + (x["check"]["ba"]["choice"] is None) for _, x in xs)
        P(f"| {arm}{' (pre-registered)' if arm == CHECK_OF else ' (diagnostic)'} | {len(xs)} | {sum(rt(r, x) for r, x in acc)} | "
          f"{sum(not rt(r, x) for r, x in acc)} | {sum(rt(r, x) for r, x in rej)} | {sum(not rt(r, x) for r, x in rej)} | "
          f"{sum(x['check']['consistent'] for _, x in xs)} | {unp} |")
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
    P("| question | entity | " + " | ".join(ARMS) + " |\n|---|---|" + "---|" * len(ARMS))
    for r in recs:
        it = items[r["id"]]
        if it["confirmed"]:
            P(f"| {it['r']['question'][:45]} (gold {it['r']['answer'][:18]!r}) | {r['entity']!r} | " + " | ".join(
                f"{r['arms'][a]['answer'][:22]}{' ✓' if right(it, r['arms'][a]['answer']) else ''}" for a in ARMS) + " |")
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
    # 1. parse
    g = [parse_ab(x) for x in ("A", " B.", "**A**", "B\n", "Answer", "Both", "", "(B)")] == ["A", "B", "A", "B", None, None, None, "B"]
    print(("PASS" if g else "FAIL"), "A/B parse")
    ok &= g
    # 2. filter keeps exactly the E clauses whose paragraph contains the entity; O always kept
    r_ = {"paragraphs": [{"title": "Lyon", "paragraph_text": "Lyon is in France."}, {"title": "Rome", "paragraph_text": "Rome is in Italy."}]}
    sig = {"units": [{"doc": 0}, {"doc": 1}, {"doc": 1}]}
    sel = {0: ("up", 1.0), 1: ("up", 1.0), 2: ("down", 1.0)}
    g = filt(sel, sig, r_, "lyon") == {0: ("up", 1.0), 2: ("down", 1.0)} and filt(sel, sig, r_, None) == {2: ("down", 1.0)}
    print(("PASS" if g else "FAIL"), "entity filter")
    ok &= g
    m, tok = A.tiny_model()
    rn = C8.make_runner(m, tok)
    ids, _ = rn.encode(rn.chat("Document one says Paris is in France and Lyon is in France too. Question: where is Lyon?"))
    T = len(ids)
    tf = (ids[-3:],)
    lp = lambda ed: E.evaluate2(rn, ids, ed, tf)["lp_tf"][0]
    L_, H_ = rn.L, m.config.num_attention_heads
    UN = [{"tok": list(range(20, 25))}, {"tok": list(range(30, 34))}]
    sel = {0: ("down", 1.0), 1: ("up", 1.0)}
    AV = torch.rand(L_, H_, T)
    hs = C8.head_sets(AV, UN, sel, K)
    # 3. rerun = combo additive arm; unfiltered power = combo power arm
    d1 = abs(lp(edit_for(UN, sel, "additive", AV, T)) - lp(C8.build_edit(UN, sel, "additive", hs, T, "outlier")))
    d2 = abs(lp(edit_for(UN, sel, "power", AV, T)) - lp(C8.build_edit(UN, sel, "power", hs, T, "outlier")))
    d3 = abs(lp(edit_for(UN, sel, "additive", AV, T)) - lp(None))
    g = d1 < 1e-9 and d2 < 1e-9 and d3 > 1e-6 and edit_for(UN, {}, "additive", AV, T) is None
    print(("PASS" if g else "FAIL"), f"additive = combo additive |d| {d1:.1e}; power = combo power |d| {d2:.1e}; edit moves log p {d3:.1e}")
    ok &= g
    # 4. end to end on 2 wrong items with stored signals and entities
    S, EN = C8.signals(), entities()
    for it in [x for x in C8.wrong_items() if x["r"]["id"] in S][:2]:
        rec = run_item(rn, it, S[it["r"]["id"]], EN.get(it["r"]["id"]))
        good = set(rec["arms"]) == set(ARMS)
        print(("PASS" if good else "FAIL"), it["r"]["id"], f"{rec['n_prefill']} passes {rec['seconds']}s, entity {rec['entity']!r}, "
              f"sel {rec['sel']}, checks {[k for k, v in rec['arms'].items() if 'check' in v]}")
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
