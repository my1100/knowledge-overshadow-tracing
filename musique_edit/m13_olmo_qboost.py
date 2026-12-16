"""Question boost alone (PREREG_MUSIQUE.md, "Question boost alone", pre-registered 2026-12-16 before any code or run).
All 254 dev items; post-RoPE keys of the question subject or of the whole question x f (1.5, 3) in 64 heads chosen by
direct answer supply; nothing else edited.

  python m13_olmo_qboost.py run --part i --nparts n   # GPU (resumes)
  python m13_olmo_qboost.py report                    # CPU: out_qboost/report.md
  python m13_olmo_qboost.py selftest                  # CPU: tiny random OLMo-3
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
import m11_olmo_amprules as M11   # noqa: E402
import m0_baseline as m0          # noqa: E402
import m3_olmo_e2e as E           # noqa: E402

OUT = os.path.join(HERE, "out_qboost")
K = 64
SPANS = ("subject", "question")
FACTORS = (1.5, 3.0)
ARMS = [f"{s} x{f:g}" for s in SPANS for f in FACTORS]
PRIMARY = "subject x3"
GROUPS = ["confirmed overshadowing", "other overshadowing (K5 stands)", "stopped short", "cannot use the evidence", "other",
          "perturbation"]


def question_tokens(rn, r_, user, offs):
    """Every token of the question text in the '# Question' section (question mark included)."""
    import p56_ascale as A
    q = r_["question"].rstrip()
    prompt = rn.chat(user)
    qs = prompt.find(user) + user.rindex(r_["question"])
    return A.tokens_in(offs, qs, qs + len(q))


def boost(AV, span, f):
    """Keys of span x f in the top-K heads by |direct answer supply| of span (m11's subject boost, no suppression)."""
    import torch
    if not span:
        return []
    hs = C8.head_sets(AV, [{"tok": list(span)}], {0: ("up", 1.0)}, K)["up"]
    return [C8.Comp("key", torch.tensor(list(span), dtype=torch.long), torch.full((len(span),), float(f)), hs)]


def run_item(rn, it):
    t0 = time.time()
    rn.n_prefill = 0
    r_, g = it["r"], it["g"]
    user, ids, offs, r0, qend, reg = C8.prep(rn, r_)
    T = len(ids)
    reply, stext, subj = M11.question_subject(rn, r_, user, offs)
    qtok = question_tokens(rn, r_, user, offs)
    _, _, t_star = E.full_pass(rn, ids, max(1, 3 * rn.L // 16))
    cap = rn.capture(ids, qend, t_star)
    tf = (rn.answer_ids(g["final"] or " "), rn.answer_ids(r_["answer"]))
    plain = E.evaluate2(rn, ids, None, tf)
    P = {"answer": plain["final"], "margin": plain["lp_tf"][1] - plain["lp_tf"][0], "lp_draft": plain["lp_tf"][0],
         "same_as_baseline": m0.norm(plain["final"]) == m0.norm(g["final"])}
    rec = {"id": r_["id"], "right": it["base_right"], "subject": {"reply": reply, "text": stext, "n_tok": len(subj)},
           "question_n_tok": len(qtok), "plain": P, "arms": {}}
    spans = {"subject": subj, "question": qtok}
    for s in SPANS:
        for f in FACTORS:
            arm = f"{s} x{f:g}"
            cs = boost(cap["AV"], spans[s], f)
            if not cs:
                rec["arms"][arm] = dict(P, no_edit=True)
                continue
            ev = E.evaluate2(rn, ids, C8.Edit8(cs, T), tf)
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
    print(f"[qboost] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    rn = C8.make_runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = run_item(rn, it)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['r']['id']} {rec['seconds']}s prefills={rec['n_prefill']} subject="
                  f"{rec['subject']['text']!r} (total {time.time() - t0:.0f}s)", flush=True)


# ================================================================================================ report
def grp(it):
    if it["confirmed"]:
        return GROUPS[0]
    if it["loose_stands"] or it["cause"] == "overshadowing by a distractor":
        return GROUPS[1]
    return it["cause"]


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
    W = [r for r in recs if not items[r["id"]]["base_right"]]
    Rt = [r for r in recs if items[r["id"]]["base_right"]]
    L = []
    P = L.append
    P("# Question boost alone (OLMo-3.1-32B-Instruct, MuSiQue dev)\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Question boost alone\". Items {len(recs)} ({len(Rt)} right, {len(W)} wrong). "
      f"Plain = baseline on {sum(r['plain']['same_as_baseline'] for r in recs)}. Keys x f in 64 heads; nothing else edited. "
      "Numbers only.\n")
    ns = [r["subject"]["n_tok"] for r in recs if r["subject"]["text"]]
    nq = [r["question_n_tok"] for r in recs]
    P(f"Question subject located on {len(ns)} of {len(recs)} (right {sum(bool(r['subject']['text']) for r in Rt)}, wrong "
      f"{sum(bool(r['subject']['text']) for r in W)}); tokens per subject median {np.median(ns) if ns else 0:.0f} (max "
      f"{max(ns) if ns else 0}); tokens per question median {np.median(nq):.0f} (max {max(nq)}).\n")
    P("| arm | wrong: fixed | wrong: changed, still wrong | wrong: unchanged | right: broken | right: changed, still right | "
      "right: unchanged | net | mean per-item net (95% CI) | margin change on wrong (95% CI) |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        cw = collections.Counter(st(items[r["id"]], r["arms"][arm]["answer"]) for r in W)
        cr = collections.Counter(st(items[r["id"]], r["arms"][arm]["answer"]) for r in Rt)
        per = [{"fixed": 1, "broken": -1}.get(st(items[r["id"]], r["arms"][arm]["answer"]), 0) for r in recs]
        m, lo, hi = boot(per, [fam(r["id"]) for r in recs])
        mm, mlo, mhi = boot([r["arms"][arm]["margin"] - r["plain"]["margin"] for r in W], [fam(r["id"]) for r in W])
        P(f"| {arm}{' (primary)' if arm == PRIMARY else ''} | {cw['fixed']} | {cw['changed']} | {cw['unchanged']} | "
          f"{cr['broken']} | {cr['still right']} | {cr['unchanged']} | {cw['fixed'] - cr['broken']:+d} | "
          f"{m:+.3f} ({lo:+.3f} to {hi:+.3f}) | {mm:+.2f} ({mlo:+.2f} to {mhi:+.2f}) |")
    # against m11 (wrong items, with suppression)
    Am = {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, "out_amprules/records.part*.jsonl")))
          for l in open(f)}
    if Am:
        fx = lambda arm, src: {r["id"] for r in src if right(items[r["id"]], r["arms"][arm]["answer"])}
        m11x3, m11so = fx("subject x3", Am.values()), fx("suppress only", Am.values())
        P(f"\nWrong items, against m11 (subject x3 with suppression: {len(m11x3)} fixed; suppress only: {len(m11so)} fixed):\n")
        P("| arm | fixed | shared with m11 subject x3 | shared with m11 suppress only | fixed by neither m11 arm |\n|---|---|---|---|---|")
        for arm in ARMS:
            f_ = fx(arm, W)
            P(f"| {arm} | {len(f_)} | {len(f_ & m11x3)} | {len(f_ & m11so)} | {len(f_ - m11x3 - m11so)} |")
    G = collections.defaultdict(list)
    for r in W:
        G[grp(items[r["id"]])].append(r)
    P("\n## Wrong answers fixed by cause label\n")
    P("| arm | " + " | ".join(f"{g_} ({len(G[g_])})" for g_ in GROUPS) + " |\n|---|" + "---|" * len(GROUPS))
    for arm in ARMS:
        P(f"| {arm} | " + " | ".join(str(sum(right(items[r['id']], r['arms'][arm]['answer']) for r in G[g_])) for g_ in GROUPS) + " |")
    P("\n## The 5 confirmed overshadowing cases\n")
    P("| question | subject | " + " | ".join(ARMS) + " |\n|---|---|" + "---|" * len(ARMS))
    for r in W:
        it = items[r["id"]]
        if it["confirmed"]:
            P(f"| {it['r']['question'][:45]} (gold {it['r']['answer'][:18]!r}; draft {it['g']['final'][:18]!r}) | "
              f"{r['subject']['text']!r} | " + " | ".join(
                  f"{r['arms'][a_]['answer'][:22]}{' ✓' if right(it, r['arms'][a_]['answer']) else ''}" for a_ in ARMS) + " |")
    P("\n## Broken right answers under the primary arm (first 12)\n")
    n = 0
    for r in Rt:
        it = items[r["id"]]
        if st(it, r["arms"][PRIMARY]["answer"]) == "broken" and n < 12:
            n += 1
            P(f"- {it['r']['question'][:80]!r}: {it['g']['final'][:30]!r} -> {r['arms'][PRIMARY]['answer'][:40]!r} "
              f"(subject {r['subject']['text']!r})")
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
    m, tok = A.tiny_model()
    rn = C8.make_runner(m, tok)
    items = E.load_items()
    it = next(x for x in items if not x["base_right"])
    r_ = it["r"]
    user, ids, offs, r0, qend, reg = C8.prep(rn, r_)
    T = len(ids)
    prompt = rn.chat(user)
    # 1. the question span covers exactly the question's characters
    qtok = question_tokens(rn, r_, user, offs)
    txt = "".join(prompt[offs[i][0]:offs[i][1]] for i in qtok)
    g = txt.strip() == r_["question"].strip() and qtok == sorted(qtok) and qtok[-1] == qend
    print(("PASS" if g else "FAIL"), f"question span: {len(qtok)} tokens, text = question: {txt.strip() == r_['question'].strip()}, "
          f"ends at qend: {qtok[-1] == qend}")
    ok &= g
    # 2. boost() = m11's subject boost built by hand (span + heads), minus suppression
    _, _, t_star = E.full_pass(rn, ids, max(1, 3 * rn.L // 16))
    cap = rn.capture(ids, qend, t_star)
    AV = cap["AV"]
    tf = (ids[-3:],)
    lp = lambda cs: E.evaluate2(rn, ids, C8.Edit8(cs, T) if cs else None, tf)["lp_tf"][0]
    span = qtok[1:4]
    UN = [{"tok": list(range(20, 25))}]
    hs = C8.head_sets(AV, UN + [{"tok": span}], {len(UN): ("up", 1.0)}, K)["up"]
    hand = [C8.Comp("key", torch.tensor(span, dtype=torch.long), torch.tensor([3.0] * len(span), dtype=torch.float32), hs)]
    mine = boost(AV, span, 3.0)
    same_h = sorted(hs) == sorted(mine[0].heads) and all(hs[l].tolist() == mine[0].heads[l].tolist() for l in hs)
    d = abs(lp(mine) - lp(hand))
    print(("PASS" if d < 1e-6 and same_h else "FAIL"), f"boost = m11 subject boost by hand: same heads {same_h}, |d| {d:.1e}")
    ok &= d < 1e-6 and same_h
    # 3. factor 1 = plain; factor 3 moves log p; no span = no edit
    d1, d3 = abs(lp(boost(AV, span, 1.0)) - lp([])), abs(lp(boost(AV, qtok, 3.0)) - lp([]))
    g = d1 < 1e-4 and d3 > 1e-6 and boost(AV, [], 3.0) == []
    print(("PASS" if g else "FAIL"), f"factor 1 = plain |d| {d1:.1e}; question x3 moves log p |d| {d3:.1e}; empty span -> no edit")
    ok &= g
    # 4. end to end on one wrong and one right item; report dry run
    recs = []
    for it_ in [it, next(x for x in items if x["base_right"])]:
        rec = run_item(rn, it_)
        recs.append(rec)
        good = set(rec["arms"]) == set(ARMS) and rec["question_n_tok"] > 0
        print(("PASS" if good else "FAIL"), it_["r"]["id"], f"{rec['n_prefill']} passes {rec['seconds']}s, subject "
              f"{rec['subject']['text']!r} ({rec['subject']['n_tok']} tok), question {rec['question_n_tok']} tok")
        ok &= good
    global OUT
    real, OUT = OUT, os.path.join(OUT, "_dry")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "records.part0.jsonl"), "w") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    try:
        cmd_report(None)
        good = "mean per-item net" in open(os.path.join(OUT, "report.md")).read()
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
