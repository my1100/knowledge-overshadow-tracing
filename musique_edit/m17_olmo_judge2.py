"""Improved judge gate on the clause outlier rule (PREREG_MUSIQUE.md, "Improved judge gate on the clause outlier rule",
pre-registered 2026-12-16 before any code or run). All 254 dev items; clause outlier selection (z0 3.5, r_min 0.1,
unrequested check), 64 heads, power (keys x 0.1 / x 3); gates: the model's own decomposition (agreement null +
acceptance check) and a hop-resolved clause judge; the previous paragraph judge and gold labels as references.

  python m17_olmo_judge2.py dec --part i --nparts n    # GPU stage J: decomposition (resumes; needs no signal)
  python m17_olmo_judge2.py edit --part i --nparts n   # GPU stage E: hop judge + edits (resumes; needs both signals)
  python m17_olmo_judge2.py report                     # CPU: out_judge2/report.md
  python m17_olmo_judge2.py selftest                   # CPU: tiny random OLMo-3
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
import m5_olmo_amp as M5          # noqa: E402
import m14_olmo_judge as J14      # noqa: E402

OUT = os.path.join(HERE, "out_judge2")
K = 64
DEC_MAX = 256
DEC = ("# Documents\n\n{docs}\n\n# Question\n\n{q}\n\n# Task\n\nAnswer the question step by step. Break it into single-hop "
       "sub-questions, answer each one using the documents, and use each answer in the next sub-question. Write one line "
       "per step as \"Step i: <sub-question> -> <answer>\" and end with a line \"Final answer: <answer>\" giving only the "
       "answer.")
HOP = ("# Documents\n\n{docs}\n\n# Question\n\n{q}\n\n# Steps\n\n{steps}\n\n# Task\n\nHere is a passage from Document "
       "{k}: \"{clause}\"\n\nIs this passage the source of a fact used in one of the steps above? Reply with Yes or No only.")
ARMS = ["ungated", "paragraph judge (previous), both gated", "hop judge, both gated", "agreement gate",
        "agreement gate + hop judge", "agreement gate + hop judge + acceptance (primary)", "agreement gate + acceptance",
        "gold clause gate, both gated"]
PRIMARY = ARMS[5]
# arm -> (clause gate, item gate, acceptance check)
SPEC = {ARMS[0]: (None, False, False), ARMS[1]: ("para", False, False), ARMS[2]: ("hop", False, False),
        ARMS[3]: (None, True, False), ARMS[4]: ("hop", True, False), ARMS[5]: ("hop", True, True),
        ARMS[6]: (None, True, True), ARMS[7]: ("gold", False, False)}
GROUPS = J14.GROUPS


# ================================================================================================ decomposition
def greedy(rn, ids, max_new):
    from transformers import DynamicCache
    cache = DynamicCache()
    z = rn._fwd(ids, cache)[-1]
    rn.n_prefill += 1
    gen = []
    while len(gen) < max_new:
        t = int(z.argmax())
        if t in rn.eos:
            break
        gen.append(t)
        z = rn._fwd([t], cache)[-1]
    del cache
    return rn.tok.decode(gen, skip_special_tokens=True), len(gen)


def parse_dec(text):
    """-> (a_dec or None, steps text without the final-answer line)."""
    ms = list(re.finditer(r"final answer\s*:", text or "", flags=re.I))
    if not ms:
        return None, (text or "").strip()
    m = ms[-1]
    rest = text[m.end():].strip().splitlines()
    a = rest[0].strip() if rest else ""
    a = a.strip(" *\"'`").rstrip(".").strip(" *\"'`")
    return (a or None), text[:m.start()].strip()


def agree(x, y):
    if x is None or y is None:
        return False
    nx, ny = m0.norm(x), m0.norm(y)
    if not nx or not ny:
        return False
    return nx == ny or bool(m0.correct(x, [y])[0]) or bool(m0.correct(y, [x])[0])


def dec_item(rn, it):
    t0 = time.time()
    rn.n_prefill = 0
    r_ = it["r"]
    ids = rn.encode(rn.chat(DEC.format(docs=J14.docs_of(r_), q=r_["question"])))[0]
    text, n = greedy(rn, ids, DEC_MAX)
    a, steps = parse_dec(text)
    return {"id": r_["id"], "right": it["base_right"], "text": text, "n_tok": n, "a_dec": a, "steps": steps,
            "gate": a is not None and not agree(a, it["g"]["final"]), "seconds": round(time.time() - t0, 1)}


# ================================================================================================ hop judge, gates
def judge_hop(rn, r_, steps, clauses, Y, N, shared=True):
    """clauses: [(doc index, text)] -> P(yes) per clause; shared=True prefills the common prefix once."""
    from transformers import DynamicCache
    if not clauses:
        return []
    docs = J14.docs_of(r_)
    seqs = [rn.encode(rn.chat(HOP.format(docs=docs, q=r_["question"], steps=steps or "(none)", k=d + 1,
                                         clause=t.strip())))[0] for d, t in clauses]
    if not shared or len(seqs) == 1:
        out = []
        for s in seqs:
            out.append(J14.yes_score(rn._fwd(s, DynamicCache())[-1], Y, N))
            rn.n_prefill += 1
        return out
    P = min(len(s) for s in seqs) - 1
    for s in seqs[1:]:
        P = min(P, next((i for i, (a, b) in enumerate(zip(seqs[0], s)) if a != b), P))
    cache = DynamicCache()
    rn._fwd(seqs[0][:P], cache)
    rn.n_prefill += 1
    out = []
    for s in seqs:
        cache.crop(P)
        out.append(J14.yes_score(rn._fwd(s[P:], cache)[-1], Y, N))
    return out


def gate_sel(sel, needed):
    """Both gated: O ('down') keeps clauses not needed; E ('up') keeps clauses needed. needed: {unit index: bool}."""
    return {i: v for i, v in sel.items() if (v[0] == "down" and not needed[i]) or (v[0] == "up" and needed[i])}


def needed_maps(sel, sig, hop, para_scores, paragraphs):
    doc = lambda i: sig["units"][i]["doc"]
    return {"hop": {i: hop[i] >= 0.5 for i in sel},
            "para": {i: (para_scores[doc(i)] >= 0.5) if para_scores is not None else False for i in sel},
            "gold": {i: bool(paragraphs[doc(i)]["is_supporting"]) for i in sel}}


# ================================================================================================ stage E
def edit_item(rn, it, sig, dec, para_scores, Y, N):
    t0 = time.time()
    rn.n_prefill = 0
    r_, g = it["r"], it["g"]
    rec = {"id": r_["id"], "right": it["base_right"], "a_dec": dec["a_dec"], "gate": dec["gate"], "arms": {}}
    if sig is None:
        for arm in ARMS:
            rec["arms"][arm] = {"sel": {}, "edited": None, "final": None, "no_edit": True}
        rec.update(no_signal=True, n_prefill=0, seconds=0.0)
        return rec
    user, ids, offs, r0, qend, reg = C8.prep(rn, r_)
    T = len(ids)
    UN = M5.unit_tokens(user, r_, offs, r0)
    assert [u["uid"] for u in UN] == [u["uid"] for u in sig["units"]], r_["id"]
    _, _, t_star = E.full_pass(rn, ids, max(1, 3 * rn.L // 16))
    cap = rn.capture(ids, qend, t_star)
    tf = (rn.answer_ids(g["final"] or " "), rn.answer_ids(r_["answer"]))
    plain = E.evaluate2(rn, ids, None, tf)
    rec["plain"] = {"answer": plain["final"], "same_as_baseline": m0.norm(plain["final"]) == m0.norm(g["final"])}
    sel = C8.outlier_sel(sig)
    idx = sorted(sel)
    hs = judge_hop(rn, r_, dec["steps"], [(UN[i]["doc"], UN[i]["text"]) for i in idx], Y, N)
    hop = dict(zip(idx, hs))
    rec["sel"] = {str(i): [sel[i][0], UN[i]["doc"], round(hop[i], 5)] for i in idx}
    nd = needed_maps(sel, sig, hop, para_scores, r_["paragraphs"])
    done = {}
    for arm, (cg, ig, acc) in SPEC.items():
        s = sel if cg is None else gate_sel(sel, nd[cg])
        info = {"sel": sorted(s)}
        if not s or (ig and not dec["gate"]):
            rec["arms"][arm] = dict(info, edited=None, final=None, no_edit=True)
            continue
        key = tuple(sorted(s.items()))
        if key not in done:
            ed = C8.build_edit(UN, s, "power", C8.head_sets(cap["AV"], UN, s, K), T, "outlier")
            ev = E.evaluate2(rn, ids, ed, tf)
            done[key] = {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0]}
        ans = done[key]["answer"]
        keep = (not acc) or agree(ans, dec["a_dec"])
        rec["arms"][arm] = dict(info, edited=ans, margin=done[key]["margin"], final=(ans if keep else None),
                                no_edit=False, rejected=not keep)
    rec.update(n_edits=len(done), n_prefill=rn.n_prefill, seconds=round(time.time() - t0, 1))
    return rec


# ================================================================================================ loops
def load(pat):
    return {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}


def all_signals():
    S = load("out_combo/signal.part*.jsonl")
    S.update(load("out_right/signal.part*.jsonl"))
    return S


def para_judge():
    return {i: r["judge"]["context"] for i, r in load("out_judge/records.part*.jsonl").items()}


def _loop(a, kind):
    os.makedirs(OUT, exist_ok=True)
    items = [x for i, x in enumerate(E.load_items()) if i % a.nparts == a.part][: a.limit or None]
    out = os.path.join(OUT, f"{kind}.part{a.part}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["r"]["id"] not in done]
    print(f"[judge2 {kind}] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    if kind == "edit":
        S, D, PJ = all_signals(), load(os.path.join(OUT, "dec.part*.jsonl")), para_judge()
        miss = [x["r"]["id"] for x in todo if x["r"]["id"] not in D]
        assert not miss, f"no decomposition for {miss[:5]}"
        nosig = [x["r"]["id"] for x in todo if x["r"]["id"] not in S]
        print(f"  items without a stage-1 signal (no edit): {nosig}", flush=True)
    rn = C8.make_runner()
    if kind == "edit":
        Y, N = J14.yn_sets(rn)
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            i = it["r"]["id"]
            rec = dec_item(rn, it) if kind == "dec" else edit_item(rn, it, S.get(i), D[i], PJ.get(i), Y, N)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {i} {rec['seconds']}s (total {time.time() - t0:.0f}s)", flush=True)


# ================================================================================================ report
def cmd_report(a):
    from m1_olmo_cause import boot
    items = {x["r"]["id"]: x for x in E.load_items()}
    D = load(os.path.join(OUT, "dec.part*.jsonl"))
    recs = list(load(os.path.join(OUT, "edit.part*.jsonl")).values())
    old = load("out_judge/records.part*.jsonl")
    fam = lambda i: i.split("__")[1].split("_")[-1]
    golds = lambda it: [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or [])

    def right(it, ans):
        if ans is None or m0.norm(ans) == m0.norm(it["g"]["final"]):
            return it["base_right"]
        return bool(m0.correct(ans, golds(it))[0])

    def st(it, ans):
        same = ans is None or m0.norm(ans) == m0.norm(it["g"]["final"])
        if it["base_right"]:
            return "unchanged" if same else ("still right" if right(it, ans) else "broken")
        return "unchanged" if same else ("fixed" if right(it, ans) else "changed")
    per = lambda it, ans: {"fixed": 1, "broken": -1}.get(st(it, ans), 0)
    W = [r for r in recs if not items[r["id"]]["base_right"]]
    Rt = [r for r in recs if items[r["id"]]["base_right"]]
    L = []
    P = L.append
    P("# Improved judge gate on the clause outlier rule (OLMo-3.1-32B-Instruct, MuSiQue dev)\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Improved judge gate on the clause outlier rule\". Items {len(recs)} "
      f"({len(Rt)} right, {len(W)} wrong); without a stage-1 signal (no edit): {sum(bool(r.get('no_signal')) for r in recs)}. "
      f"Clause outlier selection, 64 heads, power. No edit or a rejected edit keeps the stored draft. Numbers only.\n")
    pl = [r for r in recs if "plain" in r]
    P(f"Diagnostic: unedited rerun = stored draft on {sum(r['plain']['same_as_baseline'] for r in pl)}/{len(pl)}.\n")
    # previous gate and decomposition baseline, per item
    ans_old = lambda i: None if old[i]["arms"]["context judge, both gated"].get("no_edit") else old[i]["arms"]["context judge, both gated"]["answer"]
    ans_dec = lambda i: D[i]["a_dec"] if D[i]["gate"] else None
    R = {r["id"]: r for r in recs}
    rows = {arm: (lambda i, arm=arm: R[i]["arms"][arm]["final"]) for arm in ARMS}
    rows["baseline: decomposition answer where the item gate fires"] = ans_dec
    rows["previous judge gate (paragraph rule, context judge both gated), draft-kept scoring"] = ans_old
    ids = [r["id"] for r in recs]
    P("## Results\n")
    P("| arm | prompts edited: right / wrong | wrong: fixed | wrong: changed, still wrong | right: broken | net | mean per-item net (95% CI) | "
      "paired vs previous gate (95% CI) | paired vs ungated (95% CI) |\n|---|---|---|---|---|---|---|---|---|")
    pv = {i: per(items[i], ans_old(i)) for i in ids}
    pu = {i: per(items[i], rows[ARMS[0]](i)) for i in ids}
    cl = [fam(i) for i in ids]
    for nm, f in rows.items():
        c = collections.Counter(st(items[i], f(i)) for i in ids)
        if nm in SPEC:
            ne = lambda rr: sum(not R[r["id"]]["arms"][nm]["no_edit"] for r in rr)
            ed = f"{ne(Rt)} / {ne(W)}"
        elif nm.startswith("previous"):
            ed = f"{sum(ans_old(r['id']) is not None for r in Rt)} / {sum(ans_old(r['id']) is not None for r in W)}"
        else:
            ed = f"{sum(ans_dec(r['id']) is not None for r in Rt)} / {sum(ans_dec(r['id']) is not None for r in W)}"
        v = [per(items[i], f(i)) for i in ids]
        m, lo, hi = boot(v, cl)
        d1 = boot([x - pv[i] for x, i in zip(v, ids)], cl)
        d2 = boot([x - pu[i] for x, i in zip(v, ids)], cl)
        P(f"| {nm} | {ed} | {c['fixed']} | {c['changed']} | {c['broken']} | {c['fixed'] - c['broken']:+d} | {m:+.3f} ({lo:+.3f} to "
          f"{hi:+.3f}) | {d1[0]:+.3f} ({d1[1]:+.3f} to {d1[2]:+.3f}) | {d2[0]:+.3f} ({d2[1]:+.3f} to {d2[2]:+.3f}) |")
    rej = [r for r in recs if not r["arms"][PRIMARY]["no_edit"]]
    P(f"\nPrimary: edits run {len(rej)}, rejected by the acceptance check {sum(r['arms'][PRIMARY]['rejected'] for r in rej)} "
      f"(right items {sum(r['arms'][PRIMARY]['rejected'] for r in rej if r['right'])}, wrong {sum(r['arms'][PRIMARY]['rejected'] for r in rej if not r['right'])}).")
    P("\n## The decomposition and the item gate\n")
    dr = [D[i] for i in ids]
    P(f"- a_dec missing: {sum(d['a_dec'] is None for d in dr)}; generation hit {DEC_MAX} tokens: {sum(d['n_tok'] >= DEC_MAX for d in dr)}.")
    for nm, rr in (("right", Rt), ("wrong", W)):
        g_ = [D[r["id"]]["gate"] for r in rr]
        acc = [right(items[r["id"]], D[r["id"]]["a_dec"]) if D[r["id"]]["a_dec"] is not None else False for r in rr]
        P(f"- {nm} items: item gate fires (a_dec disagrees with the draft) {sum(g_)}/{len(rr)}; a_dec right {sum(acc)}/{len(rr)}")
    gw, gr = [float(D[r["id"]]["gate"]) for r in W], [float(D[r["id"]]["gate"]) for r in Rt]
    P(f"- item gate as a wrong-vs-right signal: AUC {J14.auroc(gw, gr):.3f}")
    P("\n## Hop-resolved clause judge on the selected clauses (judged needed / n)\n")
    P("| clauses | right items | wrong items |\n|---|---|---|")
    for d, nm in (("down", "O (suppress)"), ("up", "E (amplify)")):
        for sp in (True, False):
            cells = []
            for rr in (Rt, W):
                xs = [v[2] >= 0.5 for r in rr for v in (r.get("sel") or {}).values()
                      if v[0] == d and bool(items[r["id"]]["r"]["paragraphs"][v[1]]["is_supporting"]) == sp]
                cells.append(f"{sum(xs)} / {len(xs)}")
            P(f"| {nm}, {'supporting' if sp else 'not supporting'} paragraph | {cells[0]} | {cells[1]} |")
    P("\n## Wrong answers fixed by cause label\n")
    G = collections.defaultdict(list)
    for r in W:
        G[J14.grp(items[r["id"]])].append(r["id"])
    P("| arm | " + " | ".join(f"{g_} ({len(G[g_])})" for g_ in GROUPS) + " |\n|---|" + "---|" * len(GROUPS))
    for nm, f in rows.items():
        P(f"| {nm} | " + " | ".join(str(sum(st(items[i], f(i)) == "fixed" for i in G[g_])) for g_ in GROUPS) + " |")
    P("\n## The 5 confirmed overshadowing cases\n")
    for r in W:
        it = items[r["id"]]
        if not it["confirmed"]:
            continue
        P(f"**{it['r']['question']}** gold {it['r']['answer']!r}; draft {it['g']['final']!r}; a_dec {D[r['id']]['a_dec']!r} "
          f"(gate {'fires' if D[r['id']]['gate'] else 'holds'}).\n")
        P("| arm | final answer |\n|---|---|")
        for nm, f in rows.items():
            x = f(r["id"])
            P(f"| {nm} | {(x or '(draft)')[:40]}{' ✓' if right(it, x) else ''} |")
        P("")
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
    Y, N = J14.yn_sets(rn)
    # 1. parser and agreement on hand-made cases
    cases = [("Step 1: who? -> A\nFinal answer: Toronto Coach Terminal.", "Toronto Coach Terminal"),
             ("Step 1: x -> y\n**Final answer:** \"1929\"", "1929"), ("no final line here", None),
             ("Final answer: a\nStep 2\nFinal Answer: Mario Andretti", "Mario Andretti")]
    g = all(parse_dec(t)[0] == want for t, want in cases) and parse_dec(cases[0][0])[1] == "Step 1: who? -> A"
    g &= agree("Andretti", "Mario Andretti") and agree("the Mississippi River", "Mississippi River") and not agree("1945", "1929")
    g &= not agree(None, "x") and not agree("", "x")
    print(("PASS" if g else "FAIL"), "decomposition parser and agreement on hand-made cases")
    ok &= g
    # 2. gates
    sel = {1: ("down", 1.0), 2: ("down", 1.0), 3: ("up", 1.0), 4: ("up", 1.0)}
    nd = {1: True, 2: False, 3: True, 4: False}
    g = gate_sel(sel, nd) == {2: ("down", 1.0), 3: ("up", 1.0)}
    sig = {"units": [{"doc": d} for d in (0, 0, 1, 2, 3)]}
    paras = [{"is_supporting": s} for s in (True, False, True, False)]
    mp = needed_maps(sel, sig, {i: 0.7 if i % 2 else 0.2 for i in sel}, [0.9, 0.1, 0.6, 0.4], paras)
    g &= mp["para"] == {1: True, 2: False, 3: True, 4: False} and mp["gold"] == {1: True, 2: False, 3: True, 4: False}
    g &= mp["hop"] == {1: True, 2: False, 3: True, 4: False}
    print(("PASS" if g else "FAIL"), "clause gates; paragraph judge and gold map clauses to their paragraphs")
    ok &= g
    # 3. ungated edit = C8's power arm for the same selection; shared-prefix hop judge = full prefills
    items = E.load_items()
    S = all_signals()
    it = next(x for x in items if not x["base_right"] and x["r"]["id"] in S and C8.outlier_sel(S[x["r"]["id"]]))
    r_ = it["r"]
    sg = S[r_["id"]]
    user, ids, offs, r0, qend, reg = C8.prep(rn, r_)
    UN = M5.unit_tokens(user, r_, offs, r0)
    _, _, t_star = E.full_pass(rn, ids, max(1, 3 * rn.L // 16))
    AV = rn.capture(ids, qend, t_star)["AV"]
    sl = C8.outlier_sel(sg)
    tf = (ids[-3:],)
    lp = lambda ed: E.evaluate2(rn, ids, ed, tf)["lp_tf"][0]
    e1 = C8.build_edit(UN, sl, "power", C8.head_sets(AV, UN, sl, K), len(ids), "outlier")
    e2 = C8.build_edit(UN, sl, "power", C8.head_sets(AV, UN, sl, 64), len(ids), "outlier")
    d, d2 = abs(lp(e1) - lp(e2)), abs(lp(e1) - lp(None))
    g = d < 1e-6 and d2 > 1e-6
    print(("PASS" if g else "FAIL"), f"ungated edit = C8 power arm |d| {d:.1e}, moves log p {d2:.1e}; {len(sl)} clauses")
    ok &= g
    cl = [(UN[i]["doc"], UN[i]["text"]) for i in sorted(sl)][:3] or [(0, "x")]
    cl = cl + [(1, "another passage")] if len(cl) < 2 else cl
    x1 = judge_hop(rn, r_, "Step 1: a -> b", cl, Y, N, shared=True)
    x2 = judge_hop(rn, r_, "Step 1: a -> b", cl, Y, N, shared=False)
    dd = max(abs(p - q) for p, q in zip(x1, x2))
    print(("PASS" if dd < 1e-4 else "FAIL"), f"hop judge shared prefix = full prefills, max |d| {dd:.1e} over {len(cl)} clauses")
    ok &= dd < 1e-4
    # 4. end to end on 2 items (one wrong with a selection, one right) incl. acceptance, and a report dry run
    global OUT
    real, OUT = OUT, os.path.join(OUT, "_dry")
    os.makedirs(OUT, exist_ok=True)
    PJ = para_judge()
    itr = next(x for x in items if x["base_right"])
    decs, recs = [], []
    for x in (it, itr):
        dc = dec_item(rn, x)
        decs.append(dc)
        for forced in (False, True):            # force the item gate open once so the acceptance path runs
            dcf = dict(dc, gate=True, a_dec=dc["a_dec"] or "zzz") if forced else dc
            rec = edit_item(rn, x, S.get(x["r"]["id"]), dcf, PJ.get(x["r"]["id"]), Y, N)
            if forced and x is it:
                p_ = rec["arms"][PRIMARY]
                a6 = rec["arms"][ARMS[6]]
                good = p_["no_edit"] or (p_["final"] is None) == (not agree(p_["edited"], dcf["a_dec"]))
                good &= a6["no_edit"] or (a6["final"] is None) == (not agree(a6["edited"], dcf["a_dec"]))
                print(("PASS" if good else "FAIL"), "acceptance keeps an edit only if it agrees with a_dec")
                ok &= good
            if not forced:
                recs.append(rec)
        good = set(recs[-1]["arms"]) == set(ARMS)
        print(("PASS" if good else "FAIL"), x["r"]["id"], f"dec {dc['n_tok']} tokens {dc['seconds']}s; edit {recs[-1]['seconds']}s, "
              f"{recs[-1].get('n_edits', 0)} edits")
        ok &= good
    with open(os.path.join(OUT, "dec.part0.jsonl"), "w") as f:
        for r in decs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "edit.part0.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    try:
        cmd_report(None)
        good = "The decomposition and the item gate" in open(os.path.join(OUT, "report.md")).read()
    finally:
        OUT = real
    print(("PASS" if good else "FAIL"), "report dry run")
    ok &= good
    print("[selftest] PASS" if ok else "[selftest] FAIL")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("dec", "edit"):
        r = sp.add_parser(c)
        r.add_argument("--part", type=int, default=0)
        r.add_argument("--nparts", type=int, default=1)
        r.add_argument("--limit", type=int, default=0)
    sp.add_parser("report")
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"dec": lambda a: _loop(a, "dec"), "edit": lambda a: _loop(a, "edit"), "report": cmd_report,
     "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
