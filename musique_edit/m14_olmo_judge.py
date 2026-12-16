"""Judge-gated paragraph outlier rule (PREREG_MUSIQUE.md, "Judge-gated paragraph outlier rule", pre-registered 2026-12-16
before any code or run). All 254 dev items; stored stage-1 signal and selection of the outlier run's hard z3.5 unreq arm;
the unedited model's yes/no judgement of every paragraph (in context and isolated) decides which outliers may be edited.

  python m14_olmo_judge.py run --part i --nparts n   # GPU (resumes)
  python m14_olmo_judge.py report                    # CPU: out_judge/report.md
  python m14_olmo_judge.py selftest                  # CPU: tiny random OLMo-3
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
import m8_olmo_combo as C8        # noqa: E402,F401  (sets up PHASE0 on sys.path)
import m0_baseline as m0          # noqa: E402
import m3_olmo_e2e as E           # noqa: E402
import m4_olmo_global as M4       # noqa: E402
import m7_olmo_outlier as M7      # noqa: E402

OUT = os.path.join(HERE, "out_judge")
STORED = "hard z3.5 unreq"
Z0 = 3.5
J_CTX = ("# Documents\n\n{docs}\n\n# Question\n\n{q}\n\n# Task\n\nAnswering the question may take several steps, each using a "
         "fact from one document. Is Document {k} one of the documents needed to answer the question? Reply with Yes or No only.")
J_ISO = ('Here is a question: "{q}"\n\nHere is a document:\n\n{title}\n{text}\n\nAnswering the question may take several '
         "steps, each using a fact from one document. Does this document give a fact needed for one of those steps? Reply "
         "with Yes or No only.")
ARMS = ["ungated (rerun)", "context judge, suppression gated", "context judge, both gated", "isolated judge, both gated",
        "gold, suppression gated", "gold, both gated"]
PRIMARY = ARMS[2]
GROUPS = ["confirmed overshadowing", "other overshadowing (K5 stands)", "stopped short", "cannot use the evidence", "other",
          "perturbation"]


# ================================================================================================ judges
def yn_sets(rn):
    fi = lambda ws: sorted({rn.encode(w)[0][0] for w in ws})
    return fi(("Yes", " Yes", "yes")), fi(("No", " No", "no"))


def yes_score(z, Y, N):
    p = z.float().softmax(-1)
    y, n = float(p[Y].sum()), float(p[N].sum())
    return y / max(y + n, 1e-30)


def docs_of(r_):
    return "\n\n".join(f"Document {i + 1}: {p['title']}\n{p['paragraph_text']}" for i, p in enumerate(r_["paragraphs"]))


def judge_context(rn, r_, Y, N, shared=True):
    """In-context judge for every paragraph; shared=True prefills the common prefix once and runs each suffix from it."""
    from transformers import DynamicCache
    docs = docs_of(r_)
    seqs = [rn.encode(rn.chat(J_CTX.format(docs=docs, q=r_["question"], k=k + 1)))[0] for k in range(len(r_["paragraphs"]))]
    if not shared:
        out = []
        for s in seqs:
            out.append(yes_score(rn._fwd(s, DynamicCache())[-1], Y, N))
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
        out.append(yes_score(rn._fwd(s[P:], cache)[-1], Y, N))
    return out


def judge_isolated(rn, r_, Y, N):
    from transformers import DynamicCache
    out = []
    for p in r_["paragraphs"]:
        ids = rn.encode(rn.chat(J_ISO.format(q=r_["question"], title=p["title"], text=p["paragraph_text"])))[0]
        out.append(yes_score(rn._fwd(ids, DynamicCache())[-1], Y, N))
        rn.n_prefill += 1
    return out


# ================================================================================================ edit and gates
def vec_edit(P, O, E_):
    """m7's hard edit: - log 10 on O's tokens, + log 2 on E's tokens (all layers and heads, strictly later queries)."""
    import torch
    lw = [0.0] * len(P)
    for k in O:
        lw[k] = -M7.B_DOWN
    for k in E_:
        lw[k] = M7.B_UP
    pos, w = [], []
    for tk, x in zip(P, lw):
        if x:
            pos += tk
            w += [x] * len(tk)
    return M4.VecEdit(torch.tensor(pos, dtype=torch.long), torch.tensor(w)) if pos else None


def gate(O, E_, needed, sup_only):
    """Drop from O the paragraphs judged needed; unless sup_only, keep in E only the paragraphs judged needed."""
    return [k for k in O if not needed[k]], (list(E_) if sup_only else [k for k in E_ if needed[k]])


def specs(O, E_, lc, li, gold):
    return {ARMS[0]: (list(O), list(E_)), ARMS[1]: gate(O, E_, lc, True), ARMS[2]: gate(O, E_, lc, False),
            ARMS[3]: gate(O, E_, li, False), ARMS[4]: gate(O, E_, gold, True), ARMS[5]: gate(O, E_, gold, False)}


def run_item(rn, it, ou, Y, N):
    t0 = time.time()
    rn.n_prefill = 0
    r_, g = it["r"], it["g"]
    user = m0.build_prompt(r_)
    prompt = rn.chat(user)
    ids, offs = rn.encode(prompt)
    r0 = prompt.find(user)
    P = M4.para_tokens(user, r_, offs, r0)
    tf = (rn.answer_ids(g["final"] or " "), rn.answer_ids(r_["answer"]))
    plain = E.evaluate2(rn, ids, None, tf)
    PL = {"answer": plain["final"], "margin": plain["lp_tf"][1] - plain["lp_tf"][0], "lp_draft": plain["lp_tf"][0],
          "same_as_baseline": m0.norm(plain["final"]) == m0.norm(g["final"])}
    O, E_ = M7.select(ou["r"], ou["z"], ou["req"], Z0, True)
    assert O == ou["arms"][STORED]["O"] and E_ == ou["arms"][STORED]["E"], r_["id"]
    sc = judge_context(rn, r_, Y, N)
    si = judge_isolated(rn, r_, Y, N)
    gold = [bool(p["is_supporting"]) for p in r_["paragraphs"]]
    rec = {"id": r_["id"], "right": it["base_right"], "T": len(ids), "plain": PL, "O": O, "E": E_,
           "judge": {"context": [round(x, 5) for x in sc], "isolated": [round(x, 5) for x in si]}, "arms": {}}
    done = {}
    for arm, (o, e) in specs(O, E_, [x >= 0.5 for x in sc], [x >= 0.5 for x in si], gold).items():
        info = {"O": o, "E": e}
        if not o and not e:
            rec["arms"][arm] = dict(PL, no_edit=True, **info)
            continue
        key = (tuple(o), tuple(e))
        if key not in done:
            ev = E.evaluate2(rn, ids, vec_edit(P, o, e), tf)
            done[key] = {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0]}
        rec["arms"][arm] = dict(done[key], **info)
    rec.update(n_edits=len(done), n_prefill=rn.n_prefill, seconds=round(time.time() - t0, 1))
    return rec


def stored():
    return {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, "out_outlier/records.part*.jsonl")))
            for l in open(f)}


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    S = stored()
    items = [x for x in E.load_items() if x["r"]["id"] in S]
    items = [x for i, x in enumerate(items) if i % a.nparts == a.part][: a.limit or None]
    out = os.path.join(OUT, f"records.part{a.part}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["r"]["id"] not in done]
    print(f"[judge] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    rn = M4.make_runner()
    Y, N = yn_sets(rn)
    print(f"  yes tokens {Y} no tokens {N}", flush=True)
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = run_item(rn, it, S[it["r"]["id"]], Y, N)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['r']['id']} {rec['seconds']}s prefills={rec['n_prefill']} edits={rec['n_edits']} "
                  f"(total {time.time() - t0:.0f}s)", flush=True)


# ================================================================================================ report
def auroc(pos, neg):
    a, b = np.asarray(pos, float), np.asarray(neg, float)
    if not len(a) or not len(b):
        return float("nan")
    return float(np.mean([(x > b).mean() + 0.5 * (x == b).mean() for x in a]))


def hop_pos(r_):
    """paragraph index -> 'first hop' / 'middle hop' / 'final hop' for supporting paragraphs named by the decomposition."""
    idx = [h.get("paragraph_support_idx") for h in r_.get("question_decomposition") or []]
    out = {}
    for j, k in enumerate(idx):
        if k is None:
            continue
        out.setdefault(k, "first hop" if j == 0 else ("final hop" if j == len(idx) - 1 else "middle hop"))
    return out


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
    S = stored()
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
    P("# Judge-gated paragraph outlier rule (OLMo-3.1-32B-Instruct, MuSiQue dev)\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Judge-gated paragraph outlier rule\". Items {len(recs)} ({len(Rt)} right, "
      f"{len(W)} wrong). Plain = baseline on {sum(r['plain']['same_as_baseline'] for r in recs)}. Selection = stored "
      f"{STORED!r}. Numbers only.\n")
    rep = sum(m0.norm(r["arms"][ARMS[0]]["answer"]) == m0.norm(S[r["id"]]["arms"][STORED]["answer"]) for r in recs)
    rep_e = [r for r in recs if not r["arms"][ARMS[0]].get("no_edit")]
    rep_ee = sum(m0.norm(r["arms"][ARMS[0]]["answer"]) == m0.norm(S[r["id"]]["arms"][STORED]["answer"]) for r in rep_e)
    P(f"Reproduction: ungated (rerun) = stored arm on {rep}/{len(recs)} (on the {len(rep_e)} edited prompts: {rep_ee}).\n")
    P("## Gate results\n")
    P("| arm | prompts edited: right / wrong | wrong: fixed | wrong: changed, still wrong | wrong: unchanged | right: broken | "
      "right: changed, still right | net | mean per-item net (95% CI) |")
    P("|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        ed = lambda rs: sum(not r["arms"][arm].get("no_edit") for r in rs)
        cw = collections.Counter(st(items[r["id"]], r["arms"][arm]["answer"]) for r in W)
        cr = collections.Counter(st(items[r["id"]], r["arms"][arm]["answer"]) for r in Rt)
        per = [{"fixed": 1, "broken": -1}.get(st(items[r["id"]], r["arms"][arm]["answer"]), 0) for r in recs]
        m, lo, hi = boot(per, [fam(r["id"]) for r in recs])
        P(f"| {arm}{' (primary)' if arm == PRIMARY else ''} | {ed(Rt)} / {ed(W)} | {cw['fixed']} | {cw['changed']} | "
          f"{cw['unchanged']} | {cr['broken']} | {cr['still right']} | {cw['fixed'] - cr['broken']:+d} | "
          f"{m:+.3f} ({lo:+.3f} to {hi:+.3f}) |")
    # ---- judge accuracy
    P("\n## Judge accuracy against the supporting-paragraph labels\n")
    P("| judge | AUROC (all paragraphs) | accuracy at 0.5 | judged needed: supporting / non-supporting | supporting by hop: first / middle / final | "
      "AUROC on right items / wrong items |")
    P("|---|---|---|---|---|---|")
    for J in ("context", "isolated"):
        pos, neg, hp = [], [], collections.defaultdict(list)
        pr, nr, pw, nw = [], [], [], []
        for r in recs:
            r_ = items[r["id"]]["r"]
            h = hop_pos(r_)
            for k, (p, s) in enumerate(zip(r_["paragraphs"], r["judge"][J])):
                (pos if p["is_supporting"] else neg).append(s)
                if p["is_supporting"]:
                    hp[h.get(k, "unlisted")].append(s >= 0.5)
                tgt = (pr, nr) if items[r["id"]]["base_right"] else (pw, nw)
                tgt[0 if p["is_supporting"] else 1].append(s)
        acc = (sum(x >= 0.5 for x in pos) + sum(x < 0.5 for x in neg)) / (len(pos) + len(neg))
        hs = " / ".join(f"{np.mean(hp[k]):.0%} ({len(hp[k])})" if hp[k] else "-" for k in ("first hop", "middle hop", "final hop"))
        P(f"| {J} | {auroc(pos, neg):.3f} | {acc:.1%} | {np.mean(np.array(pos) >= 0.5):.0%} of {len(pos)} / "
          f"{np.mean(np.array(neg) >= 0.5):.1%} of {len(neg)} | {hs} | {auroc(pr, nr):.3f} / {auroc(pw, nw):.3f} |")
    P("\nCandidate paragraphs only (the stored selection; judged needed / supporting):\n")
    P("| set | items | paragraphs | supporting | context judge: needed | context: needed and supporting | context: not needed and not supporting | "
      "isolated: needed | isolated: needed and supporting | isolated: not needed and not supporting |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for side in ("O", "E"):
        for name, rs in (("right", Rt), ("wrong", W)):
            xs = [(r, k) for r in rs for k in r[side]]
            sup = lambda r, k: bool(items[r["id"]]["r"]["paragraphs"][k]["is_supporting"])
            nd = lambda r, k, J: r["judge"][J][k] >= 0.5
            P(f"| {side} on {name} items | {sum(bool(r[side]) for r in rs)} | {len(xs)} | {sum(sup(r, k) for r, k in xs)} | "
              + " | ".join(f"{sum(nd(r, k, J) for r, k in xs)} | {sum(nd(r, k, J) and sup(r, k) for r, k in xs)} | "
                           f"{sum((not nd(r, k, J)) and not sup(r, k) for r, k in xs)}" for J in ("context", "isolated")) + " |")
    lpd = lambda r: -r["plain"]["lp_draft"]
    P(f"\nRecorded, not a gate: plain draft log p, AUC for telling wrong items from right ones (lower log p = wrong): "
      f"{auroc([lpd(r) for r in W], [lpd(r) for r in Rt]):.3f}; median draft log p right {np.median([r['plain']['lp_draft'] for r in Rt]):+.2f}, "
      f"wrong {np.median([r['plain']['lp_draft'] for r in W]):+.2f}.")
    # ---- by cause label, confirmed cases
    G = collections.defaultdict(list)
    for r in W:
        G[grp(items[r["id"]])].append(r)
    P("\n## Wrong answers fixed by cause label\n")
    P("| arm | " + " | ".join(f"{g_} ({len(G[g_])})" for g_ in GROUPS) + " |\n|---|" + "---|" * len(GROUPS))
    for arm in ARMS:
        P(f"| {arm} | " + " | ".join(str(sum(right(items[r['id']], r['arms'][arm]['answer']) for r in G[g_])) for g_ in GROUPS) + " |")
    P("\n## The 5 confirmed overshadowing cases\n")
    for r in W:
        it = items[r["id"]]
        if not it["confirmed"]:
            continue
        ps = it["r"]["paragraphs"]
        lab = lambda k: (f"{k + 1} ({'supporting' if ps[k]['is_supporting'] else 'not supporting'}; context "
                         f"{r['judge']['context'][k]:.2f}, isolated {r['judge']['isolated'][k]:.2f})")
        P(f"**{it['r']['question']}** gold {it['r']['answer']!r}; draft {it['g']['final']!r}. O: "
          f"{', '.join(lab(k) for k in r['O']) or 'none'}; E: {', '.join(lab(k) for k in r['E']) or 'none'}.\n")
        P("| arm | O | E | answer |\n|---|---|---|---|")
        for arm in ARMS:
            x = r["arms"][arm]
            P(f"| {arm} | {[k + 1 for k in x['O']]} | {[k + 1 for k in x['E']]} | {x['answer'][:40]}{' ✓' if right(it, x['answer']) else ''} |")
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
    rn = M4.make_runner(m, tok)
    Y, N = yn_sets(rn)
    S = stored()
    items = [x for x in E.load_items() if x["r"]["id"] in S]
    # 1. yes_score from the Yes / No sets
    z = torch.full((m.config.vocab_size,), -20.0)
    z[Y[0]], z[N[0]] = 2.0, 1.0
    s = yes_score(z, Y, N)
    want = float(torch.softmax(z, -1)[Y].sum() / (torch.softmax(z, -1)[Y].sum() + torch.softmax(z, -1)[N].sum()))
    g = abs(s - want) < 1e-6 and abs(s - 1 / (1 + np.exp(-1.0))) < 1e-3 and len(Y) >= 1 and len(N) >= 1 and not set(Y) & set(N)
    print(("PASS" if g else "FAIL"), f"yes score {s:.4f} (want {want:.4f}); yes tokens {Y}, no tokens {N}")
    ok &= g
    # 2. gates drop exactly the intended units
    needed = {1: True, 2: False, 3: False, 4: True}
    g = (gate([1, 2], [3], needed, True) == ([2], [3]) and gate([1, 2], [3], needed, False) == ([2], [])
         and gate([1, 2], [4], needed, False) == ([2], [4]) and gate([1], [], needed, False) == ([], []))
    print(("PASS" if g else "FAIL"), "gates: O keeps not-needed; E (both gated) keeps needed; suppression-gated E untouched")
    ok &= g
    # 3. ungated edit = m7's edit for the same O and E (an item with both)
    sa = lambda x: S[x["r"]["id"]]["arms"][STORED]
    it = ([x for x in items if sa(x)["O"] and sa(x)["E"]] or [x for x in items if sa(x)["O"]])[0]
    ou = S[it["r"]["id"]]
    r_ = it["r"]
    user = m0.build_prompt(r_)
    prompt = rn.chat(user)
    ids, offs = rn.encode(prompt)
    P = M4.para_tokens(user, r_, offs, prompt.find(user))
    O, E_ = M7.select(ou["r"], ou["z"], ou["req"], Z0, True)
    lw = M7.unit_logw(ou["r"], ou["z"], ou["req"], Z0, "hard", True)
    pos, w = [], []
    for tk, x in zip(P, lw):
        if x:
            pos += tk
            w += [x] * len(tk)
    tf = (ids[-3:],)
    lp = lambda ed: E.evaluate2(rn, ids, ed, tf)["lp_tf"][0]
    d = abs(lp(vec_edit(P, O, E_)) - lp(M4.VecEdit(torch.tensor(pos, dtype=torch.long), torch.tensor(w))))
    d2 = abs(lp(vec_edit(P, O, E_)) - lp(None))
    g = d < 1e-6 and d2 > 1e-6 and (O, E_) == (ou["arms"][STORED]["O"], ou["arms"][STORED]["E"]) and vec_edit(P, [], []) is None
    print(("PASS" if g else "FAIL"), f"ungated = m7 edit |d| {d:.1e}; differs from plain {d2:.1e}; O {O} E {E_} = stored")
    ok &= g
    # 4. cache-shared context judge = one full prefill per paragraph
    a_ = judge_context(rn, r_, Y, N, shared=True)
    b_ = judge_context(rn, r_, Y, N, shared=False)
    d = max(abs(x - y) for x, y in zip(a_, b_))
    g = d < 1e-4 and len(a_) == len(r_["paragraphs"])
    print(("PASS" if g else "FAIL"), f"context judge, shared prefix vs full prefills: max |d| {d:.1e} over {len(a_)} paragraphs")
    ok &= g
    # 5. end to end on 2 items (one with an outlier) and a report dry run
    recs = []
    for it_ in [it, next(x for x in items if x["base_right"])]:
        rec = run_item(rn, it_, S[it_["r"]["id"]], Y, N)
        recs.append(rec)
        good = set(rec["arms"]) == set(ARMS) and len(rec["judge"]["context"]) == len(it_["r"]["paragraphs"])
        print(("PASS" if good else "FAIL"), it_["r"]["id"], f"{rec['n_prefill']} passes, {rec['n_edits']} edits, {rec['seconds']}s")
        ok &= good
    global OUT
    real, OUT = OUT, os.path.join(OUT, "_dry")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "records.part0.jsonl"), "w") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    try:
        cmd_report(None)
        good = "Judge accuracy" in open(os.path.join(OUT, "report.md")).read()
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
