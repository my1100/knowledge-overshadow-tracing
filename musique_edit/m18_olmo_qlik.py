"""Backward question likelihood as an arbiter between candidate answers (PREREG_MUSIQUE.md, "Backward question
likelihood as an arbiter between candidate answers", pre-registered 2026-12-16 before any code or run). All 254 dev
items; unedited model; no generation. s(a) = sum_t log p(question_t | documents, answer a, question_<t), teacher-forced,
for the stored candidates draft / gold / a_dec / power (ungated power edit) / null ("N/A").

  python m18_olmo_qlik.py run --part i --nparts n    # GPU (resumes)
  python m18_olmo_qlik.py report                     # CPU: out_qlik/report.md
  python m18_olmo_qlik.py selftest                   # CPU: tiny random OLMo-3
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
import m14_olmo_judge as J14      # noqa: E402
import m17_olmo_judge2 as M17     # noqa: E402

OUT = os.path.join(HERE, "out_qlik")
BACK = ("# Documents\n\n{docs}\n\n# Answer\n\n{a}\n\n# Task\n\nWrite the question about the documents that has the "
        "answer above. Reply with the question only.")
NULL = "N/A"
NAMES = ["draft", "gold", "a_dec", "power", "null"]
REF = re.compile(r"not (specif|mention|provide|state|contain|includ|given|clear|identif|possible|enough)|cannot|can't|"
                 r"no (information|mention|document)|unknown|unable|insufficient|does not|do not|doesn't", re.I)
agree = M17.agree


def refusal(a):
    return bool(a) and bool(REF.search(a))


def load(pat):
    return {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}


def candidates(it, dec, edit):
    """-> (name -> candidate string or None, list of distinct strings)."""
    c = {"draft": it["g"]["final"], "gold": it["r"]["answer"], "a_dec": (dec or {}).get("a_dec"),
         "power": ((edit or {}).get("arms", {}).get("ungated") or {}).get("edited"), "null": NULL}
    c = {k: (v if isinstance(v, str) and v.strip() else None) for k, v in c.items()}
    uniq = []
    for k in NAMES:
        if c[k] is not None and c[k] not in uniq:
            uniq.append(c[k])
    return c, uniq


# ================================================================================================ scoring
def seqs_of(rn, r_, answers):
    docs = J14.docs_of(r_)
    q = rn.encode(r_["question"])[0]
    out = []
    for a in answers:
        p = rn.encode(rn.chat(BACK.format(docs=docs, a=a.strip())))[0]
        out.append((p + q, len(p)))
    return out, q


def score(rn, r_, answers, shared=True):
    """-> per answer the list of per-token log p of the question tokens; question token ids."""
    import torch
    from transformers import DynamicCache
    import p56_ascale as A
    A.STATE.edit = None
    seqs, q = seqs_of(rn, r_, answers)
    out = []

    def lps(logits, s, qs, off):
        lp = torch.log_softmax(logits, -1)
        return [float(lp[t - 1 - off, s[t]]) for t in range(qs, len(s))]
    if not shared or len(seqs) == 1:
        for s, qs in seqs:
            out.append(lps(rn._fwd(s, DynamicCache(), keep=len(s)), s, qs, 0))
            rn.n_prefill += 1
        return out, q
    P = min(qs for _, qs in seqs) - 1
    for s, _ in seqs[1:]:
        P = min(P, next((i for i, (a, b) in enumerate(zip(seqs[0][0], s)) if a != b), P))
    cache = DynamicCache()
    rn._fwd(seqs[0][0][:P], cache)
    rn.n_prefill += 1
    for s, qs in seqs:
        cache.crop(P)
        out.append(lps(rn._fwd(s[P:], cache, keep=len(s) - P), s, qs, P))
    del cache
    return out, q


def run_item(rn, it, dec, edit):
    t0 = time.time()
    rn.n_prefill = 0
    c, uniq = candidates(it, dec, edit)
    tok, q = score(rn, it["r"], uniq)
    by = dict(zip(uniq, tok))
    return {"id": it["r"]["id"], "right": it["base_right"], "cand": c,
            "s": {k: (sum(by[v]) if v is not None else None) for k, v in c.items()},
            "tok": {k: ([round(x, 4) for x in by[v]] if v is not None else None) for k, v in c.items()},
            "q_tok": [rn.tok.decode([t]) for t in q], "n_prefill": rn.n_prefill, "seconds": round(time.time() - t0, 1)}


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    items = [x for i, x in enumerate(E.load_items()) if i % a.nparts == a.part][: a.limit or None]
    out = os.path.join(OUT, f"records.part{a.part}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["r"]["id"] not in done]
    print(f"[qlik] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    D, E2 = load("out_judge2/dec.part*.jsonl"), load("out_judge2/edit.part*.jsonl")
    rn = C8.make_runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            i = it["r"]["id"]
            rec = run_item(rn, it, D.get(i), E2.get(i))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {i} {rec['seconds']}s (total {time.time() - t0:.0f}s)", flush=True)


# ================================================================================================ report
def cmd_report(a):
    from m1_olmo_cause import boot
    items = {x["r"]["id"]: x for x in E.load_items()}
    recs = load(os.path.join(OUT, "records.part*.jsonl"))
    E2 = load("out_judge2/edit.part*.jsonl")
    ids = [i for i in items if i in recs]
    fam = lambda i: i.split("__")[1].split("_")[-1]
    golds = lambda i: [items[i]["r"]["answer"]] + list(items[i]["r"].get("answer_aliases") or [])
    draft = lambda i: items[i]["g"]["final"]

    def right(i, ans):
        if ans is None or m0.norm(ans) == m0.norm(draft(i)):
            return items[i]["base_right"]
        return bool(m0.correct(ans, golds(i))[0])
    per = lambda i, ans: 0 if (ans is None or m0.norm(ans) == m0.norm(draft(i))) else \
        ((1 if right(i, ans) else 0) if not items[i]["base_right"] else (0 if right(i, ans) else -1))
    RT = [i for i in ids if items[i]["base_right"]]; WR = [i for i in ids if not items[i]["base_right"]]
    C = lambda i, k: recs[i]["cand"][k]; S = lambda i, k: recs[i]["s"][k]
    words = lambda x: len(m0.norm(x).split())
    L = []
    P = L.append
    P("# Backward question likelihood as an arbiter (OLMo-3.1-32B-Instruct, MuSiQue dev)\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Backward question likelihood as an arbiter between candidate answers\". "
      f"Items {len(ids)} ({len(RT)} right, {len(WR)} wrong). s(a) = sum of log p(question tokens | documents, a). "
      f"Unedited model, stored candidates only. Numbers only.\n")

    # 1. decisive pairs
    def pairs(alts, allow_ref=False):
        out = []
        for i in ids:
            for k in alts:
                x = C(i, k)
                if x is None or agree(x, draft(i)) or (refusal(x) and not allow_ref):
                    continue
                rd, rx = right(i, draft(i)), right(i, x)
                if rd == rx:
                    continue
                d = S(i, k) - S(i, "draft")
                out.append({"id": i, "alt": k, "alt_right": rx, "acc": 0.5 if d == 0 else float((d > 0) == rx), "d": d, "x": x})
        return out

    def acc_row(nm, pr):
        if not pr:
            P(f"| {nm} | 0 | | | |")
            return None
        m, lo, hi = boot([p["acc"] for p in pr], [fam(p["id"]) for p in pr])
        P(f"| {nm} | {len(pr)} ({sum(p['alt_right'] for p in pr)} alternative right) | {m:.3f} | {lo:.3f} to {hi:.3f} | "
          f"{np.mean([p['acc'] for p in pr if p['alt_right']]) if any(p['alt_right'] for p in pr) else float('nan'):.2f} / "
          f"{np.mean([p['acc'] for p in pr if not p['alt_right']]) if any(not p['alt_right'] for p in pr) else float('nan'):.2f} |")
        return m, lo, hi
    P("## 1. Pairwise accuracy on decisive draft-vs-alternative pairs\n")
    P("A pair: alternative differs from the draft, is not a refusal, exactly one of the two is right. Accuracy = share "
      "where the right one has the higher s (ties 0.5); 95% cluster bootstrap (final-hop clusters).\n")
    P("| pairs | n | accuracy | 95% interval | accuracy when alternative right / when draft right |\n|---|---|---|---|---|")
    prim = pairs(["a_dec", "power"])
    res = acc_row("**primary: a_dec and power pooled**", prim)
    acc_row("a_dec only", pairs(["a_dec"]))
    acc_row("power only", pairs(["power"]))
    acc_row("pooled, alternative <= 8 words", [p for p in prim if words(p["x"]) <= 8])
    acc_row("pooled, alternative > 8 words", [p for p in prim if words(p["x"]) > 8])
    acc_row("pooled, refusals included", pairs(["a_dec", "power"], allow_ref=True))
    refp = [p for p in pairs(["a_dec", "power"], allow_ref=True) if refusal(p["x"])]
    P(f"\nRefusal alternatives on decisive pairs: {len(refp)}; s prefers the refusal on {sum(p['d'] > 0 for p in refp)}.\n")
    P("By cause label (pooled primary pairs; right items listed as 'right'):\n")
    P("| group | pairs | accuracy |\n|---|---|---|")
    g = collections.defaultdict(list)
    for p in prim:
        g["right" if items[p["id"]]["base_right"] else J14.grp(items[p["id"]])].append(p["acc"])
    for k, v in sorted(g.items(), key=lambda kv: -len(kv[1])):
        P(f"| {k} | {len(v)} | {np.mean(v):.2f} |")
    if res:
        m, lo, hi = res
        verdict = "pass" if (m >= 0.80 and lo >= 0.65) else ("partial" if m >= 0.65 else "fail")
        P(f"\nPre-registered verdict on the primary: **{verdict}** (pass: >= 0.80 with lower bound >= 0.65; partial 0.65-0.80; fail < 0.65).\n")

    # 2. gold vs wrong draft
    gw = [i for i in WR if C(i, "gold") is not None and not agree(C(i, "gold"), draft(i))]
    v = [0.5 if S(i, "gold") == S(i, "draft") else float(S(i, "gold") > S(i, "draft")) for i in gw]
    m, lo, hi = boot(v, [fam(i) for i in gw])
    P(f"## 2. Gold vs wrong draft\n\ns(gold) > s(draft) on {m:.3f} of {len(gw)} wrong items (95% {lo:.3f} to {hi:.3f}).\n")

    # 3. switch rules
    P("## 3. Switch rules (final = draft unless stated; scored against the stored draft)\n")
    P("| rule | switches on right | broken | switches on wrong | fixed | net | per-item net (95%) | paired vs m17 primary | paired vs always-a_dec |\n|---|---|---|---|---|---|---|---|---|")
    ok = lambda i, k: C(i, k) is not None and not refusal(C(i, k))

    def r_dec(i):
        return C(i, "a_dec") if ok(i, "a_dec") and S(i, "a_dec") > S(i, "draft") else None

    def r_pow(i):
        return C(i, "power") if ok(i, "power") and S(i, "power") > S(i, "draft") else None

    def r_arb(i):
        best, bs = None, S(i, "draft")
        for k in ("a_dec", "power"):
            if ok(i, k) and S(i, k) > bs:
                best, bs = C(i, k), S(i, k)
        return best

    def m17p(i):
        return (E2.get(i, {}).get("arms", {}).get(M17.PRIMARY) or {}).get("final")

    def always(i):
        return C(i, "a_dec") if C(i, "a_dec") is not None and not agree(C(i, "a_dec"), draft(i)) else None

    def short(i):
        x = C(i, "a_dec")
        return x if x is not None and not agree(x, draft(i)) and not refusal(x) and words(x) <= 8 else None
    cl = [fam(i) for i in ids]
    base17 = {i: per(i, m17p(i)) for i in ids}
    baseA = {i: per(i, always(i)) for i in ids}
    for nm, f in (("(a) a_dec if s(a_dec) > s(draft)", r_dec), ("(b) power if s(power) > s(draft)", r_pow),
                  ("**(c) arbiter: argmax s over {draft, a_dec, power}**", r_arb), ("m17 primary (reference)", m17p),
                  ("always a_dec when it differs (reference)", always), ("short non-refusal a_dec (post hoc reference)", short)):
        sw = {i: f(i) for i in ids}
        ch = lambda i: sw[i] is not None and m0.norm(sw[i]) != m0.norm(draft(i))
        vv = [per(i, sw[i]) for i in ids]
        mm, lo, hi = boot(vv, cl)
        d1 = boot([x - base17[i] for x, i in zip(vv, ids)], cl)
        d2 = boot([x - baseA[i] for x, i in zip(vv, ids)], cl)
        P(f"| {nm} | {sum(ch(i) for i in RT)} | {sum(per(i, sw[i]) == -1 for i in RT)} | {sum(ch(i) for i in WR)} | "
          f"{sum(per(i, sw[i]) == 1 for i in WR)} | {sum(vv):+d} | {mm:+.3f} ({lo:+.3f} to {hi:+.3f}) | "
          f"{d1[0]:+.3f} ({d1[1]:+.3f} to {d1[2]:+.3f}) | {d2[0]:+.3f} ({d2[1]:+.3f} to {d2[2]:+.3f}) |")

    # 4. draft-only signal
    def auc(f, pos, neg):
        x, y = np.array([f(i) for i in pos], float), np.array([f(i) for i in neg], float)
        return float(np.mean([(u > y).mean() + 0.5 * (u == y).mean() for u in x]))
    lift = lambda i: S(i, "null") - S(i, "draft")
    nq = lambda i: len(recs[i]["q_tok"])
    P(f"\n## 4. Draft-only signal\n\nAUC (wrong above right) of s(null) - s(draft): {auc(lift, WR, RT):.3f}; per question token: "
      f"{auc(lambda i: lift(i) / nq(i), WR, RT):.3f}. Median s(draft) - s(null): right {np.median([-lift(i) for i in RT]):.2f}, "
      f"wrong {np.median([-lift(i) for i in WR]):.2f}; s(gold) - s(null) on wrong items {np.median([S(i, 'gold') - S(i, 'null') for i in WR]):.2f}.\n")

    # 5. localisation
    P("## 5. Localisation: question tokens with the largest log p gain for the right candidate over the wrong one\n")
    for k in ("a_dec", "power"):
        pk = [p for p in prim if p["alt"] == k]
        P(f"### {k} pairs ({len(pk)})\n")
        for p in sorted(pk, key=lambda p: -abs(p["d"]))[:8]:
            i = p["id"]
            ra, wa = (k, "draft") if p["alt_right"] else ("draft", k)
            dl = np.array(recs[i]["tok"][ra]) - np.array(recs[i]["tok"][wa])
            top = np.argsort(-dl)[:3]
            P(f"- {'OK ' if p['acc'] == 1 else 'MISS'} Q: {items[i]['r']['question']} | right: {C(i, ra)[:60]} | wrong: {C(i, wa)[:60]} | "
              f"s(right) - s(wrong) {S(i, ra) - S(i, wa):+.2f} | top tokens: " + ", ".join(f"'{recs[i]['q_tok'][t].strip()}' {dl[t]:+.2f}" for t in top))
        P("")
    P(f"Compute: {np.mean([recs[i]['seconds'] for i in ids]):.1f} s per item, {np.mean([recs[i]['n_prefill'] for i in ids]):.1f} prefills per item.")
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


# ================================================================================================ selftest
def cmd_selftest(a):
    import torch
    from transformers import DynamicCache
    import p56_ascale as A
    import p58_ascale_r3 as R3
    R3.register3()
    ok = True
    m, tok = A.tiny_model()
    rn = C8.make_runner(m, tok)
    # 1. refusal regex and dedup on hand-made cases
    g = refusal("The documents do not provide the winner") and refusal("Not specified in the documents") and \
        not refusal("Toronto Coach Terminal") and not refusal("11 February 1929") and not refusal(NULL)
    fake = {"g": {"final": "Paris"}, "r": {"answer": "Paris", "question": "q?"}}
    c, u = candidates(fake, {"a_dec": "Lyon"}, {"arms": {"ungated": {"edited": None}}})
    g &= c["power"] is None and u == ["Paris", "Lyon", NULL] and c["gold"] == "Paris"
    c2, u2 = candidates(fake, None, None)
    g &= c2["a_dec"] is None and u2 == ["Paris", NULL]
    print(("PASS" if g else "FAIL"), "refusal regex and candidate deduplication on hand-made cases")
    ok &= g
    # 2. question tokens; shared prefix = full prefills = manual full forward
    items = E.load_items()
    it = next(x for x in items if not x["base_right"])
    r_ = it["r"]
    ans = [it["g"]["final"], r_["answer"], "Some other answer, longer than the rest", NULL]
    seqs, q = seqs_of(rn, r_, ans)
    g = rn.tok.decode(q) == r_["question"] and all(s[qs:] == q for s, qs in seqs)
    print(("PASS" if g else "FAIL"), f"question tokens decode to the question ({len(q)} tokens) and end every sequence")
    ok &= g
    A.STATE.edit = None
    x1, _ = score(rn, r_, ans, shared=True)
    x2, _ = score(rn, r_, ans, shared=False)
    d = max(abs(p - q_) for a1, a2 in zip(x1, x2) for p, q_ in zip(a1, a2))
    s, qs = seqs[2]
    full = torch.log_softmax(rn.model(input_ids=torch.tensor([s])).logits[0].float(), -1)
    man = [float(full[t - 1, s[t]]) for t in range(qs, len(s))]
    d2 = max(abs(p - q_) for p, q_ in zip(man, x1[2]))
    g = d < 1e-4 and d2 < 1e-4 and all(len(v) == len(q) for v in x1) and len({round(sum(v), 6) for v in x1}) > 1
    print(("PASS" if g else "FAIL"), f"shared prefix = full prefills (max |d| {d:.1e}); = manual full forward (max |d| {d2:.1e}); scores differ by answer")
    ok &= g
    # 3. end to end on 2 items, report dry run
    global OUT
    real, OUT = OUT, os.path.join(OUT, "_dry")
    os.makedirs(OUT, exist_ok=True)
    D, E2 = load("out_judge2/dec.part*.jsonl"), load("out_judge2/edit.part*.jsonl")
    itr = next(x for x in items if x["base_right"])
    recs = []
    for x in (it, itr):
        rec = run_item(rn, x, D.get(x["r"]["id"]), E2.get(x["r"]["id"]))
        recs.append(rec)
        good = set(rec["s"]) == set(NAMES) and rec["n_prefill"] == 1 and all(
            (rec["s"][k] is None) == (rec["cand"][k] is None) for k in NAMES)
        print(("PASS" if good else "FAIL"), x["r"]["id"], f"{rec['seconds']}s, candidates {[k for k in NAMES if rec['cand'][k]]}")
        ok &= good
    with open(os.path.join(OUT, "records.part0.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    try:
        cmd_report(None)
        good = "Switch rules" in open(os.path.join(OUT, "report.md")).read()
    except Exception as e:  # noqa: BLE001
        print("report error:", repr(e))
        good = False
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
