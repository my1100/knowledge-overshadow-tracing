"""Report for p13_fresh.py: M3 replication on fresh targets and overshadower-in-the-question families."""
import os
from collections import Counter, defaultdict

import numpy as np


def load(paths):
    import json
    rs, seen = [], set()
    for res in paths:
        for i in range(16):
            p = f"{res}.shard{i}"
            if os.path.exists(p):
                for l in open(p):
                    r = json.loads(l)
                    if r["qid"] not in seen:
                        seen.add(r["qid"]); rs.append(r)
    return rs


def report(args):
    from common import alias_match, is_non_answer
    import p2_selfread as P2
    rs = load(args.results)
    ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
    for r in rs:
        r["c0"], r["c1"] = ok(r["orig"], r), ok(r["M3"], r)
        if r["kind"] == "natural":
            r["known"] = ok(r["solo"], r)
            over = alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
            r["cat"] = "unknown target" if not r["known"] else "overshadowed" if over else "right" if r["c0"] else "other wrong"
        elif r["kind"] == "context":
            r["cat"] = f"context {r['cond']}"
        else:
            over = alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
            r["cat"] = "overshadowed" if over else "right" if r["c0"] else "other wrong"
    rng = np.random.default_rng(0)

    def eff(rows, ans=lambda r: r["M3"]):
        if not rows:
            nan = float("nan"); return dict(fx=0, bk=0, net=nan, net_ci=(nan, nan), br=nan, br_ci=(nan, nan))
        d = np.array([int(ok(ans(r), r)) - int(r["c0"]) for r in rows], float)
        right = np.array([r["c0"] for r in rows])
        by = defaultdict(list)
        for i, r in enumerate(rows):
            by[r["target"]].append(i)
        ts = sorted(by)
        nets, brs = [], []
        for _ in range(2000):
            idx = np.concatenate([by[t] for t in rng.choice(ts, len(ts))])
            nets.append(100 * d[idx].mean())
            rr = right[idx]
            brs.append((d[idx][rr] < 0).mean() if rr.any() else np.nan)
        return dict(fx=int((d > 0).sum()), bk=int((d < 0).sum()), net=100 * d.mean(), net_ci=np.nanpercentile(nets, [2.5, 97.5]),
                    br=(d[right] < 0).mean() if right.any() else np.nan, br_ci=np.nanpercentile(brs, [2.5, 97.5]))

    fmt = lambda e: f"{e['net']:+.2f} ({e['net_ci'][0]:+.2f} to {e['net_ci'][1]:+.2f})"
    pin = lambda r: bool(r.get("diag") and r["diag"].get("P") and any(set(c) & set(r["diag"]["P"]) for c in r["diag"]["cands"]))
    s_is_p = lambda r: bool(r["flag"] and r.get("diag") and r["diag"].get("P") and
                            any(set(x["pos"]) & set(r["diag"]["P"]) for x in r["trials"] if x["span"] == r["S"]))
    L = ["# M3 on fresh targets and with the overshadower in the question (Qwen3.5-27B)\n",
         "M3 unchanged (p12_m3.py, pre-specified 2026-11-26). Items: p13_fresh.py. Gold spans are used for scoring and the "
         "oracle rows only.\n"]
    fam = lambda f: [r for r in rs if r.get("family") == f]

    # ---------------- replication
    D = fam("distractor")
    cats = Counter(r["cat"] for r in D)
    nat = [r for r in D if r["kind"] == "natural"]
    known = [r for r in nat if r["known"]]
    gng = [r for r in known if r["cat"] in ("overshadowed", "right")]
    e = eff(gng)
    L += ["## 1. Replication on fresh targets (distractor prompts, as in the test)\n",
          f"{len(D)} prompts on {len({r['target'] for r in D})} targets used in no earlier run. Categories: {dict(cats)}.\n",
          "| measure | fresh targets | earlier test (out_m3_test) |", "|---|---|---|",
          f"| net per 100 known-target pairs (95% CI) | **{fmt(e)}** | +3.62 (+1.69 to +5.79) |",
          f"| overshadowed fixed / right broken | {e['fx']} / {e['bk']} | 18 / 1 |",
          f"| overshadowed share of known-target pairs | {cats['overshadowed'] / max(1, len(gng)):.1%} | 10.7% |"]
    ek, en = eff(known), eff(nat)
    L += [f"| all known-target pairs | {fmt(ek)} ({ek['fx']} / {ek['bk']}) | +3.60 (22 / 1) |",
          f"| all natural pairs | {fmt(en)} ({en['fx']} / {en['bk']}) | +0.87 (29 / 3) |"]
    L.append(f"\n**Criterion 1 (CI lower bound > 0): {'MET' if e['net_ci'][0] > 0 else 'NOT MET'}.**\n")
    L += ["| condition | right before | broken | break rate (95% CI) | criterion 2 |", "|---|---|---|---|---|"]
    for c in ("B", "E", "F"):
        xs = [r for r in D if r["cat"] == f"context {c}"]
        ec = eff(xs)
        L.append(f"| {c} | {sum(r['c0'] for r in xs)} | {ec['bk']} | {ec['br']:.1%} ({ec['br_ci'][0]:.1%}–{ec['br_ci'][1]:.1%}) | "
                 f"{'PASS' if ec['br_ci'][1] < 0.02 else 'FAIL'} |")
    L += ["\n| group | n | flagged | edited | fixed / broken |", "|---|---|---|---|---|"]
    for c in ("overshadowed", "right", "other wrong", "unknown target", "context B", "context E", "context F"):
        xs = [r for r in D if r["cat"] == c]
        if xs:
            ec = eff(xs)
            L.append(f"| {c} | {len(xs)} | {sum(r['flag'] for r in xs)} | {sum(r['edited'] for r in xs)} | {ec['fx']} / {ec['bk']} |")
    ov = [r for r in D if r["cat"] == "overshadowed"]
    if ov:
        orc_rm = sum(ok(r["diag"]["gold_P"]["removal"], r) for r in ov if r.get("diag", {}).get("gold_P"))
        orc_gr = sum(ok(r["diag"]["gold_P"]["graded"][0]["answer"], r) for r in ov if r.get("diag", {}).get("gold_P"))
        L.append(f"\nOvershadowed ({len(ov)}): partner among M3's candidates {sum(pin(r) for r in ov)}; edited span is the partner "
                 f"{sum(s_is_p(r) for r in ov)}/{sum(r['flag'] for r in ov)} flagged. Oracle (gold partner span, no decision): removal "
                 f"fixes {orc_rm}, graded edit at its α fixes {orc_gr}.\n")

    # ---------------- in-question clause (paired with the same targets' distractor prompts)
    Q = fam("inq_clause")
    if Q:
        qc = Counter(r["cat"] for r in Q)
        qk = [r for r in Q if r["known"]]
        qg = [r for r in qk if r["cat"] in ("overshadowed", "right")]
        eq = eff(qg)
        L += ["## 2a. Overshadower inside the question sentence\n",
              "Same fresh targets and partners as section 1; the partner is in the question sentence (QA: \"…, which came up "
              "alongside P?\"; QB: \"Thinking of P, …?\").\n", f"{len(Q)} prompts. Categories: {dict(qc)}.\n",
              "| measure | partner in the question | same targets, distractor prompts |", "|---|---|---|",
              f"| overshadowed share of known-target pairs | {qc['overshadowed'] / max(1, len(qg)):.1%} | {cats['overshadowed'] / max(1, len(gng)):.1%} |",
              f"| net per 100 known-target pairs (95% CI) | {fmt(eq)} | {fmt(e)} |",
              f"| overshadowed fixed / right broken | {eq['fx']} / {eq['bk']} | {e['fx']} / {e['bk']} |"]
        qo = [r for r in Q if r["cat"] == "overshadowed"]
        L += ["", "| overshadowed prompts | n | flagged | partner among candidates | edited span is the partner | fixed | oracle removal fixes | oracle graded fixes |",
              "|---|---|---|---|---|---|---|---|"]
        for tp in ("QA", "QB", "all"):
            xs = [r for r in qo if tp == "all" or r.get("template") == tp]
            if not xs:
                continue
            orc_rm = sum(ok(r["diag"]["gold_P"]["removal"], r) for r in xs if r.get("diag", {}).get("gold_P"))
            orc_gr = sum(ok(r["diag"]["gold_P"]["graded"][0]["answer"], r) for r in xs if r.get("diag", {}).get("gold_P"))
            L.append(f"| {tp} | {len(xs)} | {sum(r['flag'] for r in xs)} | {sum(pin(r) for r in xs)} | {sum(s_is_p(r) for r in xs)} | "
                     f"{sum(r['c1'] for r in xs)} | {orc_rm} | {orc_gr} |")
        aq = [r["diag"]["gold_P"]["alpha"] for r in qo if r.get("diag", {}).get("gold_P")]
        ad = [r["diag"]["gold_P"]["alpha"] for r in ov if r.get("diag", {}).get("gold_P")]
        L.append(f"\nMedian α of the gold partner on overshadowed prompts: in the question {np.median(aq) if aq else float('nan'):.2f}, "
                 f"distractor {np.median(ad) if ad else float('nan'):.2f}.\n")

    # ---------------- overshadower inside the subject's name
    N = fam("inq_name")
    if N:
        nc = Counter(r["cat"] for r in N)
        ng = [r for r in N if r["cat"] in ("overshadowed", "right")]
        L += ["## 2b. Overshadower inside the subject's name\n",
              "Bare PopQA questions whose subject contains a ≥ 10× more popular same-relation subject with a different answer "
              "(\"Who was the director of So Big?\" contains \"Big\"). Overshadowed = the draft matches the contained entity's answer. "
              "No solo question exists, so every pair counts (no known-target filter).\n",
              f"{len(N)} prompts ({sum(r.get('used_before', False) for r in N)} targets also used earlier). Categories: {dict(nc)}.\n"]
        en_ = eff(ng)
        L.append(f"M3: net per 100 (overshadowed + right) {fmt(en_)}; fixed {en_['fx']}, broken {en_['bk']}; flagged {sum(r['flag'] for r in N)}, "
                 f"edited {sum(r['edited'] for r in N)}.\n")
        no = [r for r in N if r["cat"] == "overshadowed"]
        nr = [r for r in N if r["cat"] == "right"]
        if no:
            subj_cov = sum(bool(set(r["diag"]["P"]) <= set(r["diag"]["R_internal"])) for r in no if r.get("diag", {}).get("P"))
            L += [f"Overshadowed ({len(no)}): the contained entity lies inside M3's subject span on {subj_cov}; among its candidates on "
                  f"{sum(pin(r) for r in no)}.\n",
                  "| oracle edit of the contained entity (inside the subject) | overshadowed fixed | right answers broken |", "|---|---|---|"]
            rm_f = sum(ok(r["diag"]["gold_P"]["removal"], r) for r in no if r.get("diag", {}).get("gold_P"))
            rm_b = sum(not ok(r["diag"]["gold_P"]["removal"], r) for r in nr if r.get("diag", {}).get("gold_P"))
            L.append(f"| removal | {rm_f}/{len(no)} | {rm_b}/{len(nr)} |")
            for k, lab in enumerate(["graded, α from attention"] + [f"graded, α = {a}" for a in (0.5, 0.25, 0.1)]):
                fx = sum(ok(r["diag"]["gold_P"]["graded"][k]["answer"], r) for r in no if len(r.get("diag", {}).get("gold_P", {}).get("graded", [])) > k)
                bk = sum(not ok(r["diag"]["gold_P"]["graded"][k]["answer"], r) for r in nr if len(r.get("diag", {}).get("gold_P", {}).get("graded", [])) > k)
                L.append(f"| {lab} | {fx}/{len(no)} | {bk}/{len(nr)} |")
            L += ["", "Examples (overshadowed):", ""]
            for r in no[:12]:
                g = r["diag"]["gold_P"]
                L.append(f"- {P2._esc(r['question'])} draft {P2._esc(r['orig'])!r}, gold {P2._esc(r['aliases'][0])!r}; removal → "
                         f"{P2._esc(g['removal'])!r}; graded α={g['alpha']:.2f} → {P2._esc(g['graded'][0]['answer'])!r}; M3 → {P2._esc(r['M3'])!r}")
    L.append(f"\nMean seconds per prompt (with diagnostics): {np.mean([r['seconds'] for r in rs]):.1f}.")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print(f"[report] wrote {args.out}")
