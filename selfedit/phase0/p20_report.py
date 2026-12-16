"""Report for the pre-registered M3-SQ confirmation and generality runs (PREREG_M3SQ.md).
  python p20_report.py --results out_confirm2/results.jsonl --baseline out_confirm2/baseline.jsonl --title "..." --out out_confirm2/report.md
"""
import argparse
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np


def load(path):
    d = {}
    for f in sorted(glob.glob(f"{path}.shard*")):
        for l in open(f):
            r = json.loads(l); d.setdefault(r["qid"], r)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--baseline", required=True)
    ap.add_argument("--title", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from common import alias_match, is_non_answer, normalize
    ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
    R, B = load(a.results), load(a.baseline)
    rows = []
    for q, r in R.items():
        b = B.get(q)
        if b is None:
            continue
        r["base"], r["solo_ref"] = b["baseline"], b["solo_q"]
        r["c0"] = ok(r["orig"], r)
        if r["kind"] == "context":
            r["cat"] = f"context {r['cond']}"
        else:
            known = ok(r["solo"], r)
            over = alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
            r["cat"] = "unknown target" if not known else "overshadowed" if over else "right" if r["c0"] else "other wrong"
        rows.append(r)
    rng = np.random.default_rng(0)

    def boot(xs, f):
        d = np.array([f(r) for r in xs], float)
        by = defaultdict(list)
        for i, r in enumerate(xs):
            by[r["target"]].append(i)
        ts = sorted(by)
        bs = [d[np.concatenate([by[t] for t in rng.choice(ts, len(ts))])].mean() for _ in range(2000)]
        return d.mean(), np.percentile(bs, [2.5, 97.5])

    def net(xs, key):
        m, ci = boot(xs, lambda r: int(ok(r[key], r)) - int(r["c0"]))
        fx = sum(ok(r[key], r) and not r["c0"] for r in xs); bk = sum(r["c0"] and not ok(r[key], r) for r in xs)
        return f"{100 * m:+.2f} ({100 * ci[0]:+.2f} to {100 * ci[1]:+.2f})", fx, bk, ci[0] > 0

    fams = sorted({r["family"] for r in rows})
    L = [f"# {a.title}\n", "Pre-registered in PREREG_M3SQ.md. M3-SQ = `p12_m3.py --subject selfq` (graded edit). Baseline = "
         "SQ-rewrite (`p17_baseline.py`). Solo = the bare question (reference only: it ignores the prompt).\n",
         f"{len(rows)} prompts with both runs ({len(R)} M3-SQ records, {len(B)} baseline records).\n",
         "## Criterion 1: net per 100 known-target pairs (overshadowed + right drafts)\n",
         "| family | known-target n | overshadowed share | M3-SQ net (95% CI) | fixed / broken | criterion 1 | baseline net (95% CI) | fixed / broken | M3-SQ − baseline (95% CI) | solo net |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for fam in fams:
        kn = [r for r in rows if r["family"] == fam and r["cat"] in ("overshadowed", "right")]
        if not kn:
            continue
        n3, f3, b3, c1 = net(kn, "M3"); nb, fb, bb, _ = net(kn, "base"); ns, _, _, _ = net(kn, "solo_ref")
        m, ci = boot(kn, lambda r: int(ok(r["M3"], r)) - int(ok(r["base"], r)))
        sh = sum(r["cat"] == "overshadowed" for r in kn) / len(kn)
        L.append(f"| {fam} | {len(kn)} | {sh:.1%} | {n3} | {f3} / {b3} | {'MET' if c1 else 'NOT MET'} | {nb} | {fb} / {bb} | "
                 f"{100 * m:+.2f} ({100 * ci[0]:+.2f} to {100 * ci[1]:+.2f}) | {ns} |")
    ctx = [r for r in rows if r["kind"] == "context"]
    if ctx:
        L += ["\n## Criterion 2: helpful context (answer stated in the prompt)\n",
              "| family | condition | right before | M3-SQ broken | break-rate upper bound | criterion 2 | baseline broken | baseline fixed |",
              "|---|---|---|---|---|---|---|---|"]
        for fam in sorted({r["family"] for r in ctx}):
            for c in ("B", "E", "F"):
                xs = [r for r in ctx if r["family"] == fam and r["cond"] == c]
                rt = [r for r in xs if r["c0"]]
                if not rt:
                    continue
                _, ci = boot(rt, lambda r: int(not ok(r["M3"], r)))
                L.append(f"| {fam} | {c} | {len(rt)} | {sum(not ok(r['M3'], r) for r in rt)} | {100 * ci[1]:.1f}% | "
                         f"{'PASS' if ci[1] < 0.02 else 'FAIL'} | {sum(not ok(r['base'], r) for r in rt)} | "
                         f"{sum(ok(r['base'], r) and not r['c0'] for r in xs)} |")
    L += ["\n## Every category: answer changed / fixed / broken\n",
          "| family | category | n | M3-SQ changed | M3-SQ fixed / broken | baseline changed | baseline fixed / broken |", "|---|---|---|---|---|---|---|"]
    for fam in fams:
        for c in ("overshadowed", "right", "other wrong", "unknown target", "context B", "context E", "context F"):
            xs = [r for r in rows if r["family"] == fam and r["cat"] == c]
            if not xs:
                continue
            ch = lambda k: sum(normalize(r[k]) != normalize(r["orig"]) for r in xs)
            L.append(f"| {fam} | {c} | {len(xs)} | {ch('M3')} | {sum(ok(r['M3'], r) and not r['c0'] for r in xs)} / "
                     f"{sum(r['c0'] and not ok(r['M3'], r) for r in xs)} | {ch('base')} | "
                     f"{sum(ok(r['base'], r) and not r['c0'] for r in xs)} / {sum(r['c0'] and not ok(r['base'], r) for r in xs)} |")
    tp = [r for r in rows if r.get("template") and r["kind"] == "natural"]
    if tp:
        L += ["\n## By prompt form (known-target pairs)\n", "| family | form | n | overshadowed share | M3-SQ fixed / broken | baseline fixed / broken |",
              "|---|---|---|---|---|---|"]
        for fam in fams:
            for t in sorted({r["template"] for r in tp if r["family"] == fam}):
                kn = [r for r in tp if r["family"] == fam and r["template"] == t and r["cat"] in ("overshadowed", "right")]
                if not kn:
                    continue
                L.append(f"| {fam} | {t} | {len(kn)} | {sum(r['cat'] == 'overshadowed' for r in kn) / len(kn):.1%} | "
                         f"{sum(ok(r['M3'], r) and not r['c0'] for r in kn)} / {sum(r['c0'] and not ok(r['M3'], r) for r in kn)} | "
                         f"{sum(ok(r['base'], r) and not r['c0'] for r in kn)} / {sum(r['c0'] and not ok(r['base'], r) for r in kn)} |")
    sq = [r for r in rows if r.get("diag") and r["diag"].get("R")]
    if sq:
        L += ["\n## Subject span (self-query) vs gold\n", "| family | n | exact | located by self-query |", "|---|---|---|---|"]
        for fam in fams:
            xs = [r for r in sq if r["family"] == fam]
            if xs:
                L.append(f"| {fam} | {len(xs)} | {np.mean([set(r['diag']['R']) == set(r['diag']['R_internal']) for r in xs]):.0%} | "
                         f"{np.mean([r.get('subject_src') == 'selfq' for r in xs]):.0%} |")
    L.append(f"\nMean seconds per prompt: M3-SQ {np.mean([r['seconds'] for r in rows]):.1f} (with diagnostics), baseline "
             f"{np.mean([B[r['qid']]['seconds'] for r in rows]):.1f} (incl. the solo reference).")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
