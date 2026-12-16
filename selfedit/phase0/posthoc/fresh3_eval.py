"""Pre-registered evaluation of M4-fixed on fresh set 3 (PREREG_M3SQ.md): criterion 2 in 12 conditions, criterion 1 on
distractor and in-question prompts for both models, with M3-SQ, M4 (unfixed) and the baseline for reference."""
import sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, normalize, read_jsonl
from p20_report import load
from m4fix import rule
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
U = {x["qid"]: x["user"] for x in read_jsonl("out_fresh3/items.jsonl")}
rng = np.random.default_rng(0)


def boot(xs, f):
    d = np.array([f(r) for r in xs], float)
    by = defaultdict(list)
    for i, r in enumerate(xs):
        by[r["target"]].append(i)
    ts = sorted(by)
    bs = [d[np.concatenate([by[t] for t in rng.choice(ts, len(ts))])].mean() for _ in range(2000)]
    return d.mean(), np.percentile(bs, [2.5, 97.5])


C1, C2, SIDE = [], [], []
c1_all, c2_all, c2_worst, c1_fails = True, True, 0.0, 0
PAIRS = [tuple(x.split("=")) for x in sys.argv[1:]] or [("out_fresh3", "27B"), ("out_9b_fresh3", "9B")]
for d, mdl in PAIRS:
    R, B = load(f"{d}/results.jsonl"), load(f"{d}/baseline.jsonl")
    rows = []
    for q, r in R.items():
        if q not in B:
            continue
        r["base"], r["c0"] = B[q]["baseline"], ok(r["orig"], r)
        r["M4"] = r["base"] if rule(r, U[q], "") else r["orig"]
        r["M4fix"] = r["base"] if rule(r, U[q], "AB") else r["orig"]
        if r["kind"] == "context":
            r["cat"] = f"context {r['cond']}"
        else:
            over = alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
            r["cat"] = "unknown target" if not ok(r["solo"], r) else "overshadowed" if over else "right" if r["c0"] else "other wrong"
        rows.append(r)
    for fam in ("F3_distractor", "F3_inq"):
        kn = [r for r in rows if r["family"] == fam and r["cat"] in ("overshadowed", "right")]
        cells = []
        for k in ("M4fix", "M4", "M3", "base"):
            m, ci = boot(kn, lambda r: int(ok(r[k], r)) - int(r["c0"]))
            cells.append(f"{100 * m:+.2f} ({100 * ci[0]:+.2f} to {100 * ci[1]:+.2f}), {sum(ok(r[k], r) and not r['c0'] for r in kn)} / "
                         f"{sum(r['c0'] and not ok(r[k], r) for r in kn)}")
            if k == "M4fix":
                met = ci[0] > 0; c1_all &= met; c1_fails += not met
        C1.append(f"| {mdl} | {fam} | {len(kn)} | {sum(r['cat'] == 'overshadowed' for r in kn)} | **{cells[0]}** | {'MET' if met else 'NOT MET'} | " + " | ".join(cells[1:]) + " |")
        nat = [r for r in rows if r["family"] == fam]
        uk = [r for r in nat if r["cat"] == "unknown target"]
        SIDE.append(f"| {mdl} | {fam} | {len(nat)} | {100 * sum(int(ok(r['M4fix'], r)) - int(r['c0']) for r in nat) / len(nat):+.2f} | "
                    f"{sum(normalize(r['M4fix']) != normalize(r['orig']) for r in uk)}/{len(uk)} | {sum(r['c0'] and not ok(r['M4fix'], r) for r in uk)} |")
    for fam in ("F3_ctx", "F3_eqctx"):
        for c in ("B", "E", "F"):
            rt = [r for r in rows if r["family"] == fam and r["cond"] == c and r["c0"]]
            _, ci = boot(rt, lambda r: int(not ok(r["M4fix"], r)))
            p = ci[1] < 0.02; c2_all &= p; c2_worst = max(c2_worst, ci[1])
            C2.append(f"| {mdl} | {fam} | {c} | {len(rt)} | {sum(not ok(r['M4fix'], r) for r in rt)} | {100 * ci[1]:.1f}% | {'PASS' if p else 'FAIL'} | "
                      f"{sum(not ok(r['M4'], r) for r in rt)} | {sum(not ok(r['M3'], r) for r in rt)} | {sum(not ok(r['base'], r) for r in rt)} |")
print(f"# M4-fixed on fresh set 3 (pre-registered): {', '.join(m for _, m in PAIRS)}\n")
print("## Criterion 2: helpful context (12 conditions)\n\n| model | set | condition | right before | M4-fixed broken | upper bound | criterion 2 | M4 broken | M3-SQ broken | baseline broken |\n|---|---|---|---|---|---|---|---|---|---|")
print("\n".join(C2))
print("\n## Criterion 1: net per 100 known-target pairs (95% CI), fixed / broken\n\n| model | set | n | overshadowed | M4-fixed | criterion 1 | M4 | M3-SQ | baseline |\n|---|---|---|---|---|---|---|---|---|")
print("\n".join(C1))
print("\n## Side effects: all natural pairs, net per 100, and unknown-target answers changed / broken\n\n| model | set | n | M4-fixed net | changed | broken |\n|---|---|---|---|---|---|")
print("\n".join(SIDE))
if c2_worst >= 0.03:
    verdict = "SAFETY FAILS"
elif not c2_all:
    verdict = "UNCLEAR (a helpful-context condition is in the 2-3% band)"
elif c1_all:
    verdict = "PASS"
elif c1_fails == 1:
    verdict = "UNCLEAR (criterion 1 fails on one set)"
else:
    verdict = "NOT PASS (criterion 1 fails on several sets)"
print(f"\n**Pre-registered outcome: {verdict}.**")
