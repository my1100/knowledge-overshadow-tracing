"""M4 (PREREG_M3SQ.md) scored on the confirmation/generality runs: criterion 1 per family, criterion 2 on B/E/F, side effects."""
import sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, ".")
from common import alias_match, is_non_answer, normalize
from p20_report import load
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
rng = np.random.default_rng(0)


def boot(xs, f):
    d = np.array([f(r) for r in xs], float)
    by = defaultdict(list)
    for i, r in enumerate(xs):
        by[r["target"]].append(i)
    ts = sorted(by)
    bs = [d[np.concatenate([by[t] for t in rng.choice(ts, len(ts))])].mean() for _ in range(2000)]
    return d.mean(), np.percentile(bs, [2.5, 97.5])


print("# M4 (internal decision + text rewrite) on the pre-registered sets\n")
print("## Criterion 1: net per 100 known-target pairs (95% CI), fixed / broken\n")
print("| model | set | n | M4 | criterion 1 | M3-SQ | baseline | M4 − M3-SQ (95% CI) |\n|---|---|---|---|---|---|---|---|")
C2, SIDE = [], []
for d, mdl in (("out_confirm2", "27B"), ("out_gen", "27B"), ("out_9b_confirm2", "9B"), ("out_9b_gen", "9B")):
    R, B = load(f"{d}/results.jsonl"), load(f"{d}/baseline.jsonl")
    rows = []
    for q, r in R.items():
        if q not in B:
            continue
        r["base"] = B[q]["baseline"]; r["c0"] = ok(r["orig"], r)
        r["M4"] = r["base"] if (r["R_keeps"] and not r["stated"]) else r["orig"]
        if r["kind"] == "context":
            r["cat"] = f"context {r['cond']}"
        else:
            over = alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
            r["cat"] = "unknown target" if not ok(r["solo"], r) else "overshadowed" if over else "right" if r["c0"] else "other wrong"
        rows.append(r)
    for fam in sorted({r["family"] for r in rows}):
        kn = [r for r in rows if r["family"] == fam and r["cat"] in ("overshadowed", "right")]
        cell = {}
        for k in ("M4", "M3", "base"):
            m, ci = boot(kn, lambda r: int(ok(r[k], r)) - int(r["c0"]))
            cell[k] = (f"{100 * m:+.2f} ({100 * ci[0]:+.2f} to {100 * ci[1]:+.2f}), {sum(ok(r[k], r) and not r['c0'] for r in kn)} / "
                       f"{sum(r['c0'] and not ok(r[k], r) for r in kn)}", ci[0] > 0)
        m, ci = boot(kn, lambda r: int(ok(r["M4"], r)) - int(ok(r["M3"], r)))
        print(f"| {mdl} | {fam} | {len(kn)} | **{cell['M4'][0]}** | {'MET' if cell['M4'][1] else 'NOT MET'} | {cell['M3'][0]} | {cell['base'][0]} | "
              f"{100 * m:+.2f} ({100 * ci[0]:+.2f} to {100 * ci[1]:+.2f}) |")
        nat = [r for r in rows if r["family"] == fam and r["kind"] == "natural"]
        uk = [r for r in nat if r["cat"] == "unknown target"]
        f = lambda xs, k: 100 * sum(int(ok(r[k], r)) - int(r["c0"]) for r in xs) / max(1, len(xs))
        SIDE.append(f"| {mdl} | {fam} | {len(nat)} | {f(nat, 'M4'):+.2f} | {f(nat, 'M3'):+.2f} | {f(nat, 'base'):+.2f} | "
                    f"{sum(normalize(r['M4']) != normalize(r['orig']) for r in uk)}/{len(uk)} | {sum(r['c0'] and not ok(r['M4'], r) for r in uk)} |")
    for fam in sorted({r["family"] for r in rows if r["kind"] == "context"}):
        for c in ("B", "E", "F"):
            rt = [r for r in rows if r["family"] == fam and r["cat"] == f"context {c}" and r["c0"]]
            if rt:
                _, ci = boot(rt, lambda r: int(not ok(r["M4"], r)))
                C2.append(f"| {mdl} | {fam} | {c} | {len(rt)} | {sum(not ok(r['M4'], r) for r in rt)} | {100 * ci[1]:.1f}% | "
                          f"{'PASS' if ci[1] < 0.02 else 'FAIL'} | {sum(not ok(r['base'], r) for r in rt)} |")
print("\n## Criterion 2: helpful context\n\n| model | set | condition | right before | M4 broken | break-rate upper bound | criterion 2 | baseline broken |\n|---|---|---|---|---|---|---|---|")
print("\n".join(C2))
print("\n## All natural pairs (no known-target filter): net per 100, and edits on unknown-answer prompts\n")
print("| model | set | n | M4 | M3-SQ | baseline | M4 changed answer on unknown-target prompts | M4 broke there |\n|---|---|---|---|---|---|---|---|")
print("\n".join(SIDE))
