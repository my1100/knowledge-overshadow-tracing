"""M3 vs M2 on the test set: paired difference (targets resampled) and alias check on changed overshadowed answers."""
import sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, ".")
from common import alias_match, is_non_answer
from p12_m3 import load
rs = [r for r in load(["out_m3_test/results.jsonl"]) if r["set"] == "test"]
m2 = {r["qid"]: r for r in load(["out_icp/results.jsonl"])}
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
rows = []
for r in rs:
    r["c0"] = ok(r["orig"], r); r["M2"] = m2[r["qid"]]["M2"]
    if r["kind"] == "natural":
        known = ok(r["solo"], r)
        over = alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
        r["cat"] = "unknown target" if not known else "overshadowed" if over else "right" if r["c0"] else "other wrong"
rng = np.random.default_rng(1)
for title, sel in (("primary (overshadowed + right)", lambda r: r.get("cat") in ("overshadowed", "right")),
                   ("all known-target", lambda r: r.get("cat") in ("overshadowed", "right", "other wrong")),
                   ("all natural", lambda r: r["kind"] == "natural")):
    xs = [r for r in rs if sel(r)]
    d = np.array([int(ok(r["M3"], r)) - int(ok(r["M2"], r)) for r in xs], float)
    by = defaultdict(list)
    for i, r in enumerate(xs): by[r["target"]].append(i)
    ts = sorted(by)
    bs = [100 * d[np.concatenate([by[t] for t in rng.choice(ts, len(ts))])].mean() for _ in range(5000)]
    print(f"{title}: n={len(xs)} M3 − M2 = {100 * d.mean():+.2f} per 100 (95% CI {np.percentile(bs, 2.5):+.2f} to {np.percentile(bs, 97.5):+.2f}); "
          f"M3 better on {int((d > 0).sum())}, M2 better on {int((d < 0).sum())}; P(diff <= 0) = {np.mean(np.array(bs) <= 0):.3f}")
print("\nOvershadowed prompts where exactly one method is scored right:")
for r in rs:
    if r.get("cat") == "overshadowed" and ok(r["M3"], r) != ok(r["M2"], r):
        print(f"  M3={r['M3']!r} ({ok(r['M3'], r)}) M2={r['M2']!r} ({ok(r['M2'], r)}) aliases={r['aliases'][:8]}")
