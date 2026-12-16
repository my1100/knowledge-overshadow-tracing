"""Dev only: per-token signals on overshadowed prompts whose internal subject seed is wrong (no overlap with gold)."""
import sys
import numpy as np
sys.path.insert(0, "posthoc"); sys.path.insert(0, ".")
from icp_dev import load, shares, user_region
rs = [r for r in load("out_internal/trace.jsonl") if r["gold"].get("R") and r["bind_q"] and r["group"] in ("overshadowed", "enriched")]
n = 0
for r in rs:
    reg = user_region(r); R = set(r["gold"]["R"]); P = set(r["gold"].get("P", []))
    bq = np.array(r["bind_q"])
    b = shares(bq[0:4].sum(0), reg); s = shares(np.array(r["s2"]), reg); sc = s - b
    seed = min(reg, key=lambda i: sc[i])
    if seed in R: continue
    n += 1
    if n > 8: continue
    print(f"\n{r['subj']!r} / partner {r['partner']!r}  seed={r['tokens'][seed]!r}")
    print("tok          | gold | bind0-15 | bind16-31 | bind32-63 | s2    | score | p_next | pred")
    late = shares(bq[4:8].sum(0), reg); lat2 = shares(bq[8:].sum(0), reg)
    for i in reg[-14:]:
        lab = "R" if i in R else "P" if i in P else ""
        print(f"{r['tokens'][i]!r:13}| {lab:4} | {b[i]:.3f}    | {late[i]:.3f}     | {lat2[i]:.3f}     | {s[i]:.3f} | {sc[i]:+.3f} | {r['p_next'][i] or 0:.2f}   | {r['pred'][i]:.2f}")
print(f"\nwrong-seed overshadowed prompts: {n}")
