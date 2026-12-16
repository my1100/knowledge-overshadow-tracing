"""part 4: which '?'-read band seeds the subject; dev traces only (bind_q is stored in 4-layer bins)"""
import sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "posthoc")
from icp_dev import load, user_region, shares
rs = [r for r in load("out_internal/trace.jsonl") if r["gold"].get("R") and r["bind_q"]]
grp = lambda r: ("overshadowed" if r["group"] in ("overshadowed", "enriched") else r["group"]) if r["src"] == "prov" else "context " + r["group"]
G = ["overshadowed", "right", "coincidence", "context A", "context B", "context D", "context E"]
OPTS = {f"layers {4*a}-{4*b-1}": (a, b) for a, b in [(0, 4), (0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (0, 3), (1, 4), (4, 8), (8, 16), (0, 8), (0, 16)]}
print("| '?' reads used for the seed | " + " | ".join(G) + " |"); print("|---|" + "---|" * len(G))
for nm, (a, b) in OPTS.items():
    h = defaultdict(list)
    for r in rs:
        reg = user_region(r); v = np.array(r["bind_q"])[a:b].sum(0)
        h[grp(r)].append(max(reg, key=lambda i: v[i]) in set(r["gold"]["R"]))
    print(f"| {nm} | " + " | ".join(f"{np.mean(h[g]):.0%}" for g in G) + " |")
h = defaultdict(list)
for r in rs:
    reg = user_region(r); b = shares(np.array(r["bind_q"])[0:4].sum(0), reg); s = shares(np.array(r["s2"]), reg)
    h[grp(r)].append(max(reg, key=lambda i: b[i] - s[i]) in set(r["gold"]["R"]))
print("| layers 0-15, '?' share − s2 share | " + " | ".join(f"{np.mean(h[g]):.0%}" for g in G) + " |")
