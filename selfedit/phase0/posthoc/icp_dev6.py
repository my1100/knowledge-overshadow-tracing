import sys
from collections import Counter
import numpy as np
sys.path.insert(0, "posthoc"); sys.path.insert(0, ".")
from icp_dev5 import rs, grp, sim, user_region, shares
kinds = Counter(); ex = []
for r in rs:
    if grp(r) not in ("right", "overshadowed"): continue
    R, cands, q = sim(r, True, True, "span-mean", False)
    Rg = set(r["gold"]["R"])
    if Rg <= R: kinds["full"] += 1; continue
    reg = user_region(r)
    b = shares(np.array(r["bind_q"])[0:4].sum(0), reg); s = shares(np.array(r["s2"]), reg)
    seed = min(reg, key=lambda i: s[i] - b[i])
    if not (R & Rg): k = "seed missed subject"
    else:
        # does R cover the occurrence that contains the seed?
        occ = [t for t in Rg if abs(t - seed) < 12]
        k = "partial occurrence" if not set(occ) <= R else "other occurrence missed"
    kinds[k] += 1
    if len(ex) < 25 and k != "full": ex.append((k, r["subj"], "".join(r["tokens"][i] for i in sorted(R)), "|".join(r["tokens"][i] for i in sorted(Rg)),
                                               r["tokens"][seed], [round(r["p_next"][t] or 0, 2) for t in sorted(Rg)][:6], [round(r["pred"][t], 2) for t in sorted(Rg)][:6],
                                               round(float(np.median([r["pred"][t] for t in reg[1:]])), 2)))
print(kinds)
for e in ex: print(e)
