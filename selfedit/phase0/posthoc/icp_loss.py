import glob, json, sys
from collections import Counter
sys.path.insert(0, ".")
from common import alias_match
rs = {}
for f in sorted(glob.glob("out_icp_dev/results.jsonl.shard*")):
    for l in open(f):
        r = json.loads(l); rs.setdefault(r["qid"], r)
ov = [r for r in rs.values() if r["cond"] in ("overshadowed", "enriched")]
print("overshadowed dev", len(ov))
c = Counter(); o = Counter()
for r in ov:
    el = [x for x in r["trials"] if not x["copy"] and x["changes"]]
    pos = [x for x in r["trials"] if x["llr"] > 0]
    inP = any(r["diag"]["S_in_P"])
    if r["flag"]:
        ok = alias_match(r["M2"], r["aliases"]); c["flag:" + ("fixed" if ok else "not fixed")] += 1
    elif r["stated"]: c["veto stated"] += 1
    elif not r["indep"]: c["veto indep (subject removal lowers lp*)"] += 1
    elif not pos: c["no candidate with LLR>0"] += 1
    elif not [x for x in pos if x["changes"]]: c["LLR>0 but removal keeps top token"] += 1
    elif not [x for x in pos if x["changes"] and not x["copy"]]: c["only copy candidates"] += 1
    else: c["other"] += 1
    c["partner in candidates"] += inP
    oc = r.get("oracle")
    if oc:
        if oc["flag"]:
            o["oracle flag:" + ("fixed" if alias_match(oc["answer"], r["aliases"]) else "not fixed")] += 1
        elif r["stated"]: o["veto stated"] += 1
        elif oc["lpR"] < r["lp_star"]: o["veto indep"] += 1
        elif oc["llr"] <= 0: o["LLR<=0"] += 1
        else: o["LLR>0 but removal keeps top token"] += 1
        if not oc["flag"] and not r["stated"]:
            o["  (of unflagged: indep fails)"] += oc["lpR"] < r["lp_star"]
            o["  (of unflagged: llr<=0)"] += oc["llr"] <= 0
for k, v in sorted(c.items()): print("internal |", k, v)
for k, v in sorted(o.items()): print("oracle   |", k, v)
import numpy as np
print("recomputes mean", np.mean([r["recomputes"] for r in rs.values()]), "seconds mean", np.mean([r["seconds"] for r in rs.values()]))
