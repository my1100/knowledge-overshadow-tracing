"""Exploratory (not pre-registered), after the pilot verdict: answer-prior baseline. For each scored row, prior = share of
other pilot rows of the same relation (gold not D's answer) whose draft gives D's answer. Expected borrows = sum of priors."""
import sys, glob, json
from collections import defaultdict
import numpy as np
sys.path.insert(0, ".")
from common import alias_match
rd = lambda p: [json.loads(l) for l in open(p)]
I = {x["qid"]: x for x in rd("out_d3pilot/items.jsonl")}
rows = [{**I[x["qid"]], **x} for f in sorted(glob.glob("out_d3pilot/records.jsonl.shard*")) for x in rd(f)]
for r in rows:
    r["right"] = alias_match(r["draft"], r["aliases"])
    r["borrow"] = alias_match(r["draft"], r["dom_aliases"]) and not r["right"]
    r["known_v"] = r["p_ver_gold"] > 0.5
    r["known_D"] = r.get("dom_screened_known") or alias_match(r.get("dom_draft") or "", r["dom_aliases"])
byrel = defaultdict(list)
for r in rows: byrel[r["rel"]].append(r)
sc = [r for r in rows if r["known_D"]]
print("| set | subset | n | borrowed | expected from answer prior | ratio |\n|---|---|---|---|---|---|")
for s in ("A", "B", "A+B"):
    for sub, f in (("all", lambda r: True), ("known_v", lambda r: r["known_v"])):
        rr = [r for r in sc if (s == "A+B" or r["set"] == s) and f(r)]
        exp = 0.0
        for r in rr:
            oth = [o for o in byrel[r["rel"]] if o["qid"] != r["qid"] and not alias_match(o["gold"], r["dom_aliases"])]
            exp += np.mean([alias_match(o["draft"], r["dom_aliases"]) for o in oth]) if oth else 0
        nb = sum(r["borrow"] for r in rr)
        print(f"| {s} | {sub} | {len(rr)} | {nb} | {exp:.1f} | {nb/exp if exp else float('nan'):.1f} |")
