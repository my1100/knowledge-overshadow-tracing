"""Why do fixed test prompts show a low gold first-token rank after the edit? Print answers and best-alias scores."""
import json, sys
sys.path.insert(0, ".")
from p9_lp import load
from common import alias_match
rs = {r["qid"]: r for r in load(["out_icp/results.jsonl"])}
lp = {x["qid"]: x for x in load(["out_icp/lp.jsonl"])}
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
n = 0
for q, x in lp.items():
    r = rs[q]
    if not ok(r["orig"], r) and ok(r["M2"], r) and alias_match(r["orig"], r["p_aliases"]):
        a, v = max(x["gold"].items(), key=lambda kv: kv[1]["edit"]["seq"])
        print(f"{r['kind']:8s} draft={r['orig'][:45]!r} M2={r['M2'][:50]!r} best alias={a!r} "
              f"rank {v['orig']['rank']}->{v['edit']['rank']} seq {v['orig']['seq']:.2f}->{v['edit']['seq']:.2f}")
        n += 1
print(n)
