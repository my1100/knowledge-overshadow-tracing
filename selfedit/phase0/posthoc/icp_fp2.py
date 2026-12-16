"""dev only: decision variants on the M2 dev results (flags can only be removed, so outcomes are exact)"""
import glob, json, sys
sys.path.insert(0, ".")
from common import normalize, alias_match
rs = [json.loads(l) for f in sorted(glob.glob("out_icp_dev/results.jsonl.shard*")) for l in open(f)]
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
def stated(r):
    na = normalize(r["orig"]); u = normalize(r.get("user_text") or "")
    return na
V = {"M2 dev run": lambda r: r["flag"],
     "+ subject-independent (lpR >= lp*)": lambda r: r["flag"] and r["lpR"] >= r["lp_star"],
     "+ lpR >= lp* - log 2": lambda r: r["flag"] and r["lpR"] >= r["lp_star"] - 0.693}
G = [("overshadowed", ("overshadowed", "enriched")), ("right", ("right",)), ("coincidence", ("coincidence",)), ("B", ("B",)), ("E", ("E",))]
print("| decision | " + " | ".join(g for g, _ in G) + " |"); print("|---|" + "---|" * len(G))
for nm, f in V.items():
    cells = []
    for g, cs in G:
        xs = [r for r in rs if r["cond"] in cs]
        fl = [r for r in xs if f(r)]
        fx = sum(not ok(r["orig"], r) and ok(r["M2"], r) for r in fl)
        bk = sum(ok(r["orig"], r) and not ok(r["M2"], r) for r in fl)
        cells.append(f"{len(fl)} flagged, {fx} fixed / {bk} broken")
    print(f"| {nm} | " + " | ".join(cells) + " |")
