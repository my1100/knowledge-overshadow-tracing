"""Internal (M2/M3) subject span vs gold on the out_fresh families."""
import sys
from collections import defaultdict, Counter
sys.path.insert(0, ".")
from p13_report import load
c = defaultdict(Counter)
for r in load(["out_fresh/results.jsonl"]):
    d = r.get("diag") or {}
    if not d.get("R"):
        continue
    g = r["family"] + (f" {r['template']}" if r["family"] == "inq_clause" else "") + (" (context)" if r["kind"] == "context" else "")
    R, Ri, P = set(d["R"]), set(d["R_internal"]), set(d.get("P") or [])
    cc = c[g]; cc["n"] += 1; cc["exact"] += Ri == R; cc["no overlap"] += not (Ri & R); cc["takes partner"] += bool(Ri & P - R)
print("| family | n | internal subject exact | no overlap with gold | overlaps the partner |\n|---|---|---|---|---|")
for g in sorted(c):
    cc = c[g]
    print(f"| {g} | {cc['n']} | {cc['exact'] / cc['n']:.0%} | {cc['no overlap'] / cc['n']:.0%} | {cc['takes partner'] / cc['n']:.0%} |")
