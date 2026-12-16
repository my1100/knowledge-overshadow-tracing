import glob, json, sys, re
sys.path.insert(0, ".")
from common import normalize, alias_match
from p9_icp import build_items
user = {x["qid"]: x["user"] for x in build_items() if x["set"] == "dev"}
rs = [json.loads(l) for f in sorted(glob.glob("out_icp_dev/results.jsonl.shard*")) for l in open(f)]
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
def stated(r):
    na = normalize(r["orig"])
    u = user[r["qid"]].replace(r["subj"], " ")
    return bool(na) and f" {na} " in f" {normalize(u)} "
V = {"subject-independent": lambda r: r["flag"] and r["lpR"] >= r["lp_star"],
     "subject-independent + not stated": lambda r: r["flag"] and r["lpR"] >= r["lp_star"] and not stated(r)}
G = [("overshadowed", ("overshadowed", "enriched")), ("right", ("right",)), ("coincidence", ("coincidence",)), ("B", ("B",)), ("E", ("E",))]
print("draft answer stated in the prompt (outside the subject):", {g: f"{sum(stated(r) for r in rs if r['cond'] in cs)}/{sum(r['cond'] in cs for r in rs)}" for g, cs in G})
print("| decision | " + " | ".join(g for g, _ in G) + " |"); print("|---|" + "---|" * len(G))
for nm, f in V.items():
    cells = []
    for g, cs in G:
        xs = [r for r in rs if r["cond"] in cs]; fl = [r for r in xs if f(r)]
        cells.append(f"{len(fl)} flagged, {sum(not ok(r['orig'], r) and ok(r['M2'], r) for r in fl)} fixed / {sum(ok(r['orig'], r) and not ok(r['M2'], r) for r in fl)} broken")
    print(f"| {nm} | " + " | ".join(cells) + " |")
for r in rs:
    if r["cond"] in ("right", "B", "E", "coincidence") and V["subject-independent + not stated"](r) and ok(r["orig"], r) and not ok(r["M2"], r):
        print(f"  [{r['cond']}] subj={r['subj'][:30]!r} R^={r['subject_span'][:30]!r} S={r['S'][:40]!r} lpR={r['lpR']:.2f} lp*={r['lp_star']:.2f} {r['orig'][:20]!r}->{r['M2'][:20]!r}")
