"""Dev only: revision-2 dev results with the 'stated' check computed as specified (the run joined decoded tokens
with spaces, so a multi-token name never matched). Correcting it can only unflag, so the corrected outcome
follows from the recorded fields: stated' = draft answer in the user text before the final '?', subject span removed."""
import glob, json, sys
sys.path.insert(0, ".")
from common import normalize, alias_match
from p9_icp import build_items
it = {x["qid"]: x for x in build_items() if x["set"] == "dev"}
rs = [json.loads(l) for f in sorted(glob.glob("out_icp_dev/results.jsonl.shard*")) for l in open(f)]
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
def stated(r):
    u = it[r["qid"]]["user"]; u = u[:u.rindex("?")]
    s = r["subject_span"].strip()
    if s:
        u = u.replace(s, " | ")
    na = normalize(r["orig"])
    return bool(na) and f" {na} " in f" {normalize(u)} "
G = [("overshadowed", ("overshadowed", "enriched")), ("right", ("right",)), ("coincidence", ("coincidence",)), ("B", ("B",)), ("E", ("E",))]
print("| group | n | stated (run) | stated (as specified) | flagged | fixed / broken | oracle flagged | oracle fixed / broken |")
print("|---|---|---|---|---|---|---|---|")
for g, cs in G:
    xs = [r for r in rs if r["cond"] in cs]
    st = {r["qid"]: stated(r) for r in xs}
    fl = [r for r in xs if r["flag"] and not st[r["qid"]]]
    fx = sum(not ok(r["orig"], r) and ok(r["M2"], r) for r in fl); br = sum(ok(r["orig"], r) and not ok(r["M2"], r) for r in fl)
    oc = [r for r in xs if r.get("oracle") and r["oracle"]["flag"] and not st[r["qid"]]]
    ofx = sum(not ok(r["orig"], r) and ok(r["oracle"]["answer"], r) for r in oc); obr = sum(ok(r["orig"], r) and not ok(r["oracle"]["answer"], r) for r in oc)
    print(f"| {g} | {len(xs)} | {sum(r['stated'] for r in xs)} | {sum(st.values())} | {len(fl)} | {fx} / {br} | "
          f"{len(oc) if any(r.get('oracle') for r in xs) else '–'} | {f'{ofx} / {obr}' if any(r.get('oracle') for r in xs) else '–'} |")
    for r in fl:
        if ok(r["orig"], r) and not ok(r["M2"], r):
            print(f"  still broken [{g}]: {it[r['qid']]['user'][:100]!r} draft={r['orig'][:25]!r} -> {r['M2'][:25]!r} S={r['S']!r}")
