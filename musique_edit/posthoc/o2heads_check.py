"""Check of out_o2heads: plain != baseline items and their effect on fixed / broken; paired all vs 64 heads."""
import glob, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import m9_olmo_o2heads as M9
import m0_baseline as m0
import m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(M9.OUT, "records.part*.jsonl"))) for l in open(f)]
def right(it, a):
    return it["base_right"] if m0.norm(a) == m0.norm(it["g"]["final"]) else bool(m0.correct(a, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0])
diff = [r for r in recs if not r["plain"]["same_as_baseline"]]
print(f"plain != baseline: {len(diff)}; right items among them {sum(items[r['id']]['base_right'] for r in diff)}; "
      f"of those, plain now wrong {sum(items[r['id']]['base_right'] and not right(items[r['id']], r['plain']['answer']) for r in diff)}; "
      f"wrong items whose plain is now right {sum((not items[r['id']]['base_right']) and right(items[r['id']], r['plain']['answer']) for r in diff)}")
keep = [r for r in recs if r["plain"]["same_as_baseline"]]
print("| arm | fixed | broken | net (all 254) | fixed | broken | net (excl. plain-differs) |\n|---|---|---|---|---|---|---|")
for a in M9.ARMS:
    def cnt(rs):
        fx = sum(right(items[r["id"]], r["arms"][a]["answer"]) for r in rs if not items[r["id"]]["base_right"])
        br = sum(not right(items[r["id"]], r["arms"][a]["answer"]) for r in rs if items[r["id"]]["base_right"])
        return fx, br, fx - br
    x, y = cnt(recs), cnt(keep)
    print(f"| {a} | {x[0]} | {x[1]} | {x[2]:+d} | {y[0]} | {y[1]} | {y[2]:+d} |")
for lam in ("0.3", "1"):
    A, B = f"o2 l{lam} | all heads", f"o2 l{lam} | 64 heads"
    W = [r for r in recs if not items[r["id"]]["base_right"]]
    R = [r for r in recs if items[r["id"]]["base_right"]]
    fa = {r["id"] for r in W if right(items[r["id"]], r["arms"][A]["answer"])}
    fb = {r["id"] for r in W if right(items[r["id"]], r["arms"][B]["answer"])}
    ba = {r["id"] for r in R if not right(items[r["id"]], r["arms"][A]["answer"])}
    bb = {r["id"] for r in R if not right(items[r["id"]], r["arms"][B]["answer"])}
    print(f"λ {lam}: fixes all {len(fa)} / 64 {len(fb)} / both {len(fa & fb)}; breaks all {len(ba)} / 64 {len(bb)} / both {len(ba & bb)} / only 64 {len(bb - ba)}")
