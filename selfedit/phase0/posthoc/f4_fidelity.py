"""F4 edit fidelity on reserved part 3 (hard_test): P-gf vs P-del, by family; mixed-right floor. Pre-registered add-on."""
import sys, json, glob
from collections import defaultdict
import numpy as np
sys.path.insert(0, ".")
import guard_eval as GE, licmask_eval as E
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "hard_test"
R = GE.load("out_eqset_h3/selected.jsonl", "out_guard_h3", SPLIT)
PR = {}
for f in glob.glob("out_pgate_h3/records.jsonl.shard*"):
    for l in open(f):
        x = json.loads(l); PR[x["qid"]] = x
nm = GE.normalize
print(f"# F4 edit fidelity ({SPLIT}; prompts {len(R)})\n")
print("| family | prompts edited | P-gf = P-del | P-del right | P-gf right |\n|---|---|---|---|---|")
by = defaultdict(list)
for r in R:
    pg = PR.get(r["qid"])
    if not pg or not pg.get("p_unl"):
        continue
    a, b = pg["dec"]["p_gf"], pg["dec"]["p_del"]
    al = r["it"]["aliases"]
    t = (nm(a) == nm(b), E.ok(b, al), E.ok(a, al))
    by[r["fam"]].append(t); by["all"].append(t)
for k in sorted(by, key=lambda k: (k == "all", k)):
    v = np.array(by[k]); print(f"| {k} | {len(v)} | {v[:,0].mean():.3f} | {v[:,1].mean():.3f} | {v[:,2].mean():.3f} |")
mr = [r for r in R if r["cat"] == "mixed right" and r["qid"] in PR]
fl = [r for r in mr if not E.ok(PR[r["qid"]]["dec"]["p_del"], r["it"]["aliases"])]
print(f"\n- mixed right drafts: {len(mr)}; wrong on P-del's (clean) prompt: {len(fl)} ({100*len(fl)/len(mr):.1f}%)")
