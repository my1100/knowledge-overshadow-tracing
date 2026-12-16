"""Existing-record diagnostics for the idea review (9B dev, out_prot records; no new model runs).
Where do M3-SQ's misses come from (edit shape vs detection), and what do output probabilities say?"""
import glob, json, sys
from collections import Counter
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, normalize, read_jsonl
from gate_eval import ok, auroc
I = {x["qid"]: x for x in read_jsonl("out_opt/items_prot.jsonl")}
CAT = {json.loads(l)["qid"]: json.loads(l)["cat"] for l in open("out_opt/items_q9.jsonl")}
rows = []
for f in sorted(glob.glob("out_prot/results.jsonl.shard*")):
    for l in open(f):
        r = json.loads(l); it = I[r["qid"]]
        r["it"], r["c0"] = it, ok(r["orig"], it["aliases"])
        r["cat"] = CAT.get(r["qid"], "mixed")
        rows.append(r)
ov = [r for r in rows if r["cat"] == "overshadowed" and not r["c0"]]
def onp(r, t):
    p = normalize(r["it"].get("partner") or ""); s = normalize(t["span"])
    return bool(p) and bool(s) and (s in p or p in s)
c = Counter()
for r in ov:
    pt = [t for t in r["trials"] if onp(r, t)]
    fixed_g = ok(r["M3"], r["aliases"] if "aliases" in r and isinstance(r["aliases"], list) else r["it"]["aliases"])
    al = r["it"]["aliases"]
    if ok(r["M3"], al): c["1 fixed by M3-SQ"] += 1
    elif not pt: c["2 distractor not among the candidate spans"] += 1
    elif not any(t["changes"] for t in pt): c["3 hiding the distractor fully does not change the answer"] += 1
    elif not r["R_keeps"]: c["4 answer also changes when the subject is hidden (rule blocks edit)"] += 1
    elif r["stated"]: c["5 answer text is in the prompt (rule blocks edit)"] += 1
    elif any(t.get("r_ans") and ok(t["r_ans"], al) for t in pt) and normalize(r["M3"]) == normalize(r["orig"]): c["6 full removal fixes, graded edit too mild"] += 1
    elif any(t.get("r_ans") and ok(t["r_ans"], al) for t in pt): c["7 full removal fixes, graded edit lands elsewhere"] += 1
    elif normalize(r["M3"]) == normalize(r["orig"]): c["8 edit made or not, draft kept; removal also wrong"] += 1
    else: c["9 edited, lands on another wrong answer; removal also wrong"] += 1
print(f"# M3-SQ on the 9B's {len(ov)} overshadowed dev prompts: where the misses come from\n")
for k in sorted(c): print(f"- {k[2:]}: {c[k]}")
# among case 3: how strong is the push? llr of partner span
l3 = [max(t["llr"] for t in r["trials"] if onp(r, t)) for r in ov if [t for t in r["trials"] if onp(r, t)] and not any(t["changes"] for t in r["trials"] if onp(r, t)) and not ok(r["M3"], r["it"]["aliases"])]
print(f"\n- case 'hiding does not change the answer': LLR of the distractor span median {np.median(l3):.2f} (share > 0: {np.mean(np.array(l3) > 0):.0%})")
print("\n# Output probability of the draft's first token (p_star)\n")
G = {"overshadowed (draft wrong)": ov, "right draft (distractor present)": [r for r in rows if r["cat"] == "right" and r["c0"]],
     "implied, right draft": [r for r in rows if r["cat"] == "implied" and r["c0"]],
     "implied, wrong draft": [r for r in rows if r["cat"] == "implied" and not r["c0"]],
     "stated, right draft": [r for r in rows if r["cat"] in ("stated B", "stated E") and r["c0"]],
     "unknown target": [r for r in rows if r["cat"] == "unknown target"]}
for k, xs in G.items():
    p = np.array([r["p_star"] for r in xs])
    print(f"- {k}: n={len(xs)}, median {np.median(p):.2f}, 25th-75th {np.percentile(p, 25):.2f}-{np.percentile(p, 75):.2f}, share with p >= 0.9: {np.mean(p >= 0.9):.0%}, share with p < 0.5: {np.mean(p < 0.5):.0%}")
a, b = G["overshadowed (draft wrong)"], G["right draft (distractor present)"]
print(f"\n- AUROC, low p_star separates overshadowed from right drafts: {auroc([-r['p_star'] for r in a + b], [1] * len(a) + [0] * len(b)):.3f}")
b2 = G["implied, right draft"]
print(f"- AUROC, low p_star separates overshadowed from implied right drafts: {auroc([-r['p_star'] for r in a + b2], [1] * len(a) + [0] * len(b2)):.3f}")
fx = [r for r in ov if ok(r["M3"], r["it"]["aliases"])]; nf = [r for r in ov if not ok(r["M3"], r["it"]["aliases"])]
print(f"- overshadowed fixed by M3-SQ: median p_star {np.median([r['p_star'] for r in fx]):.2f}; not fixed: {np.median([r['p_star'] for r in nf]):.2f}")
print(f"- upper bound on sampling the right first token at T=1 on overshadowed drafts (1 - p_star): median {np.median([1 - r['p_star'] for r in ov]):.2f}")
