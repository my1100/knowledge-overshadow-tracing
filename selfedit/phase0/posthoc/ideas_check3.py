"""Existing records (9B dev, out_prot): does the edited model's output confidence tell good edits from bad ones?"""
import glob, json, sys
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import read_jsonl
from gate_eval import ok, auroc
I = {x["qid"]: x for x in read_jsonl("out_opt/items_prot.jsonl")}
CAT = {json.loads(l)["qid"]: json.loads(l)["cat"] for l in open("out_opt/items_q9.jsonl")}
ed = []
for f in sorted(glob.glob("out_prot/results.jsonl.shard*")):
    for l in open(f):
        r = json.loads(l)
        if not r.get("edited") or not r.get("graded_first"): continue
        al = I[r["qid"]]["aliases"]
        r["c0"], r["c1"], r["cat"] = ok(r["orig"], al), ok(r["M3"], al), CAT.get(r["qid"], "mixed")
        r["pe"] = r["graded_first"]["p"]; ed.append(r)
fix = [r for r in ed if not r["c0"] and r["c1"]]
brk = [r for r in ed if r["c0"] and not r["c1"]]
oth = [r for r in ed if not r["c0"] and not r["c1"]]
q = lambda xs, k: f"median {np.median([k(r) for r in xs]):.2f} (25th-75th {np.percentile([k(r) for r in xs], 25):.2f}-{np.percentile([k(r) for r in xs], 75):.2f})"
print(f"edited prompts: {len(ed)}; fixes {len(fix)}, breaks {len(brk)} ({sum(r['cat'] == 'implied' for r in brk)} implied), wrong->wrong {len(oth)}")
for lab, xs in (("fixes", fix), ("breaks", brk), ("wrong->wrong", oth)):
    print(f"- {lab}: draft p {q(xs, lambda r: r['p_star'])}; edited p {q(xs, lambda r: r['pe'])}; edited minus draft {q(xs, lambda r: r['pe'] - r['p_star'])}")
for lab, k in (("edited p", lambda r: r["pe"]), ("edited minus draft p", lambda r: r["pe"] - r["p_star"]), ("draft p (low)", lambda r: -r["p_star"])):
    print(f"- AUROC fixes vs breaks, {lab}: {auroc([k(r) for r in fix + brk], [1] * len(fix) + [0] * len(brk)):.3f}; "
          f"fixes vs all bad edits: {auroc([k(r) for r in fix + brk + oth], [1] * len(fix) + [0] * (len(brk) + len(oth))):.3f}")
for t in (0.0, 0.1, 0.2):
    k = lambda r: r["pe"] - r["p_star"] >= t
    print(f"- keep edit only if edited p - draft p >= {t}: fixes kept {sum(map(k, fix))}/{len(fix)}, breaks kept {sum(map(k, brk))}/{len(brk)}, wrong->wrong kept {sum(map(k, oth))}/{len(oth)}")
