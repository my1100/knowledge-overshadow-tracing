"""Strength run: suppress only vs suppress + amplify, split by whether the prompt has a suppressed clause."""
import glob, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import m0_baseline as m0
import m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
R = [json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, "out_strength/records.part*.jsonl"))) for l in open(f)]
def st(it, a):
    if m0.norm(a) == m0.norm(it["g"]["final"]):
        return "unchanged"
    return "fixed" if m0.correct(a, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0] else "changed"
hasO = [r for r in R if any(d == "down" for d, _ in r["sel"].values())]
onlyE = [r for r in R if r["sel"] and not any(d == "down" for d, _ in r["sel"].values())]
for h in ("64", "all"):
    for name, rs in (("prompts with a suppressed clause", hasO), ("prompts with only amplified clauses", onlyE)):
        for s in ("exp, suppress only", "exp + power", "exp + exp"):
            c = [st(items[r["id"]], r["arms"][f"outlier | {h} heads | {s}"]["answer"]) for r in rs]
            print(f"{h} heads | {name} ({len(rs)}) | {s}: fixed {c.count('fixed')}, changed still wrong {c.count('changed')}, unchanged {c.count('unchanged')}")
    a = {r["id"] for r in hasO if st(items[r["id"]], r["arms"][f"outlier | {h} heads | exp, suppress only"]["answer"]) == "fixed"}
    b = {r["id"] for r in hasO if st(items[r["id"]], r["arms"][f"outlier | {h} heads | exp + power"]["answer"]) == "fixed"}
    print(f"{h} heads, prompts with a suppressed clause: suppress-only fixes {len(a)}, + amplify {len(b)}, kept {len(a & b)}, lost {len(a - b)}, new {len(b - a)}")
