"""Post hoc (after the pre-registered result): OLMo re-pointing arms split by the dataset check's clear-knowledge vs weak.
  python posthoc/repoint_olmo_strat.py >> out_repoint_olmo32/report.md
"""
import csv, json, sys
from collections import Counter
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
exec(open("posthoc/repoint_olmo_eval.py").read().split("\nP = print\n")[0])
POPQA = "../.hf_cache/hub/datasets--akariasai--PopQA/snapshots/098765c79ea10a2cb19c828324e33281b8336ec0/test.tsv"
PQ, ANS = {}, {}
with open(POPQA) as f:
    for row in csv.DictReader(f, delimiter="\t"):
        PQ[row["id"]] = row; ANS.setdefault(row["prop"], Counter())[row["obj"]] += 1
TOP3 = {p: [a for a, _ in c.most_common(3)] for p, c in ANS.items()}
BP = {x["question"]: x["p"] for x in map(json.loads, open("out_dataset_check/olmo32.jsonl")) if x["type"] == "bare"}
for r in rows:
    pq = PQ.get(str(r["it"]["target"]), {}); p = BP.get(r["it"].get("question"), 0)
    r["clear"] = bool(pq) and pq["obj"] not in TOP3[pq["prop"]] and p >= 0.5
print("\n## Post hoc: split by the dataset check (clear knowledge = gold outside the relation's top-3 PopQA answers, bare p >= 0.5)\n")
print("| row | n | hide | move | boost8 | M3-SQ-W | M3-SQ-W removal | rewrite |\n|---|---|---|---|---|---|---|---|")
for lab, sel in (("fixable, clear knowledge", lambda r: r["fixable"] and r["clear"]), ("fixable, weak", lambda r: r["fixable"] and not r["clear"]),
                 ("hard, clear knowledge", lambda r: r["hard"] and r["clear"]), ("hard, weak", lambda r: r["hard"] and not r["clear"])):
    xs = [r for r in rows if sel(r)]
    print(f"| {lab} | {len(xs)} | " + " | ".join(str(sum(ok(r["A"][a], r["aliases"]) for r in xs)) for a in ("hide", "move", "boost8", "M3-SQ-W", "M3-SQ-W removal", "rewrite")) + " |")
print("\nHard prompts (hide wrong):")
for r in [r for r in rows if r["hard"]]:
    print(f"- {r['user']!r}: draft {r['orig']!r}; hide {r['A']['hide']!r}; move {r['A']['move']!r}; rewrite {r['base']!r}; clear {r['clear']}")
