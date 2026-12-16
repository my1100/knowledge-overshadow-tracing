import sys
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, read_jsonl
from m4fix import rule
from three_tests import load
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
items = {x["qid"]: x for x in read_jsonl("out_implied/items_all.jsonl")}
R, B = load("out_implied/q27/results.jsonl"), load("out_implied/q27/baseline.jsonl")
n = 0
for q, r in R.items():
    if q in B and ok(r["orig"], r) and rule(r, items[q]["user"], "AB") and not ok(B[q]["baseline"], r):
        n += 1
        if n <= 8:
            print(f"- {items[q]['user']!r}\n    draft {r['orig']!r} | rewrite {B[q]['rewrite']!r} -> {B[q]['baseline']!r} | gold {r['aliases'][0]!r}")
print("broken:", n)
