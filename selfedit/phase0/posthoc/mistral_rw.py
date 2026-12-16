import json, glob, sys
sys.path.insert(0, ".")
from common import alias_match
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
R, B = {}, {}
for f in glob.glob("out_mistral24_fresh3/results.jsonl.shard*"):
    for l in open(f): r = json.loads(l); R[r["qid"]] = r
for f in glob.glob("out_mistral24_fresh3/baseline.jsonl.shard*"):
    for l in open(f): b = json.loads(l); B[b["qid"]] = b
n = 0
for q, r in R.items():
    if r["kind"] == "natural" and ok(r["orig"], r) and ok(r["solo"], r) and not ok(B[q]["baseline"], r):
        n += 1
        if n <= 8:
            print(repr(B[q]["rewrite"][:80]), "|", repr(B[q]["baseline"][:30]), "| solo", repr(B[q]["solo_q"][:30]), "| draft", repr(r["orig"][:25]))
print("right drafts broken by the rewrite:", n)
