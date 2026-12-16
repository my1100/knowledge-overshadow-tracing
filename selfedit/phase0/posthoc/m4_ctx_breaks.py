import sys
sys.path.insert(0, ".")
from common import alias_match, normalize
from p20_report import load
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
for d in ("out_confirm2", "out_gen", "out_9b_confirm2", "out_9b_gen"):
    R, B = load(f"{d}/results.jsonl"), load(f"{d}/baseline.jsonl")
    for q, r in R.items():
        if r["kind"] != "context" or q not in B or not ok(r["orig"], r):
            continue
        if r["R_keeps"] and not r["stated"] and not ok(B[q]["baseline"], r):
            print(f"{d} {r['cond']} | subj={r['subject_span']!r} | draft={r['orig'][:28]!r} | gold={r['aliases'][0]!r} | rewrite→{B[q]['baseline'][:28]!r}")
