"""Why does M3 break right answers when the partner is inside the question sentence? (out_fresh, inq_clause family)"""
import sys
from collections import Counter
import numpy as np
sys.path.insert(0, ".")
from common import alias_match, is_non_answer
from p13_report import load
rs = [r for r in load(["out_fresh/results.jsonl"]) if r["family"] in ("inq_clause", "distractor") and r["kind"] == "natural"]
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
for r in rs:
    r["c0"], r["c1"] = ok(r["orig"], r), ok(r["M3"], r)
    known = ok(r["solo"], r)
    over = alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
    r["cat"] = "unknown target" if not known else "overshadowed" if over else "right" if r["c0"] else "other wrong"
Q = [r for r in rs if r["family"] == "inq_clause"]
br = [r for r in Q if r["cat"] == "right" and not r["c1"]]
print(f"inq_clause right broken: {len(br)} (by template {Counter(r['template'] for r in br)}); right n by template "
      f"{Counter(r['template'] for r in Q if r['cat'] == 'right')}")
inP = lambda r: bool(r["diag"].get("P")) and any(set(x["pos"]) & set(r["diag"]["P"]) for x in r["trials"] if x["span"] == r["S"])
inR = lambda r: bool(set(r["diag"]["R"] or []) & set(r["diag"]["R_internal"]))
print("edited span overlaps partner:", sum(inP(r) for r in br), "| internal subject overlaps gold subject:", sum(inR(r) for r in br))
print("internal subject span exact:", sum(set(r["diag"]["R_internal"]) == set(r["diag"]["R"] or []) for r in br))
print("alpha of the edit: median", np.median([r["alpha"] for r in br]))
print("\nexamples (question | subject span | edited span | alpha | draft -> M3):")
for r in br[:25]:
    print(f"- [{r['template']}] {r['question']!r} P={r['partner']!r} | R^={r['subject_span']!r} | S={r['S']!r} | {r['alpha']:.2f} | {r['orig'][:25]!r} -> {r['M3'][:30]!r}")
# same targets, distractor prompts: were they edited?
print("\nflag rates on right drafts: inq_clause", f"{np.mean([r['flag'] for r in Q if r['cat']=='right']):.2%}",
      "edited", f"{np.mean([r['edited'] for r in Q if r['cat']=='right']):.2%}",
      "| distractor", f"{np.mean([r['flag'] for r in rs if r['family']=='distractor' and r['cat']=='right']):.2%}")
print("R_keeps on right drafts: inq_clause", f"{np.mean([r['R_keeps'] for r in Q if r['cat']=='right']):.0%}",
      "distractor", f"{np.mean([r['R_keeps'] for r in rs if r['family']=='distractor' and r['cat']=='right']):.0%}")
