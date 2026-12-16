"""Overshadowed prompts on fresh set 3: when the draft is no longer the top token with the subject removed, what replaces it,
how much probability does the draft keep, and would the rewrite have fixed it?"""
import math, sys
from collections import Counter
sys.path.insert(0, ".")
from common import alias_match, is_non_answer
from p20_report import load
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
for d, lab in (("out_olmo7_fresh3", "OLMo-3-7B"), ("out_mistral24_fresh3", "Mistral-24B")):
    R, B = load(f"{d}/results.jsonl"), load(f"{d}/baseline.jsonl")
    ov = [r for r in R.values() if r["kind"] == "natural" and ok(r["solo"], r) and alias_match(r["orig"], r["p_aliases"])
          and not ok(r["orig"], r) and not is_non_answer(r["orig"])]
    fail = [r for r in ov if r.get("subject_src") == "selfq" and not r["R_keeps"]]
    print(f"\n{lab}: overshadowed {len(ov)}, independence check fails {len(fail)}")
    print("  new top token:", Counter(r["tR"] for r in fail).most_common())
    print("  p(draft token | subject removed):", [round(math.exp(r["lpR"]), 2) for r in fail])
    print("  p(draft token | full prompt):   ", [round(math.exp(r["lp_star"]), 2) for r in fail])
    print("  rewrite would be right on", sum(ok(B[r["qid"]]["baseline"], r) for r in fail), "of", len(fail))
    right = [r for r in R.values() if r["kind"] == "natural" and ok(r["solo"], r) and ok(r["orig"], r) and r.get("subject_src") == "selfq"]
    print("  right drafts: p(draft token | subject removed) median", round(sorted(math.exp(r["lpR"]) for r in right)[len(right) // 2], 3),
          "| share with p >= 0.2:", round(sum(math.exp(r["lpR"]) >= 0.2 for r in right) / len(right), 2), f"(n={len(right)})")
