"""Diagnostic (not pre-registered): M3-SQ-W decisions with full removal of the chosen span instead of the graded edit,
OLMo-3.1-32B and Qwen3.5-9B dev; and the Stage-1 overshadower-span coverage on fixable prompts."""
import sys
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
src = open("posthoc/olmo32_eval.py").read().split("P = print")[0]
exec(src)
from common import normalize
def rem(r):
    if not r["flag_w"]:
        return r["orig"]
    t = [t for t in r["trials"] if t["span"] == r["S_w"]]
    a = t[0].get("ans_rem_w") if t else None
    return a if a and normalize(a) != normalize(r["draft_u"]) else r["orig"]
for r in rows:
    r["A"]["M3-SQ-W removal"] = rem(r)
ov = [r for r in rows if r["cat"] == "overshadowed"]
fixable = [r for r in ov if ok(r["base"], r["aliases"])]
print("OLMo-3.1-32B, M3-SQ-W graded vs removal of the chosen span:")
for a in ("M3-SQ-W", "M3-SQ-W removal"):
    br = {c: (sum(not ok(r["A"][a], r["aliases"]) for r in rows if r["cat"] == c and r["c0"]), sum(r["cat"] == c and r["c0"] for r in rows))
          for c in ("right", "stated B", "stated E", "implied")}
    print(f"- {a}: fixable fixed {sum(ok(r['A'][a], r['aliases']) for r in fixable)}/{len(fixable)}; breaks " + ", ".join(f"{c} {v[0]}/{v[1]}" for c, v in br.items())
          + f"; mixed right broken {sum(not ok(r['A'][a], r['aliases']) for r in rows if r['cat'] == 'mixed right')}")
print(f"- flagged by M3-SQ-W among fixable: {sum(r['flag_w'] for r in fixable)}/{len(fixable)}; mean alpha of flagged edits "
      f"{sum(r['alpha_w'] for r in rows if r['flag_w']) / max(1, sum(r['flag_w'] for r in rows)):.2f}")
