"""Dev only: Phase 2 graded edit (alpha_att = question read share / answer supply share of the span, <= 1) used in place
of removal, on the prompts each Phase 1 rule flags. First-token proxy (no graded decode yet):
  keeps   graded top token = draft token   -> no edit (draft kept: right stays right, wrong stays wrong)
  same    graded top token = removal's top token -> counted with the removal's decoded answer
  other   graded top token is a third token -> outcome unknown
Also: alpha_att's flip used as the decision ("edit only if scaling by alpha_att already changes the answer").
  python posthoc/m3_graded.py > posthoc/m3_graded.md
"""
import sys
from collections import Counter
sys.path.insert(0, "posthoc"); sys.path.insert(0, ".")
import m3_decide as D   # loads records, rules, decide()  (prints its own report to stdout; silenced below)

ok = D.ok


def graded_outcome(rows, c, gi=2):
    o = Counter()
    for r in rows:
        x = D.decide(r, c)
        if x is None:
            continue
        o["flag"] += 1
        g = (x.get("graded") or [None, None, None])[gi]
        if g is None:                       # joint trial: no graded record -> removal
            tag = "same"
        elif g["t"] == r["t_star"]:
            tag = "keeps"
        elif g["t"] == x["t_rem"]:
            tag = "same"
        else:
            tag = "other"
        o[tag] += 1
        c1r = ok(x["answer"], r)
        if tag == "same":
            o["fixed"] += c1r and not r["c0"]; o["broken"] += r["c0"] and not c1r
        elif tag == "other":
            o["other_right_before"] += r["c0"]
        o["removal_fixed"] += c1r and not r["c0"]; o["removal_broken"] += r["c0"] and not c1r
        if tag == "keeps":
            o["kept_would_fix"] += c1r and not r["c0"]; o["kept_avoids_break"] += r["c0"] and not c1r
    return o


import io, contextlib
out = []
p = lambda s="": out.append(s)
p("# Graded edit (alpha_att) in place of removal: first-token proxy (dev only)\n")
p("cells: flagged → graded keeps draft / same token as removal / other token; fixed / broken among 'same' "
  "(removal edit: fixed / broken). 'other' outcomes are unknown until decoded.\n")
for rn in ("M2", "M2 + joint", "indep = top token", "no indep", "no text: M2 checks", "no text: indep = top"):
    c = D.RULES.get(rn) or dict(llr=True, indep="top", text=False, accept=None, joint=False)
    p(f"## {rn}\n")
    p("| set / group | flagged | keeps / same / other | graded fixed / broken (same only) | removal fixed / broken | kept: would have fixed / avoided a break |")
    p("|---|---|---|---|---|---|")
    for setname, rows, groups in (("dev", D.dev, ("overshadowed", "right", "coincidence", "B", "E")),
                                  ("dev2", D.dev2, ("overshadowed", "right", "other wrong", "unknown target"))):
        for g in groups:
            o = graded_outcome([r for r in rows if r["cat"] == g], c)
            if not o["flag"]:
                continue
            p(f"| {setname} {g} | {o['flag']} | {o['keeps']} / {o['same']} / {o['other']} | {o['fixed']} / {o['broken']} | "
              f"{o['removal_fixed']} / {o['removal_broken']} | {o['kept_would_fix']} / {o['kept_avoids_break']} |")
    p()
sys.stdout = sys.__stdout__
print("\n".join(out))
