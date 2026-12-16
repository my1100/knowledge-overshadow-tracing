"""M3-SQ: what happens to each category of prompt (edited, fixed, broken, wrong -> other wrong)."""
import sys
from collections import Counter, defaultdict
sys.path.insert(0, ".")
from common import alias_match, is_non_answer, normalize
from p13_report import load
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
C = defaultdict(Counter)
for r in load(["out_m3sq/results.jsonl"]):
    c0, c1 = ok(r["orig"], r), ok(r["M3"], r)
    if r["family"] == "dev":
        cat = {"enriched": "overshadowed"}.get(r["cond"], r["cond"])
        cat = {"B": "context (answer stated)", "E": "context (answer stated)"}.get(cat, cat)
    else:
        over = alias_match(r["orig"], r["p_aliases"]) and not c0 and not is_non_answer(r["orig"])
        known = ok(r["solo"], r) if r["kind"] == "natural" else True
        cat = "unknown target" if not known else "overshadowed" if over else "right" if c0 else "other wrong"
    fam = {"dev": "dev", "dev2": "dev2", "inq_clause": "in-question", "inq_name": "in-name"}[r["family"]]
    c = C[(fam, cat)]
    c["n"] += 1
    ch = r["edited"] and normalize(r["M3"]) != normalize(r["orig"])
    c["edited"] += ch
    c["fixed"] += c1 and not c0
    c["broken"] += c0 and not c1
    c["wrong -> other wrong"] += ch and not c0 and not c1
print("| set | category | n | answer changed | fixed | broken | wrong → other wrong |\n|---|---|---|---|---|---|---|")
for (fam, cat), c in sorted(C.items()):
    print(f"| {fam} | {cat} | {c['n']} | {c['edited']} | {c['fixed']} | {c['broken']} | {c['wrong -> other wrong']} |")
