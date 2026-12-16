"""Where M3-SQ loses overshadowed prompts (out_m3sq; gold spans for scoring only), with the gold-partner oracle."""
import sys
from collections import Counter
sys.path.insert(0, "posthoc"); sys.path.insert(0, ".")
from common import alias_match, is_non_answer
from p13_report import load
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
rs = load(["out_m3sq/results.jsonl"])


def over(r):
    c0 = ok(r["orig"], r)
    if r["family"] == "dev":
        return r["cond"] in ("overshadowed", "enriched")
    if r["kind"] == "natural" and not ok(r["solo"], r):
        return False
    return alias_match(r["orig"], r["p_aliases"]) and not c0 and not is_non_answer(r["orig"])


def outcome(r):
    d = r["diag"]; P = set(d.get("P") or [])
    pc = [x for x in r["trials"] if set(x["pos"]) & P]
    if ok(r["M3"], r):
        return "FIXED"
    if r["stated"]:
        return "stated (text veto)"
    if not pc:
        return "partner not among the 2 candidates"
    x = pc[0]
    if x["copy"]:
        return "partner candidate is a copy of the draft"
    if not x["changes"]:
        return "removing the partner candidate keeps the draft on top"
    if x["llr"] <= 0:
        return "LLR <= 0 for the partner"
    if not r["R_keeps"]:
        return "independence: draft not top without subject"
    if not r["flag"]:
        return "not flagged (other)"
    if r["S"] != x["span"]:
        return "flagged, another span chosen"
    if not r["edited"]:
        return "graded edit keeps the draft (alpha too mild)"
    return "graded edit gives another wrong answer"


groups = {"dev overshadowed": lambda r: r["family"] == "dev", "dev2 overshadowed": lambda r: r["family"] == "dev2",
          "in-question QA": lambda r: r["family"] == "inq_clause" and r["template"] == "QA",
          "in-question QB": lambda r: r["family"] == "inq_clause" and r["template"] == "QB"}
C = {}
for g, sel in groups.items():
    xs = [r for r in rs if sel(r) and over(r) and r.get("diag", {}).get("P")]
    c = Counter(outcome(r) for r in xs)
    gp = [r["diag"]["gold_P"] for r in xs if r["diag"].get("gold_P")]
    c["(oracle) gold partner removal fixes"] = sum(ok(g_["removal"], r) for g_, r in zip(gp, xs))
    c["(oracle) gold partner graded edit fixes"] = sum(ok(g_["graded"][0]["answer"], r) for g_, r in zip(gp, xs))
    C[g] = (len(xs), c)
keys = sorted({k for _, c in C.values() for k in c}, key=lambda k: (k.startswith("(oracle)"), k != "FIXED", k))
print("| outcome | " + " | ".join(f"{g} ({n})" for g, (n, _) in C.items()) + " |\n|---|" + "---|" * len(C))
for k in keys:
    print(f"| {k} | " + " | ".join(str(c[k]) for _, c in C.values()) + " |")
