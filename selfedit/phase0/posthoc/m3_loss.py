"""Dev only: where does M3 lose overshadowed prompts, and what would the gold subject span recover?
On out_m3/dev.jsonl (p11 records; gold spans for scoring only). M3 = indep 'draft stays top without subject' + graded edit.
Gold-subject variant: same candidates, LLR and independence computed with the gold subject removed (approximation:
with a perfect subject the candidate list could also change)."""
import contextlib, io, sys
from collections import Counter
sys.path.insert(0, "posthoc"); sys.path.insert(0, ".")
with contextlib.redirect_stdout(io.StringIO()):
    import m3_final as F
D = F.D; ok = D.ok


def m3_outcome(r, lpR=None, keeps=None):
    lpR = r["lpR"] if lpR is None else lpR
    keeps = r["R_keeps"] if keeps is None else keeps
    if r["stated"]:
        return "stated (text veto)"
    el = [x for x in r["trials"] if x["name"] != "joint" and x["changes"] and not x["copy"]]
    pos = [x for x in el if lpR - x["lpS"] > 0]
    if not el:
        nchg = [x for x in r["trials"] if x["name"] != "joint"]
        return "no candidate removal changes the answer" if nchg else "no candidates"
    if not pos:
        return "LLR <= 0 for every candidate"
    if not keeps:
        return "independence: draft not top without subject"
    b = max(pos, key=lambda x: lpR - x["lpS"])
    g = (b.get("graded") or [None] * 3)[2]
    if g is None or g["t"] == r["t_star"]:
        return "graded edit keeps the draft"
    gd = F.G.get((r["qid"], b["name"]))
    a = gd["answer"] if gd else None
    if a is None:
        return "graded decode missing"
    if ok(a, r):
        return "FIXED"
    return "graded edit gives another wrong answer"


ov = [r for r in D.dev if r["cat"] == "overshadowed"]
c_int, c_gold, trans = Counter(), Counter(), Counter()
part_in = Counter()
for r in ov:
    a = m3_outcome(r)
    gR = r.get("gold_R") or {}
    b = m3_outcome(r, gR.get("lpR"), gR.get("keeps")) if gR else a
    c_int[a] += 1; c_gold[b] += 1
    if a != b: trans[(a, b)] += 1
    P = set(r["gold"].get("P", []))
    part_in["partner among candidates"] += any(set(x["pos"]) & P for x in r["trials"] if x["name"] != "joint")
    part_in["partner is top candidate (c0)"] += bool(r["trials"] and set(r["trials"][0]["pos"]) & P)
print(f"# M3 losses on dev overshadowed ({len(ov)})\n")
print("| outcome | internal subject | gold subject |\n|---|---|---|")
for k in sorted(set(c_int) | set(c_gold), key=lambda k: -c_int[k]):
    print(f"| {k} | {c_int[k]} | {c_gold[k]} |")
print("\nChanges internal -> gold subject:")
for (a, b), n in trans.most_common():
    print(f"- {a} -> {b}: {n}")
print(f"\n{dict(part_in)}")
# subject span quality vs gold, by outcome
print("\nSubject span exact (R_pos == gold R) by internal outcome:")
for k in c_int:
    xs = [r for r in ov if m3_outcome(r) == k]
    ex = sum(sorted(r["R_pos"]) == sorted(r["gold"]["R"]) for r in xs)
    print(f"- {k}: {ex}/{len(xs)} exact")
