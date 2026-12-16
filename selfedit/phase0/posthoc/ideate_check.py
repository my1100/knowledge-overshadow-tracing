"""Offline tallies on existing records to ground the 2026-12-01 ideation (no new model runs).
(1) implied context: are M4-fixed's breaks concentrated where the model does not know the subject?
(2) how often the independence check (R_keeps) is true on right drafts that rest on implied / stated context
(3) fresh set 3 helpful context: breaks if the text checks were replaced by an oracle 'model knows the subject' gate
"""
import sys
from collections import Counter
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, read_jsonl
from m4fix import rule
from three_tests import load

ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
items = {x["qid"]: x for x in read_jsonl("out_implied/items_all.jsonl")}
print("keys:", sorted(next(iter(load("out_implied/q27/results.jsonl").values())).keys()))
for d, mdl in (("out_implied/q27", "27B"), ("out_implied/q9", "9B")):
    R, B = load(f"{d}/results.jsonl"), load(f"{d}/baseline.jsonl")
    c = Counter()
    for q, r in R.items():
        if q not in B or not ok(r["orig"], r):
            continue
        known = ok(B[q]["solo_q"], r)
        rew = rule(r, items[q]["user"], "AB")
        broke = rew and not ok(B[q]["baseline"], r)
        c["H"] += 1; c["R_keeps"] += bool(r["R_keeps"]); c["known"] += known
        c[f"rewritten known={known}"] += rew; c[f"broken known={known}"] += broke
    print(f"implied {mdl}:", dict(c))
for d, mdl in (("out_fresh3", "27B"), ("out_9b_fresh3", "9B")):
    it3 = {x["qid"]: x for x in read_jsonl("out_fresh3/items.jsonl")}
    R, B = load(f"{d}/results.jsonl"), load(f"{d}/baseline.jsonl")
    c = Counter()
    for q, r in R.items():
        if q not in B:
            continue
        c0, known = ok(r["orig"], r), ok(B[q]["solo_q"], r)
        if r["kind"] == "context" and c0:
            c["ctx right"] += 1; c["ctx R_keeps"] += bool(r["R_keeps"]); c["ctx known"] += known
            bad = not ok(B[q]["baseline"], r)
            c["ctx broken: R_keeps only"] += bool(r["R_keeps"]) and bad
            c["ctx broken: R_keeps + oracle known"] += bool(r["R_keeps"]) and known and bad
            c["ctx broken: M4-fixed"] += rule(r, it3[q]["user"], "AB") and bad
        elif r["kind"] != "context":
            over = alias_match(r["orig"], r["p_aliases"]) and not c0 and not is_non_answer(r["orig"])
            if known and over:
                c["overshadowed"] += 1; c["ov R_keeps"] += bool(r["R_keeps"])
                c["ov fixed M4-fixed"] += rule(r, it3[q]["user"], "AB") and ok(B[q]["baseline"], r)
                c["ov fixed R_keeps only"] += bool(r["R_keeps"]) and ok(B[q]["baseline"], r)
            if not known:
                c["unknown-target"] += 1
                c["unknown: draft is partner answer"] += alias_match(r["orig"], r["p_aliases"]) and not is_non_answer(r["orig"])
                c["unknown: solo abstains"] += is_non_answer(B[q]["solo_q"] or "")
                c["unknown: draft abstains"] += is_non_answer(r["orig"] or "")
    print(f"fresh3 {mdl}:", dict(c))
