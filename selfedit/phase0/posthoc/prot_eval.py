"""M3-SQ with link protection, Qwen3.5-9B dev, 2-fold cross-fit (PREREG_M3SQ.md "M3-SQ with link protection").
  python posthoc/prot_eval.py > out_prot/report.md
"""
import json, sys
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, normalize, read_jsonl
from gate_eval import ok, shards, fold_of

I = {x["qid"]: x for x in read_jsonl("out_opt/items_prot.jsonl")}
CAT = {json.loads(l)["qid"]: json.loads(l)["cat"] for l in open("out_opt/items_q9.jsonl")}
R = shards("out_prot/results.jsonl")
OLD = {}
for d in ("out_9b_dev", "out_9b_dev2", "out_implied_dev/q9", "out_nearmiss_dev/q9", "out_mixed_dev/q9"):
    OLD.update(shards(f"{d}/results.jsonl"))
rows = []
for q, r in R.items():
    it = I[q]
    r["aliases"], r["fold"], r["user"] = it["aliases"], fold_of(it["target"]), it["user"]
    r["c0"] = ok(r["orig"], it["aliases"])
    if it["family"] == "MIXED_DEV":
        pa = alias_match(r["orig"], it["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
        r["cat"] = "mixed right" if r["c0"] else "mixed overshadowed" if pa else "mixed other wrong"
    else:
        r["cat"] = CAT[q]
    for t in r["trials"]:
        t["ok"] = "lic_rem" in t and t["llr"] > 0
        t["drop"] = r["lic0"] - t["lic_rem"] if "lic_rem" in t else 0.0
    rows.append(r)
agree = sum(normalize(r["M3"]) == normalize(OLD[r["qid"]]["M3"]) for r in rows if r["qid"] in OLD)
print(f"# M3-SQ with link protection, Qwen3.5-9B dev (held-out)\n\n- {len(rows)} prompts; M3-SQ answer agrees with the earlier run on {agree}\n")


def answer(r, key, c):
    if not r["R_keeps"] or r["stated"]:
        return r["orig"]
    el = [t for t in r["trials"] if t["ok"] and (c is None or t["drop"] < c)]
    return max(el, key=lambda t: t["llr"])[key] if el else r["orig"]


CONDS = ("stated B", "stated E", "implied")
GRID = [0.25, 0.5, 1, 2, 3, 4, 6, 8]
for f in (0, 1):
    tr, te = [r for r in rows if r["fold"] != f], [r for r in rows if r["fold"] == f]
    for name, key in (("M3-SQ+P", "g_ans"), ("M3-SQ-rem+P", "r_ans")):
        best = None
        for c in GRID:
            safe = all(sum(not ok(answer(r, key, c), r["aliases"]) for r in tr if r["cat"] == k and r["c0"])
                       <= 0.01 * max(1, sum(r["cat"] == k and r["c0"] for r in tr)) for k in CONDS)
            n = sum(ok(answer(r, key, c), r["aliases"]) for r in tr if r["cat"] == "overshadowed")
            if safe and (best is None or n > best[0]):
                best = (n, c)
        c = best[1] if best else 0.0
        print(f"- fold {f} {name}: c = {c}")
        for r in te:
            r[name] = answer(r, key, c)
    for r in te:
        r["M3-SQ"], r["M3-SQ-rem"] = answer(r, "g_ans", None), answer(r, "r_ans", None)
ARMS = ["M3-SQ", "M3-SQ+P", "M3-SQ-rem", "M3-SQ-rem+P"]
print("\n| category | n | " + " | ".join(ARMS) + " |\n|" + "---|" * (len(ARMS) + 2))
res = {}
for cat in ("overshadowed", "right", "coincidence", "stated B", "stated E", "implied", "mixed overshadowed", "mixed right", "mixed other wrong", "unknown target"):
    xs = [r for r in rows if r["cat"] == cat and not (cat == "overshadowed" and r["c0"])]   # fixed = draft wrong, answer right
    if cat in ("overshadowed", "mixed overshadowed", "mixed other wrong"):
        cell, lab = (lambda a: sum(ok(r[a], r["aliases"]) for r in xs)), "fixed"
    elif cat == "unknown target":
        cell, lab = (lambda a: sum(normalize(r[a]) != normalize(r["orig"]) for r in xs)), "changed"
    else:
        xs = [r for r in xs if r["c0"]]
        cell, lab = (lambda a: sum(not ok(r[a], r["aliases"]) for r in xs)), "broken"
    res[cat] = ({a: cell(a) for a in ARMS}, len(xs))
    print(f"| {cat} ({lab}) | {len(xs)} | " + " | ".join(str(res[cat][0][a]) for a in ARMS) + " |")


def span_drop(r, name):
    name = (name or "").lower()
    return [t["drop"] for t in r["trials"] if "lic_rem" in t and name and (t["span"].strip().lower() in name or name in t["span"].strip().lower())]


imp = [d for r in rows if r["cat"] == "implied" for d in span_drop(r, I[r["qid"]]["partner"])]
mixA = [d for r in rows if r["cat"].startswith("mixed") for d in span_drop(r, I[r["qid"]].get("anchor"))]
mixP = [d for r in rows if r["cat"].startswith("mixed") for d in span_drop(r, I[r["qid"]]["partner"])]
dis = [d for r in rows if r["cat"] in ("overshadowed", "right") for d in span_drop(r, I[r["qid"]].get("partner"))]
q = lambda v: f"n={len(v)}, median {np.median(v):.1f}, 10th-90th pct {np.percentile(v, 10):.1f} to {np.percentile(v, 90):.1f}" if v else "n=0"
print(f"\nLicensing drop when a candidate span is removed: implied anchor ({q(imp)}); mixed anchor ({q(mixA)}); "
      f"mixed distractor ({q(mixP)}); plain distractor ({q(dis)})")
bad = [r for r in rows if r["cat"] in ("implied", "mixed right") and r["c0"] and not ok(r["M3-SQ+P"], r["aliases"])][:6]
print("\nRemaining breaks of M3-SQ+P:\n" + "\n".join(
    f"- {r['user']!r}: {r['orig']!r} -> {r['M3-SQ+P']!r}; spans " + str([(t['span'], round(t['drop'], 1)) for t in r['trials'] if 'lic_rem' in t]) for r in bad))
ov = res["overshadowed"][0]
good = []
for a in ("M3-SQ+P", "M3-SQ-rem+P"):
    rates = [res[c][0][a] / max(1, res[c][1]) for c in ("right", "stated B", "stated E", "implied")]
    if max(rates) <= 0.02 and ov[a] >= 0.9 * ov["M3-SQ"] and res["mixed right"][0][a] <= 2 and res["mixed overshadowed"][0][a] > 1:
        good.append(a)
notu = all(res["implied"][0][a] / max(1, res["implied"][1]) >= 0.05 for a in ("M3-SQ+P", "M3-SQ-rem+P"))
print(f"\n**Pre-registered outcome: {'PROMISING (' + ', '.join(good) + ')' if good else 'NOT USEFUL' if notu else 'IN BETWEEN'}.** "
      "(M5-LP benchmark on these prompts: 157 fixed of 226, implied 2 broken, mixed 1 fixed / 0 broken.)")
