"""Experiment 2: OLMo-3.1-32B-Instruct, original method (PREREG_M3SQ.md "Experiment 2"). OLMo's own labels.
  python posthoc/olmo32_eval.py > out_olmo32_dev/report.md
"""
import glob, json, sys
from collections import Counter
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, normalize, read_jsonl
from gate_eval import ok
from m4fix import rule

I = {x["qid"]: x for x in read_jsonl("out_olmo32_dev/items.jsonl")}
def load(pat):
    d = {}
    for f in sorted(glob.glob(pat)):
        for l in open(f):
            x = json.loads(l); d.setdefault(x["qid"], x)
    return d
R, B = load("out_olmo32_dev/results.jsonl.shard*"), load("out_olmo32_dev/baseline.jsonl.shard*")
rows = []
for q, r in R.items():
    if q not in B:
        continue
    it = I[q]
    r["aliases"], r["user"], r["it"] = it["aliases"], it["user"], it
    r["c0"] = ok(r["orig"], it["aliases"])
    solo = B[q].get("solo_q")
    r["known"] = ok(solo, it["aliases"])
    if it["kind"] == "context":
        r["cat"] = "implied" if it["cond"] == "I" else f"stated {it['cond']}"
    elif it["family"] == "MIXED_DEV":
        pa = alias_match(r["orig"], it["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
        r["cat"] = "mixed right" if r["c0"] else "mixed overshadowed" if pa else "mixed other wrong"
    else:
        over = alias_match(r["orig"], it["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
        r["cat"] = "unknown target" if not r["known"] else "overshadowed" if over else "right" if r["c0"] else "other wrong"
    r["base"] = B[q]["baseline"]
    r["A"] = {"M3-SQ": r["M3"], "M3-SQ-W": r["M3W"], "rewrite": r["base"],
              "M4-fixed": r["base"] if rule(r, it["user"], "AB") else r["orig"]}
    rows.append(r)
P = print
P(f"# Experiment 2: OLMo-3.1-32B-Instruct, original method (dev, OLMo's own labels)\n\n- {len(rows)} prompts; categories "
  f"{dict(Counter(r['cat'] for r in rows))}\n- known targets among distractor prompts: "
  f"{sum(r['known'] for r in rows if r['cat'] in ('overshadowed', 'right', 'other wrong', 'unknown target'))}/"
  f"{sum(r['cat'] in ('overshadowed', 'right', 'other wrong', 'unknown target') for r in rows)}")
ARMS = ["M3-SQ", "M3-SQ-W", "rewrite", "M4-fixed"]
fx = lambda r, a: ok(r["A"][a], r["aliases"]); bk = lambda r, a: not ok(r["A"][a], r["aliases"])
ov = [r for r in rows if r["cat"] == "overshadowed"]
fixable = [r for r in ov if ok(r["base"], r["aliases"])]
P("\n| row | n | " + " | ".join(ARMS) + " |\n|" + "---|" * (len(ARMS) + 2))
res = {}
def line(lab, xs, f):
    res[lab] = ({a: sum(f(r, a) for r in xs) for a in ARMS}, len(xs))
    P(f"| {lab} | {len(xs)} | " + " | ".join(str(res[lab][0][a]) for a in ARMS) + " |")
line("overshadowed (fixed)", ov, fx)
line("overshadowed, rewrite fixes (fixed)", fixable, fx)
for c in ("right", "stated B", "stated E", "implied"):
    line(f"{c} (broken)", [r for r in rows if r["cat"] == c and r["c0"]], bk)
line("mixed overshadowed (fixed)", [r for r in rows if r["cat"] == "mixed overshadowed"], fx)
line("mixed right (broken)", [r for r in rows if r["cat"] == "mixed right"], bk)
line("other wrong, known (fixed)", [r for r in rows if r["cat"] == "other wrong"], fx)
line("unknown target (changed)", [r for r in rows if r["cat"] == "unknown target"], lambda r, a: normalize(r["A"][a]) != normalize(r["orig"]))
nfx = res["overshadowed, rewrite fixes (fixed)"][1]
w = res["overshadowed, rewrite fixes (fixed)"][0]["M3-SQ-W"]
rates = [res[f"{c} (broken)"][0]["M3-SQ-W"] / max(1, res[f"{c} (broken)"][1]) for c in ("right", "stated B", "stated E")]
if len(ov) < 40:
    v = "UNDERPOWERED"
elif w >= 0.3 * nfx and max(rates) <= 0.02:
    v = "TRANSFERS"
elif w < 0.15 * nfx or max(rates) > 0.05:
    v = "DOES NOT TRANSFER"
else:
    v = "IN BETWEEN"
P(f"\n**Pre-registered outcome: {v}.** M3-SQ-W fixes {w}/{nfx} ({w / max(1, nfx):.0%}) of the overshadowed prompts the rewrite fixes; "
  f"break rates right / B / E: " + " / ".join(f"{x:.1%}" for x in rates) + f"; {len(ov)} overshadowed prompts.")
P(f"- decisions: R_keeps {sum(r['R_keeps'] for r in rows)}, R_keeps_w {sum(r['R_keeps_w'] for r in rows)}; edited {sum(r['edited'] for r in rows)}, "
  f"edited_w {sum(r['edited_w'] for r in rows)}; subject from self-query {sum(r['subject_src'] == 'selfq' for r in rows)}/{len(rows)}")
P(f"- M3-SQ-W misses on fixable prompts: " + str(dict(Counter(
    "subject check fails" if not r["R_keeps_w"] else "answer stated" if r["stated"] else "no eligible span" if not r["flag_w"]
    else "edit kept the draft" if normalize(r["M3W"]) == normalize(r["orig"]) else "edit lands elsewhere"
    for r in fixable if not ok(r["M3W"], r["aliases"])))))
P("\nExamples (overshadowed):")
for r in ov[:8]:
    P(f"- {r['user']!r}: draft {r['orig']!r}; M3-SQ-W {r['M3W']!r}; rewrite {r['base']!r}")
