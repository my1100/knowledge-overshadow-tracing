"""M3-SQ with whole-answer tests (PREREG_M3SQ.md "M3-SQ with whole-answer tests (M3-SQ-W)"). Qwen3.5-9B dev.
  python posthoc/whole_eval.py > out_whole/report.md
"""
import glob, json, sys
from collections import Counter
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, normalize, read_jsonl
from gate_eval import ok, fold_of

I = {x["qid"]: x for x in read_jsonl("out_opt/items_prot.jsonl")}
CAT = {json.loads(l)["qid"]: json.loads(l)["cat"] for l in open("out_opt/items_q9.jsonl")}
def load(pat):
    d = {}
    for f in sorted(glob.glob(pat)):
        for l in open(f):
            x = json.loads(l); d.setdefault(x["qid"], x)
    return d
R, OLD = load("out_whole/results.jsonl.shard*"), load("out_prot/results.jsonl.shard*")
H50 = {x["qid"]: x for x in load("out_hide50/results.jsonl.shard*").values()}
G50 = {x["qid"]: x["group"] for x in read_jsonl("out_hide50/items.jsonl")}
rows = []
for q, r in R.items():
    it = I[q]
    r["aliases"], r["user"], r["it"] = it["aliases"], it["user"], it
    r["c0"] = ok(r["orig"], it["aliases"])
    if it["family"] == "MIXED_DEV":
        pa = alias_match(r["orig"], it["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
        r["cat"] = "mixed right" if r["c0"] else "mixed overshadowed" if pa else "mixed other wrong"
    else:
        r["cat"] = CAT[q]
    for t in r["trials"]:
        t["drop"] = r["lic0"] - t["lic_rem"] if "lic_rem" in t else None
    rows.append(r)
P = print
same = sum(normalize(r["M3"]) == normalize(OLD[r["qid"]]["M3"]) for r in rows if r["qid"] in OLD)
du = sum(normalize(r["draft_u"]) == normalize(r["orig"]) for r in rows)
P(f"# M3-SQ with whole-answer tests (M3-SQ-W), Qwen3.5-9B dev\n\n- {len(rows)} of {len(I)} prompts; check: old M3-SQ answer equals "
  f"`out_prot` on {same}/{len(rows)} ({same / max(1, len(rows)):.1%}; needs >= 99%)\n- uncached draft equals the cached draft on {du}/{len(rows)}")


def protected(r, whole):
    if whole:
        if not r["R_keeps_w"] or r["stated"]:
            return r["orig"]
        el = [t for t in r["trials"] if not t["copy"] and t.get("changes_w") and t.get("llr_w", 0) > 0 and t["drop"] is not None and t["drop"] < 0]
        return max(el, key=lambda t: t["llr_w"])["g_ans_w"] if el else r["orig"]
    if not r["R_keeps"] or r["stated"]:
        return r["orig"]
    el = [t for t in r["trials"] if not t["copy"] and t["changes"] and t["llr"] > 0 and t["drop"] is not None and t["drop"] < 0]
    return max(el, key=lambda t: t["llr"])["g_ans"] if el else r["orig"]


for r in rows:
    r["A"] = {"M3-SQ": r["M3"], "M3-SQ+P": protected(r, False), "M3-SQ-W": r["M3W"], "M3-SQ-W+P": protected(r, True)}
ARMS = list(rows[0]["A"])
P("\n| category | n | " + " | ".join(ARMS) + " |\n|" + "---|" * (len(ARMS) + 2))
res = {}
for cat in ("overshadowed", "right", "coincidence", "stated B", "stated E", "implied", "mixed overshadowed", "mixed right",
            "mixed other wrong", "unknown target"):
    xs = [r for r in rows if r["cat"] == cat and not (cat == "overshadowed" and r["c0"])]
    if cat in ("overshadowed", "mixed overshadowed", "mixed other wrong"):
        f, lab = (lambda r, a: ok(r["A"][a], r["aliases"])), "fixed"
    elif cat == "unknown target":
        f, lab = (lambda r, a: normalize(r["A"][a]) != normalize(r["orig"])), "changed"
    else:
        xs = [r for r in xs if r["c0"]]
        f, lab = (lambda r, a: not ok(r["A"][a], r["aliases"])), "broken"
    res[cat] = ({a: sum(f(r, a) for r in xs) for a in ARMS}, len(xs))
    P(f"| {cat} ({lab}) | {len(xs)} | " + " | ".join(str(res[cat][0][a]) for a in ARMS) + " |")

ov = [r for r in rows if r["cat"] == "overshadowed" and not r["c0"]]
fx = [r for r in ov if r["qid"] in H50 and H50[r["qid"]]["conds"].get("rewrite", {}).get("answer") is not None
      and ok(H50[r["qid"]]["conds"]["rewrite"]["answer"], r["aliases"])]
P(f"\n- fixes among the {len(fx)} overshadowed prompts the rewrite fixes: " + ", ".join(f"{a} {sum(ok(r['A'][a], r['aliases']) for r in fx)}" for a in ARMS))
P("- by M3-SQ outcome group (`out_hide50`): " + "; ".join(
    f"{g} (n={sum(G50.get(r['qid']) == g for r in ov)}): M3-SQ-W {sum(ok(r['A']['M3-SQ-W'], r['aliases']) for r in ov if G50.get(r['qid']) == g)}, "
    f"+P {sum(ok(r['A']['M3-SQ-W+P'], r['aliases']) for r in ov if G50.get(r['qid']) == g)}"
    for g in ("fixed", "hide fails", "removal fixes", "rule blocks", "not a candidate")))
lost = [r for r in ov if ok(r["M3"], r["aliases"]) and not ok(r["M3W"], r["aliases"])]
why = Counter("subject check now fails" if not r["R_keeps_w"] else "no eligible span" if not r["flag_w"] else "edit lands elsewhere" for r in lost)
P(f"- M3-SQ fixes lost by M3-SQ-W: {len(lost)} ({dict(why)}); gained: {sum(ok(r['M3W'], r['aliases']) and not ok(r['M3'], r['aliases']) for r in ov)}")
P(f"- decisions on all prompts: R_keeps {sum(r['R_keeps'] for r in rows)} -> R_keeps_w {sum(r['R_keeps_w'] for r in rows)}; "
  f"edited {sum(r['edited'] for r in rows)} -> {sum(r['edited_w'] for r in rows)}")
sec_new, sec_old = np.mean([r["seconds"] for r in rows]), np.mean([OLD[r["qid"]]["seconds"] for r in rows if r["qid"] in OLD])
P(f"- time per prompt: this run (old + new tests + protection) {sec_new:.1f} s vs the link-protection run {sec_old:.1f} s")

bad = [r for r in rows if r["c0"] and r["cat"] in ("right", "stated B", "stated E", "implied", "mixed right") and not ok(r["M3W"], r["aliases"])]
P(f"\nBreaks of M3-SQ-W ({len(bad)}; first 10):")
for r in bad[:10]:
    P(f"- [{r['cat']}] {r['user']!r}: {r['orig']!r} -> {r['M3W']!r}; edited span {r['S_w']!r}")
gain = [r for r in ov if ok(r["M3W"], r["aliases"]) and not ok(r["M3"], r["aliases"])]
P(f"\nNew fixes (first 8):")
for r in gain[:8]:
    P(f"- {r['user']!r}: {r['orig']!r} -> {r['M3W']!r}; span {r['S_w']!r}")


def verdict(arm, base_fix, base_imp, bar):
    o, rt = res["overshadowed"][0][arm], [res[c][0][arm] / max(1, res[c][1]) for c in ("right", "stated B", "stated E")]
    if o <= bar - 10 or max(rt) > 0.02:
        return "NOT USEFUL"
    if o >= bar and max(rt) <= 0.02 and res["implied"][0][arm] <= base_imp + 5:
        return "PROMISING"
    return "IN BETWEEN"
P(f"\n**Pre-registered outcome: M3-SQ-W {verdict('M3-SQ-W', 96, 54, 110)}; M3-SQ-W+P {verdict('M3-SQ-W+P', 74, 9, 88)}.** "
  "(Promising: >= 110 fixed (W) / >= 88 (W+P), <= 2% broken in right, B, E, implied <= base + 5; not useful: <= 100 / <= 78 fixed "
  "or > 2% broken. M5-LP on these prompts: 157 fixed, implied 2 broken.)")
