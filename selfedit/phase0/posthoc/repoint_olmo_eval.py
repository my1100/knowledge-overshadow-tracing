"""Re-pointing on OLMo-3.1-32B, the fair test (PREREG_M3SQ.md "Re-pointing on OLMo-3.1-32B, the fair test").
  python posthoc/repoint_olmo_eval.py > out_repoint_olmo32/report.md
"""
import sys
from collections import Counter
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
exec(open("posthoc/olmo32_eval.py").read().split("P = print")[0])        # OLMo rows, own labels: rows, ok, normalize, load
from gate_eval import fold_of

RP = load("out_repoint_olmo32/results.jsonl.shard*")
def rem(r):                                                               # M3-SQ-W decision + full removal of the chosen span
    if not r["flag_w"]:
        return r["orig"]
    t = [t for t in r["trials"] if t["span"] == r["S_w"]]
    a = t[0].get("ans_rem_w") if t else None
    return a if a and normalize(a) != normalize(r["draft_u"]) else r["orig"]
rows = [r for r in rows if r["qid"] in RP]
for r in rows:
    x = RP[r["qid"]]
    r["A"].update(x["arms"]); r["A"]["M3-SQ-W removal"] = rem(r)
    r["fold"], r["rp_draft"], r["nS"], r["nO"] = fold_of(r["it"]["target"]), x["draft"], x["nS"], x["nO"]
    r["fixable"] = r["cat"] == "overshadowed" and ok(r["base"], r["aliases"])
    r["hard"] = r["fixable"] and not ok(r["A"]["hide"], r["aliases"])
P = print
same = sum(normalize(r["rp_draft"]) == normalize(r["orig"]) for r in rows)
nf, nh = sum(r["fixable"] for r in rows), sum(r["hard"] for r in rows)
P(f"# Re-pointing on OLMo-3.1-32B, the fair test (dev, exact spans, all layers, no decision step)\n\n- {len(rows)} prompts; "
  f"this run's draft equals the recorded draft on {same}; fixable {nf}, hard (hide wrong) {nh}; overshadower span found on "
  f"{sum(r['nO'] > 0 for r in rows if r['fixable'])}/{nf} fixable")
CONDS = ("right", "stated B", "stated E", "implied")
def brk(rs, a, c):
    xs = [r for r in rs if r["cat"] == c and r["c0"]]
    return sum(not ok(r["A"][a], r["aliases"]) for r in xs), len(xs)
def within(rs, a):
    b = {c: brk(rs, a, c) for c in CONDS}
    return b["implied"][0] <= 0.05 * b["implied"][1] and all(b[c][0] <= 0.02 * b[c][1] for c in ("right", "stated B", "stated E")), b
for f in (0, 1):
    tr, te = [r for r in rows if r["fold"] != f], [r for r in rows if r["fold"] == f]
    best = None
    for k in ("boost2", "boost4", "boost8"):
        w, b = within(tr, k); n = sum(ok(r["A"][k], r["aliases"]) for r in tr if r["fixable"])
        P(f"- fold {f} training, {k}: fixes {n}; breaks " + ", ".join(f"{c} {b[c][0]}/{b[c][1]}" for c in CONDS) + ("" if w else " (fails limits)"))
        if w and (best is None or n > best[0]):
            best = (n, k)
    P(f"- fold {f}: chosen {best[1] if best else None}")
    for r in te:
        r["A"]["boost (cross-fit)"] = r["A"][best[1]] if best else r["orig"]
ARMS = ["hide", "move", "boost2", "boost4", "boost8", "boost (cross-fit)", "M3-SQ-W", "M3-SQ-W removal", "rewrite"]
fx = lambda r, a: ok(r["A"][a], r["aliases"]); bk = lambda r, a: not ok(r["A"][a], r["aliases"])
P("\n| row | n | " + " | ".join(ARMS) + " |\n|" + "---|" * (len(ARMS) + 2))
def line(lab, xs, f):
    P(f"| {lab} | {len(xs)} | " + " | ".join(str(sum(f(r, a) for r in xs)) for a in ARMS) + " |")
line("fixable (fixed)", [r for r in rows if r["fixable"]], fx)
line("hard: hide wrong (fixed)", [r for r in rows if r["hard"]], fx)
line("all overshadowed (fixed)", [r for r in rows if r["cat"] == "overshadowed"], fx)
for c in CONDS:
    line(f"{c} right drafts (broken)", [r for r in rows if r["cat"] == c and r["c0"]], bk)
line("mixed overshadowed (fixed)", [r for r in rows if r["cat"] == "mixed overshadowed"], fx)
line("mixed right (broken)", [r for r in rows if r["cat"] == "mixed right"], bk)
line("unknown target (changed)", [r for r in rows if r["cat"] == "unknown target"], lambda r, a: normalize(r["A"][a]) != normalize(r["orig"]))

wb, bb = within(rows, "boost (cross-fit)"); nb = sum(fx(r, "boost (cross-fit)") for r in rows if r["fixable"])
anyk = any(normalize(r["A"]["boost (cross-fit)"]) != normalize(r["orig"]) for r in rows)
vb = "PROMISING" if wb and anyk and nb >= 0.4 * nf else "NOT USEFUL" if (not anyk or nb < 0.2 * nf or not wb) else "IN BETWEEN"
wm, bm = within(rows, "move")
fix_m, fix_h = sum(fx(r, "move") for r in rows if r["fixable"]), sum(fx(r, "hide") for r in rows if r["fixable"])
imp_m, imp_h = bm["implied"][0], within(rows, "hide")[1]["implied"][0]
if nh < 10:
    vm = ("UNDERPOWERED -> PROMISING" if fix_m >= fix_h and imp_m < imp_h else
          "UNDERPOWERED -> NOT USEFUL" if fix_m < fix_h and imp_m >= imp_h else "UNDERPOWERED -> IN BETWEEN")
else:
    hm = sum(fx(r, "move") for r in rows if r["hard"])
    vm = "PROMISING" if wm and hm >= nh / 3 else "NOT USEFUL" if hm < 0.1 * nh else "IN BETWEEN"
P(f"\n**Pre-registered outcome: boost {vb}** (cross-fit {nb}/{nf}; breaks " + ", ".join(f"{c} {bb[c][0]}/{bb[c][1]}" for c in CONDS)
  + f"). **Move {vm}** (hard fixed {sum(fx(r, 'move') for r in rows if r['hard'])}/{nh}; fixable {fix_m} vs hide {fix_h}; implied breaks "
  f"{imp_m} vs hide {imp_h}; breaks " + ", ".join(f"{c} {bm[c][0]}/{bm[c][1]}" for c in CONDS) + ").")
F = [r for r in rows if r["fixable"]]
P(f"- move vs hide, paired on fixable: move fixes {sum(fx(r, 'move') and not fx(r, 'hide') for r in F)} that hide misses; "
  f"hide fixes {sum(fx(r, 'hide') and not fx(r, 'move') for r in F)} that move misses")
I_ = [r for r in rows if r["cat"] == "implied" and r["c0"]]
P(f"- move vs hide, paired on implied right drafts: move breaks {sum(bk(r, 'move') and not bk(r, 'hide') for r in I_)} that hide keeps; "
  f"hide breaks {sum(bk(r, 'hide') and not bk(r, 'move') for r in I_)} that move keeps")
P(f"- hard prompts, where hide lands: {dict(Counter('draft kept' if normalize(r['A']['hide']) == normalize(r['orig']) else 'other answer' for r in rows if r['hard']))}")
P(f"- time per prompt (6 decodes): mean {np.mean([RP[r['qid']]['seconds'] for r in rows]):.1f} s")
P("\nExamples (fixable):")
for r in F[:8]:
    P(f"- {r['user']!r}: draft {r['orig']!r}; " + "; ".join(f"{a} {r['A'][a]!r}" for a in ("hide", "move", "boost4", "boost8")))
P("\nImplied right drafts broken by move:")
for r in [r for r in I_ if bk(r, "move")][:5]:
    P(f"- {r['user']!r}: {r['orig']!r} -> move {r['A']['move']!r}; hide {r['A']['hide']!r}")
