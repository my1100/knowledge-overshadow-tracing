"""Re-pointing and subject boost, Stage 1 (PREREG_M3SQ.md "Re-pointing and subject boost, Stage 1"). Qwen3.5-9B dev.
  python posthoc/repoint_eval.py > out_repoint/report.md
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
R, OLD, W, H50 = load("out_repoint/results.jsonl.shard*"), load("out_prot/results.jsonl.shard*"), load("out_whole/results.jsonl.shard*"), load("out_hide50/results.jsonl.shard*")
rows = []
for q, r in R.items():
    it = I[q]; r["it"], r["aliases"], r["fold"] = it, it["aliases"], fold_of(it["target"])
    r["orig"] = OLD[q]["orig"]
    r["c0"] = ok(r["orig"], it["aliases"])
    if it["family"] == "MIXED_DEV":
        pa = alias_match(r["orig"], it["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
        r["cat"] = "mixed right" if r["c0"] else "mixed overshadowed" if pa else "mixed other wrong"
    else:
        r["cat"] = CAT[q]
    h = H50.get(q)
    r["fixable"] = r["cat"] == "overshadowed" and not r["c0"] and bool(h) and ok(h["conds"].get("rewrite", {}).get("answer"), it["aliases"])
    r["hard"] = r["fixable"] and not ok(h["conds"].get("name hidden", {}).get("answer"), it["aliases"])
    r["A"] = dict(r["arms"]); r["A"]["M3-SQ-W"] = W[q]["M3W"]
    if h:
        r["A"]["name hidden (all layers)"] = h["conds"].get("name hidden", {}).get("answer") or r["orig"]
    rows.append(r)
P = print
same = sum(normalize(r["draft"]) == normalize(r["orig"]) for r in rows)
P(f"# Re-pointing and subject boost, Stage 1 (Qwen3.5-9B dev, exact spans, no decision step)\n\n- {len(rows)} prompts; draft of this run equals "
  f"the recorded draft on {same}; fixable {sum(r['fixable'] for r in rows)}, hard {sum(r['hard'] for r in rows)}; spans found: subject "
  f"{sum(r['nS'] > 0 for r in rows)}, overshadower {sum(r['nO'] > 0 for r in rows)}")
CONDS = ("right", "stated B", "stated E", "implied")
def brk(rs, arm, c):
    xs = [r for r in rs if r["cat"] == c and r["c0"]]
    return sum(not ok(r["A"][arm], r["aliases"]) for r in xs), len(xs)
def fixes(rs, arm, sel="fixable"):
    return sum(ok(r["A"][arm], r["aliases"]) for r in rs if r[sel])
# cross-fit boost
pick = {}
for f in (0, 1):
    tr, te = [r for r in rows if r["fold"] != f], [r for r in rows if r["fold"] == f]
    best = None
    for k in ("boost2", "boost4", "boost8"):
        b = {c: brk(tr, k, c) for c in CONDS}
        okk = b["implied"][0] <= 0.05 * b["implied"][1] and all(b[c][0] <= 0.02 * b[c][1] for c in ("right", "stated B", "stated E"))
        n = fixes(tr, k)
        P(f"- fold {f} training, {k}: fixes {n}; breaks " + ", ".join(f"{c} {b[c][0]}/{b[c][1]}" for c in CONDS) + ("" if okk else " (fails limits)"))
        if okk and (best is None or n > best[0]):
            best = (n, k)
    pick[f] = best[1] if best else None
    P(f"- fold {f}: chosen {pick[f]}")
    for r in te:
        r["A"]["boost (cross-fit)"] = r["A"][pick[f]] if pick[f] else r["orig"]
ARMS = ["hide_attn", "name hidden (all layers)", "move", "boost2", "boost4", "boost8", "boost (cross-fit)", "boostD4", "M3-SQ-W"]
P("\n| row | n | " + " | ".join(ARMS) + " |\n|" + "---|" * (len(ARMS) + 2))
def line(lab, xs, f):
    P(f"| {lab} | {len(xs)} | " + " | ".join(str(sum(f(r, a) for r in xs if a in r["A"])) for a in ARMS) + " |")
fx = lambda r, a: ok(r["A"][a], r["aliases"]); bk = lambda r, a: not ok(r["A"][a], r["aliases"])
line("fixable (fixed)", [r for r in rows if r["fixable"]], fx)
line("hard: name hiding fails (fixed)", [r for r in rows if r["hard"]], fx)
line("all overshadowed, wrong draft (fixed)", [r for r in rows if r["cat"] == "overshadowed" and not r["c0"]], fx)
for c in CONDS + ("coincidence",):
    line(f"{c} right drafts (broken)", [r for r in rows if r["cat"] == c and r["c0"]], bk)
line("mixed overshadowed (fixed)", [r for r in rows if r["cat"] == "mixed overshadowed"], fx)
line("mixed right (broken)", [r for r in rows if r["cat"] == "mixed right"], bk)
line("unknown target (changed)", [r for r in rows if r["cat"] == "unknown target"], lambda r, a: normalize(r["A"][a]) != normalize(r["orig"]))
nf, nh = sum(r["fixable"] for r in rows), sum(r["hard"] for r in rows)
def within(a):
    b = {c: brk(rows, a, c) for c in CONDS}
    return b["implied"][0] <= 0.05 * b["implied"][1] and all(b[c][0] <= 0.02 * b[c][1] for c in ("right", "stated B", "stated E")), b
w, b = within("boost (cross-fit)"); nb = fixes(rows, "boost (cross-fit)")
vb = "PROMISING" if w and nb >= 0.4 * nf else "NOT USEFUL" if (not w or nb < 0.2 * nf) else "IN BETWEEN"
wm, bm = within("move"); nm = fixes(rows, "move", "hard")
vm = "PROMISING" if wm and nm >= nh / 3 else "IN BETWEEN" if nm > 0 else "NOT USEFUL"
P(f"\n**Pre-registered outcome: boost {vb}** (cross-fit fixes {nb}/{nf}; breaks " + ", ".join(f"{c} {b[c][0]}/{b[c][1]}" for c in CONDS)
  + f"). **Move {vm}** (hard fixed {nm}/{nh}; breaks " + ", ".join(f"{c} {bm[c][0]}/{bm[c][1]}" for c in CONDS) + ").")
P(f"- attention-only reach: hide_attn fixes {fixes(rows, 'hide_attn')} vs name hidden in all layers {fixes(rows, 'name hidden (all layers)')} of {nf} fixable")
P(f"- time per prompt (7 decodes): mean {np.mean([r['seconds'] for r in rows]):.1f} s")
ex = [r for r in rows if r["fixable"]][:6]
P("\nExamples (fixable):")
for r in ex:
    P(f"- {r['it']['user']!r}: draft {r['orig']!r}; " + "; ".join(f"{a} {r['A'][a]!r}" for a in ("hide_attn", "move", "boost4", "boost8", "boostD4")))
ib = [r for r in rows if r["cat"] == "implied" and r["c0"] and not ok(r["A"]["boost8"], r["aliases"])][:5]
P("\nImplied right drafts broken by boost8:")
for r in ib:
    P(f"- {r['it']['user']!r}: {r['orig']!r} -> {r['A']['boost8']!r}")
