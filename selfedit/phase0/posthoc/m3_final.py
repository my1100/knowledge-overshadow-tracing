"""Dev only: Phase 1 rule x Phase 2 edit, with the graded edit decoded (p11_m3.py graded).
Phase 2 edits:
  removal   M2: the chosen span removed from layer 0 for every later token
  graded    the chosen span scaled by alpha_att = (question's layer 0-15 read share of the span) / (answer's two-hop
            supply share of it), capped at 1: attention to it and its DeltaNet writes times alpha_att. If that leaves
            the draft token on top, the prompt is not edited. (Joint-candidate trials have no graded record: removal.)
Rules are compared on dev2 half A; half B and the dev groups are the check.
  python posthoc/m3_final.py > posthoc/m3_final.md
"""
import contextlib, glob, io, json, sys
from collections import Counter
import numpy as np
sys.path.insert(0, "posthoc"); sys.path.insert(0, ".")
with contextlib.redirect_stdout(io.StringIO()):
    import m3_decide as D
ok = D.ok

G = {}
for st in ("dev", "dev2"):
    for f in sorted(glob.glob(f"out_m3/graded_{st}.jsonl.shard*")):
        for l in open(f):
            g = json.loads(l); G[(g["qid"], g["name"])] = g
mism = sum(not g["first_matches_record"] for g in G.values())


def answer(r, c, edit):
    x = D.decide(r, c)
    if x is None:
        return r["orig"], False
    if edit == "removal" or x["name"] == "joint":
        return x["answer"], True
    gr = (x.get("graded") or [None] * 3)[2]
    if gr is None or gr["t"] == r["t_star"]:
        return r["orig"], False
    g = G.get((r["qid"], x["name"]))
    return (g["answer"], True) if g else (None, True)


def tally(rows, c, edit):
    o = Counter()
    for r in rows:
        a, e = answer(r, c, edit)
        if not e:
            continue
        o["edit"] += 1
        if a is None:
            o["missing"] += 1; continue
        c1 = ok(a, r)
        o["fixed"] += c1 and not r["c0"]; o["broken"] += r["c0"] and not c1
    return o


rng = np.random.default_rng(0)


def net(rows, c, edit, B=2000):
    d = []
    for r in rows:
        a, e = answer(r, c, edit)
        d.append(0 if not e or a is None else int(ok(a, r)) - int(r["c0"]))
    d = np.array(d, float)
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["target"], []).append(i)
    ts = sorted(by)
    bs = [100 * d[np.concatenate([by[t] for t in rng.choice(ts, len(ts))])].mean() for _ in range(B)]
    return 100 * d.mean(), np.percentile(bs, [2.5, 97.5])


RULES = ["M2", "M2 + joint", "indep = top token", "no indep"]
EDITS = ["removal", "graded"]
print("# M3: Phase 1 rule × Phase 2 edit (dev only, graded edit decoded)\n")
print(f"{len(G)} graded decodes; first token differs from the recorded graded top token for {mism} (should be 0).\n")
print("## dev (labelled groups): edited / fixed / broken\n")
grp = ("overshadowed", "right", "coincidence", "B", "E")
print("| rule | edit | " + " | ".join(f"{g} ({sum(r['cat'] == g for r in D.dev)})" for g in grp) + " |\n|---|---|" + "---|" * len(grp))
for rn in RULES:
    for e in EDITS:
        cells = []
        for g in grp:
            o = tally([r for r in D.dev if r["cat"] == g], D.RULES[rn], e)
            cells.append(f"{o['edit']} / {o['fixed']} / {o['broken']}" + (f" ({o['missing']} missing)" if o["missing"] else ""))
        print(f"| {rn} | {e} | " + " | ".join(cells) + " |")
for half in ("A", "B", "A+B"):
    rows = [r for r in D.dev2 if half == "A+B" or r["half"] == half]
    kn = [r for r in rows if r["cat"] in ("overshadowed", "right")]
    print(f"\n## dev2 half {half}: known-target n = {len(kn)} ({sum(r['cat'] == 'overshadowed' for r in kn)} overshadowed), "
          f"unknown-target n = {sum(r['cat'] == 'unknown target' for r in rows)}\n")
    print("| rule | edit | net per 100 known-target (95% CI) | overshadowed edited / fixed | right edited / broken | "
          "other wrong edited / fixed / broken | unknown target edited / fixed / broken |\n|---|---|---|---|---|---|---|")
    for rn in RULES:
        for e in EDITS:
            m, ci = net(kn, D.RULES[rn], e)
            t = {g: tally([r for r in rows if r["cat"] == g], D.RULES[rn], e) for g in ("overshadowed", "right", "other wrong", "unknown target")}
            print(f"| {rn} | {e} | {m:+.2f} ({ci[0]:+.2f} to {ci[1]:+.2f}) | {t['overshadowed']['edit']} / {t['overshadowed']['fixed']} | "
                  f"{t['right']['edit']} / {t['right']['broken']} | {t['other wrong']['edit']} / {t['other wrong']['fixed']} / {t['other wrong']['broken']} | "
                  f"{t['unknown target']['edit']} / {t['unknown target']['fixed']} / {t['unknown target']['broken']} |")

# graded on the gold partner (ceiling), dev overshadowed
ovd = [r for r in D.dev if r["cat"] == "overshadowed" and r.get("gold_P")]
fx_rem = sum(r["gold_P"]["changes"] and ok(r["gold_P"].get("answer"), r) for r in ovd)
fx_gr = 0
for r in ovd:
    gr = (r["gold_P"].get("graded") or [None] * 3)[2]
    if gr and gr["t"] != r["t_star"] and (g := G.get((r["qid"], "gold_P"))):
        fx_gr += ok(g["answer"], r)
print(f"\n## Ceiling (gold partner, dev overshadowed {len(ovd)}): removal fixes {fx_rem}, graded (α_att) fixes {fx_gr}.\n")
