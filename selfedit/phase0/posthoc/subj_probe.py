"""Dev only: choose the subject span counterfactually (p14_subject.py probe) and re-run M3's decision with it.
Subject rules (b = the span's share of the '?' token's layer 0-15 reads; ret = probability the span-removed distribution
keeps on the clean top-10 answer tokens, relative to the clean distribution's own top-10 mass):
  M2          M2's subject span (seed on one token, grown, copies)                 [M3 as tested]
  b×ret       argmax over probed spans (top-4 read units, each also merged with a neighbour) of b × ret
  b×ret units the same over the 4 units only
  keep-type   the most-read unit whose removal keeps at least half of the clean top-10 mass (else M2)
  M2 unless   M2's span unless its removal loses the answer type (ret < 0.5); then b×ret
M3 decision re-run with the chosen subject: LLR = log p(t*|subject removed) − log p(t*|candidate removed) from the
recorded removals; independence = the draft stays top without the subject; candidates = M2's (out_m3 records) minus any
overlapping the new subject; graded edit outcome from out_m3/graded_*. Text check 'stated' kept as recorded (approximation).
  python posthoc/subj_probe.py > posthoc/subj_probe.md
"""
import contextlib, glob, io, json, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "posthoc"); sys.path.insert(0, ".")
with contextlib.redirect_stdout(io.StringIO()):
    import m3_final as F
D = F.D; ok = D.ok

PR = {}
for st in ("dev", "dev2"):
    for f in sorted(glob.glob(f"out_subj/{st}.jsonl.shard*")):
        for l in open(f):
            x = json.loads(l); PR[x["qid"]] = x


def spans_of(p):
    return [s for s in p["spans"] if not s.get("dup")]


def rel_ret(p, s):
    return s["ret10"] / max(1e-9, p["ret10_clean"])


def choose(p, rule):
    sp = {tuple(s["pos"]): s for s in spans_of(p)}
    m2 = next(s for s in p["spans"] if s["kind"] == "m2R")
    m2 = sp.get(tuple(m2["pos"]), m2)
    cand = [s for s in spans_of(p) if s["kind"] in ("unit", "merge_l", "merge_r")]
    units = [s for s in cand if s["kind"] == "unit"]
    if rule == "M2":
        return m2
    if rule == "b×ret":
        return max(cand, key=lambda s: s["b"] * rel_ret(p, s))
    if rule == "b×ret units":
        return max(units, key=lambda s: s["b"] * rel_ret(p, s))
    if rule == "keep-type":
        ks = [s for s in sorted(units, key=lambda s: -s["b"]) if rel_ret(p, s) >= 0.5]
        return ks[0] if ks else m2
    if rule == "M2 unless":
        return m2 if rel_ret(p, m2) >= 0.5 else max(cand, key=lambda s: s["b"] * rel_ret(p, s))
    raise ValueError(rule)


RULES = ["M2", "b×ret", "b×ret units", "keep-type", "M2 unless"]


def m3(r, R):
    """M3's decision and answer with subject span R (probe record); None = not edited"""
    if r["stated"] or not R["keeps"]:
        return None
    Rset = set(R["pos"])
    el = [x for x in r["trials"] if x["name"] != "joint" and x["changes"] and not x["copy"] and not (set(x["pos"]) & Rset)
          and R["lp_star"] - x["lpS"] > 0]
    if not el:
        return None
    b = max(el, key=lambda x: R["lp_star"] - x["lpS"])
    g = (b.get("graded") or [None] * 3)[2]
    if g is None or g["t"] == r["t_star"]:
        return None
    gd = F.G.get((r["qid"], b["name"]))
    return gd["answer"] if gd else None


rows = [(r, PR[r["qid"]]) for r in D.dev + D.dev2 if r["qid"] in PR]
miss = len(D.dev) + len(D.dev2) - len(rows)
bad = sum(PR[r["qid"]]["t_star"] != r["t_star"] for r, _ in rows)
print(f"# Counterfactual subject span (dev only)\n\n{len(rows)} prompts with probe records ({miss} missing); first answer token "
      f"differs from the M3 records on {bad}.\n")
# --- regression: rule M2 must reproduce M3 offline
same = sum((m3(r, choose(p, "M2")) is not None) == (F.answer(r, D.RULES["indep = top token"], "graded")[1]) for r, p in rows)
print(f"Regression: rule 'M2' reproduces M3's edit decision on {same}/{len(rows)} prompts.\n")

print("## Subject span vs gold\n")
G = ("overshadowed", "right", "coincidence", "B", "E")
print("| rule | " + " | ".join(f"dev {g} exact / no overlap" for g in G) + " | dev2 overshadowed exact | dev2 right exact |")
print("|---|" + "---|" * (len(G) + 2))
for rule in RULES:
    cells = []
    for st, g in [("dev", g) for g in G] + [("dev2", "overshadowed"), ("dev2", "right")]:
        xs = [(r, p) for r, p in rows if p["set"] == st and r["cat"] == g and p["gold_R"]]
        ex = [set(choose(p, rule)["pos"]) == set(p["gold_R"]) for r, p in xs]
        wr = [not (set(choose(p, rule)["pos"]) & set(p["gold_R"])) for r, p in xs]
        cells.append(f"{np.mean(ex):.0%} / {np.mean(wr):.0%}" if st == "dev" else f"{np.mean(ex):.0%}")
    print(f"| {rule} | " + " | ".join(cells) + " |")

print("\n## M3 decision with each subject rule: dev fixed / broken (edited)\n")
print("| rule | " + " | ".join(G) + " |\n|---|" + "---|" * len(G))
for rule in RULES:
    cells = []
    for g in G:
        xs = [(r, p) for r, p in rows if p["set"] == "dev" and r["cat"] == g]
        fx = bk = ed = 0
        for r, p in xs:
            a = m3(r, choose(p, rule))
            if a is None:
                continue
            ed += 1; c1 = ok(a, r); fx += c1 and not r["c0"]; bk += r["c0"] and not c1
        cells.append(f"{fx} / {bk} ({ed})")
    print(f"| {rule} | " + " | ".join(cells) + " |")
gold_rule = lambda p: next((s for s in spans_of(p) if s["kind"] == "gold"), None) or choose(p, "M2")
fx = sum(ok(a, r) and not r["c0"] for r, p in rows if p["set"] == "dev" and r["cat"] == "overshadowed" and (a := m3(r, gold_rule(p))))
print(f"\nGold subject (ceiling): dev overshadowed fixed {fx}.\n")

rng = np.random.default_rng(0)


def net(xs, rule, B=2000):
    d = []
    for r, p in xs:
        a = m3(r, choose(p, rule))
        d.append(0 if a is None else int(ok(a, r)) - int(r["c0"]))
    d = np.array(d, float)
    by = defaultdict(list)
    for i, (r, p) in enumerate(xs):
        by[r["target"]].append(i)
    ts = sorted(by)
    bs = [100 * d[np.concatenate([by[t] for t in rng.choice(ts, len(ts))])].mean() for _ in range(B)]
    return 100 * d.mean(), np.percentile(bs, [2.5, 97.5]), int((d > 0).sum()), int((d < 0).sum())


for half in ("A", "B", "A+B"):
    xs = [(r, p) for r, p in rows if p["set"] == "dev2" and (half == "A+B" or r["half"] == half)]
    kn = [(r, p) for r, p in xs if r["cat"] in ("overshadowed", "right")]
    print(f"\n## dev2 half {half}: known-target n = {len(kn)}\n")
    print("| rule | net per 100 (95% CI) | fixed / broken | unknown-target edited / fixed / broken |\n|---|---|---|---|")
    for rule in RULES:
        m, ci, fx, bk = net(kn, rule)
        uk = [(r, p) for r, p in xs if r["cat"] == "unknown target"]
        ue = [(r, m3(r, choose(p, rule))) for r, p in uk]
        ue = [(r, a) for r, a in ue if a is not None]
        print(f"| {rule} | {m:+.2f} ({ci[0]:+.2f} to {ci[1]:+.2f}) | {fx} / {bk} | {len(ue)} / "
              f"{sum(ok(a, r) and not r['c0'] for r, a in ue)} / {sum(r['c0'] and not ok(a, r) for r, a in ue)} |")

# extra compute per prompt
n_probe = np.mean([len(spans_of(p)) for _, p in rows])
print(f"\nProbed spans per prompt (each one removal pass): {n_probe:.1f}.")
