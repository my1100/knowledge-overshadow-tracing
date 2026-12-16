"""Dev only (p7 traces): subject-finder variants for M3. Gold spans used for scoring only.
For each seed score and span rule: exact (R^ == a gold subject run incl. copies by text), cover, purity, and
'qword' = the span contains a question-sentence token outside the gold subject.
"""
import sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "posthoc"); sys.path.insert(0, ".")
from icp_dev import load, question_sentence, shares, user_region, runs, is_piece

rs = [r for r in load("out_internal/trace.jsonl") if r["gold"].get("R") and r["bind_q"]]
grp = lambda r: {"enriched": "overshadowed"}.get(r["group"], r["group"])
G = ("overshadowed", "right", "coincidence", "B", "E")

# ---- where does each signal put its mass: subject / question words / partner / other
print("## Mean share of each signal by token class (overshadowed + right)\n")
print("| signal | subject | question words | partner | other |\n|---|---|---|---|---|")
acc = defaultdict(lambda: defaultdict(list))
for r in rs:
    if grp(r) not in ("overshadowed", "right"): continue
    reg = user_region(r); R = set(r["gold"]["R"]); P = set(r["gold"].get("P", [])); Q = set(question_sentence(r, reg)) - R
    bq = np.array(r["bind_q"]); sur = -np.log(np.clip(np.array([x or 1e-9 for x in r["p_next"]]), 1e-9, 1))
    sig = {f"bind bin {b} (layers {4*b}-{4*b+3})": bq[b] for b in range(16)}
    sig.update({"bind 0-15": bq[0:4].sum(0), "bind 16-63": bq[4:].sum(0), "s2": np.array(r["s2"]), "roll_q": np.array(r["roll_q"]),
                "early_q": np.array(r["early_q"]), "surprisal": sur, "bind 0-15 x surprisal": bq[0:4].sum(0) * sur})
    for n, v in sig.items():
        sh = shares(v, reg)
        acc[n]["R"].append(sh[list(R)].sum()); acc[n]["Q"].append(sh[list(Q)].sum()); acc[n]["P"].append(sh[list(P)].sum())
        acc[n]["O"].append(1 - sh[list(R | Q | P)].sum())
for n, d in acc.items():
    print(f"| {n} | {np.mean(d['R']):.2f} | {np.mean(d['Q']):.2f} | {np.mean(d['P']):.2f} | {np.mean(d['O']):.2f} |")


def seeds(r, reg):
    bq = np.array(r["bind_q"]); b = shares(bq[0:4].sum(0), reg); s2 = shares(np.array(r["s2"]), reg)
    sur = -np.log(np.clip(np.array([x or 1e-9 for x in r["p_next"]]), 1e-9, 1))
    out = {"M2: argmin(s2 − bind)": b - s2, "bind 0-15": b, "bind 0-15 × surprisal": b * sur,
           "(bind − s2) × surprisal": (b - s2) * sur, "bind 0-63 × surprisal": shares(bq.sum(0), reg) * sur,
           "roll_q × surprisal": shares(np.array(r["roll_q"]), reg) * sur, "early_q × surprisal": shares(np.array(r["early_q"]), reg) * sur}
    for b0, b1 in ((0, 2), (2, 4), (4, 8), (8, 16)):
        out[f"bind bins {b0}-{b1 - 1} × surprisal"] = shares(bq[b0:b1].sum(0), reg) * sur
    return out


def span_rules(r, reg):
    pred = np.array(r["pred"]); pn = np.array([x or 0.0 for x in r["p_next"]]); tok = r["tokens"]
    med = float(np.median(pred[reg[1:]])); pmed = float(np.median(pn[reg[1:]]))
    return {"M2: piece | p>=.5 | pred>med": lambda t: is_piece(tok[t]) or pn[t] >= 0.5 or pred[t] > med,
            "piece | (p>=.5 & pred>med)": lambda t: is_piece(tok[t]) or (pn[t] >= 0.5 and pred[t] > med),
            "piece | pred>med": lambda t: is_piece(tok[t]) or pred[t] > med,
            "piece | p>=.5": lambda t: is_piece(tok[t]) or pn[t] >= 0.5}


def grow(seed, regs, rule):
    j = lambda t: t in regs and (t - 1) in regs and rule(t)
    sp = [seed]
    while j(sp[0]): sp.insert(0, sp[0] - 1)
    while j(sp[-1] + 1): sp.append(sp[-1] + 1)
    return sp


seed_names = list(seeds(rs[0], user_region(rs[0])).keys()); rule_names = list(span_rules(rs[0], user_region(rs[0])).keys())
print("\n## Seed hit rate (seed token is a gold subject token)\n")
print("| seed | " + " | ".join(G) + " |\n|---|" + "---|" * len(G))
hit = defaultdict(lambda: defaultdict(list)); M = defaultdict(lambda: defaultdict(list))
for r in rs:
    g = grp(r)
    if g not in G: continue
    reg = user_region(r); regs = set(reg); R = set(r["gold"]["R"]); Q = set(question_sentence(r, reg)) - R
    gruns = runs(r["gold"]["R"]); sd = seeds(r, reg); rl = span_rules(r, reg)
    for sn, v in sd.items():
        seed = max(reg, key=lambda i: v[i]); hit[sn][g].append(seed in R)
        for rn, rule in rl.items():
            sp = grow(seed, regs, rule)
            M[(sn, rn)][g + ":exact"].append(any(sp == x for x in gruns))
            M[(sn, rn)][g + ":qword"].append(bool(set(sp) & Q))
            M[(sn, rn)][g + ":pur"].append(len(set(sp) & R) / len(sp))
for sn in seed_names:
    print(f"| {sn} | " + " | ".join(f"{np.mean(hit[sn][g]):.0%}" for g in G) + " |")
print("\n## Span: exact gold run / contains a question word (per group)\n")
print("| seed | span rule | " + " | ".join(G) + " |\n|---|---|" + "---|" * len(G))
for sn in seed_names:
    for rn in rule_names:
        print(f"| {sn} | {rn} | " + " | ".join(f"{np.mean(M[(sn, rn)][g + ':exact']):.0%} / {np.mean(M[(sn, rn)][g + ':qword']):.0%}" for g in G) + " |")
