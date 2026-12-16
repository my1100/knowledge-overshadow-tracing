"""part 5: offline simulation of M2 span/candidate choices (no removal passes): does R^ cover the gold subject,
do candidates hit the partner, the gold subject, question words? dev traces only."""
import sys, re
from collections import defaultdict
import numpy as np
sys.path.insert(0, "posthoc"); sys.path.insert(0, ".")
from icp_dev import load, user_region, shares, is_piece
from common import normalize
rs = [r for r in load("out_internal/trace.jsonl") if r["gold"].get("R") and r["bind_q"]]
grp = lambda r: ("overshadowed" if r["group"] in ("overshadowed", "enriched") else r["group"]) if r["src"] == "prov" else "context " + r["group"]
G = ["overshadowed", "right", "coincidence", "context B", "context E"]

def qsent(r, reg):
    q = []
    for t in reversed(reg):
        if any(c in r["tokens"][t] for c in ".!?\n") and q: break
        q.insert(0, t)
    return set(q)

def sim(r, piece, occ_text, cand_rule, r_two):
    reg = user_region(r); regs = set(reg); n = len(reg)
    b = shares(np.array(r["bind_q"])[0:4].sum(0), reg); s = shares(np.array(r["s2"]), reg); d = s - b
    med = float(np.median([r["pred"][t] for t in reg[1:]]))
    j = lambda t: t in regs and (t - 1) in regs and ((r["p_next"][t] or 0) >= 0.5 or r["pred"][t] > med or (piece and is_piece(r["tokens"][t])))
    def grow(seed, forbid=frozenset()):
        sp = [seed]
        while j(sp[0]) and sp[0] - 1 not in forbid: sp.insert(0, sp[0] - 1)
        while j(sp[-1] + 1) and sp[-1] + 1 not in forbid: sp.append(sp[-1] + 1)
        return sp
    seeds = sorted(reg, key=lambda i: d[i])
    R = set(grow(seeds[0]))
    if r_two:
        nxt = next(i for i in seeds if i not in R)
        R |= set(grow(nxt, frozenset(R)))
    spans = [sorted(R)]
    # other occurrences
    toks = r["tokens"]
    for sp0 in [x for x in spans]:
        runs, cur = [], [sp0[0]]
        for t in sp0[1:]:
            if t == cur[-1] + 1: cur.append(t)
            else: runs.append(cur); cur = [t]
        runs.append(cur)
        for run in runs:
            L = len(run)
            if occ_text:
                key = normalize("".join(toks[i] for i in run))
                if not key: continue
                for st in reg:
                    for L2 in range(max(1, L - 1), L + 2):
                        if all(x in regs for x in range(st, st + L2)) and normalize("".join(toks[i] for i in range(st, st + L2))) == key:
                            R |= set(range(st, st + L2))
            else:
                ids = [toks[i] for i in run]
                for st in reg:
                    if [toks[x] for x in range(st, st + L) if x < len(toks)] == ids: R |= set(range(st, st + L))
    cands, used = [], set(R)
    pool = [i for i in reg if i not in R and (cand_rule == "all" or b[i] < 1 / n)]
    for seed in sorted(pool, key=lambda i: -d[i]):
        if len(cands) == 2: break
        if seed in used: continue
        sp = grow(seed, frozenset(used))
        used |= set(sp)
        if cand_rule == "span-max" and max(b[i] for i in sp) >= 1 / n: continue
        if cand_rule == "span-mean" and np.mean([b[i] for i in sp]) >= 1 / n: continue
        cands.append(sp)
    return R, cands, qsent(r, reg)

CONF = {"M2 dev run (no piece, token-id copies)": (False, False, "all", False),
        "+ word pieces": (True, False, "all", False),
        "+ word pieces + text copies": (True, True, "all", False),
        "+ pieces + text copies + below-mean '?' reads": (True, True, "below-mean", False),
        "+ pieces + text copies + whole span below-mean": (True, True, "span-max", False),
        "+ pieces + text copies + span mean below-mean": (True, True, "span-mean", False)}
print("Per group: R^ covers all gold subject tokens / a candidate hits the partner / a candidate overlaps the gold subject / a candidate overlaps a question-sentence word (non-subject)\n")
print("| configuration | " + " | ".join(G) + " |"); print("|---|" + "---|" * len(G))
for nm, cfg in CONF.items():
    m = defaultdict(list)
    for r in rs:
        R, cands, q = sim(r, *cfg)
        Rg, P = set(r["gold"]["R"]), set(r["gold"].get("P", []))
        C = set().union(*map(set, cands)) if cands else set()
        g = grp(r)
        m[g].append((Rg <= R, bool(C & P) if P else np.nan, bool(C & Rg), bool(C & (q - Rg))))
    cell = lambda g: "/".join(f"{np.nanmean(x):.0%}" for x in zip(*m[g]))
    print(f"| {nm} | " + " | ".join(cell(g) for g in G) + " |")
