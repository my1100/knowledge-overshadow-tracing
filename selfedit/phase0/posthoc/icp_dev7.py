"""part 7: subject completion options (offline, dev traces). R covers gold / R takes a question word / a candidate overlaps
gold subject / a candidate hits partner / a candidate takes a question word"""
import sys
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
def run(r, rmode):
    reg = user_region(r); regs = set(reg); n = len(reg); toks = r["tokens"]
    b = shares(np.array(r["bind_q"])[0:4].sum(0), reg); s = shares(np.array(r["s2"]), reg); d = s - b
    med = float(np.median([r["pred"][t] for t in reg[1:]]))
    lexj = lambda t: (r["p_next"][t] or 0) >= 0.5 or r["pred"][t] > med or is_piece(toks[t])
    seed = min(reg, key=lambda i: d[i])
    def grow(seed, f, forbid=frozenset()):
        j = lambda t: t in regs and (t - 1) in regs and f(t)
        sp = [seed]
        while j(sp[0]) and sp[0] - 1 not in forbid: sp.insert(0, sp[0] - 1)
        while j(sp[-1] + 1) and sp[-1] + 1 not in forbid: sp.append(sp[-1] + 1)
        return sp
    if rmode == "R2":   # neighbours the question binds more than the answer uses
        fR = lambda t: lexj(t) or (b[t] > 1 / n and d[t] < 0)
    elif rmode == "R3":
        fR = lambda t: lexj(t) or b[t] > 0.5 * b[seed]
    else:
        fR = lexj
    # for R2/R3 the neighbour test applies to the token being added: check both directions symmetric by testing t and t-1
    def growR(seed):
        sp = [seed]
        while (sp[0] - 1) in regs and (fR(sp[0]) or (rmode in ("R2", "R3") and fR(sp[0] - 1) and not lexj(sp[0]))): sp.insert(0, sp[0] - 1)
        while (sp[-1] + 1) in regs and fR(sp[-1] + 1): sp.append(sp[-1] + 1)
        return sp
    R = set(growR(seed))
    def copies(R):
        R = set(R); runs, cur = [], []
        for t in sorted(R):
            if cur and t == cur[-1] + 1: cur.append(t)
            else:
                if cur: runs.append(cur)
                cur = [t]
        if cur: runs.append(cur)
        for rn in runs:
            key = normalize("".join(toks[i] for i in rn)); L = len(rn)
            if not key: continue
            for st in reg:
                for L2 in range(max(1, L - 1), L + 2):
                    if all(x in regs for x in range(st, st + L2)) and normalize("".join(toks[i] for i in range(st, st + L2))) == key:
                        R |= set(range(st, st + L2))
        return R
    R = copies(R)
    def cands_of(R):
        cands, used = [], set(R)
        for sd in sorted([i for i in reg if i not in R], key=lambda i: -d[i]):
            if len(cands) == 2: break
            if sd in used: continue
            sp = grow(sd, lexj, frozenset(used)); used |= set(sp)
            if np.mean([b[i] for i in sp]) >= 1 / n: continue
            cands.append(sp)
        return cands
    cands = cands_of(R)
    if rmode == "merge":   # a candidate touching the subject is more of the subject
        for _ in range(3):
            adj = [c for c in cands if (min(c) - 1) in R or (max(c) + 1) in R]
            if not adj: break
            for c in adj: R |= set(c)
            R = copies(R); cands = cands_of(R)
    return R, cands, qsent(r, reg)
print("| subject completion | " + " | ".join(G) + " |"); print("|---|" + "---|" * len(G))
for nm in ("lexical (planned)", "R2", "R3", "merge"):
    m = defaultdict(list)
    for r in rs:
        R, cands, q = run(r, nm)
        Rg, P = set(r["gold"]["R"]), set(r["gold"].get("P", []))
        C = set().union(*map(set, cands)) if cands else set()
        m[grp(r)].append((Rg <= R, bool(R & (q - Rg)), bool(C & Rg), bool(C & P) if P else np.nan, bool(C & (q - Rg))))
    print(f"| {nm} | " + " | ".join("/".join(f"{np.nanmean(x):.0%}" if not np.all(np.isnan(np.array(x, float))) else "–" for x in zip(*m[g])) for g in G) + " |")
print("\ncells: R covers gold subject / R takes a question word / candidate overlaps subject / candidate hits partner / candidate takes a question word")
