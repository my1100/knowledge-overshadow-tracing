"""part 3: subject growth from the '?' seed; partner growth with internal subject; dev traces only"""
import sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "posthoc")
from icp_dev import load, user_region, runs, shares, is_piece

rs = [r for r in load("out_internal/trace.jsonl") if r["gold"].get("R") and r["bind_q"]]
grp = lambda r: ("overshadowed" if r["group"] in ("overshadowed", "enriched") else r["group"]) if r["src"] == "prov" else "context " + r["group"]
lex = lambda r, t: is_piece(r["tokens"][t]) or (r["p_next"][t] or 0) >= 0.5

def grow(seed, regs, f, forbid=frozenset()):
    j = lambda t: t in regs and (t - 1) in regs and f(t)
    sp = [seed]
    while j(sp[0]) and sp[0] - 1 not in forbid: sp.insert(0, sp[0] - 1)
    while j(sp[-1] + 1) and sp[-1] + 1 not in forbid: sp.append(sp[-1] + 1)
    return sp

R_OPTS = {
 "p_next>=0.5 or pred>median (no tokenizer cue)": lambda r, t, c: (r["p_next"][t] or 0) >= 0.5 or r["pred"][t] > c["med"],
 "lexical": lambda r, t, c: lex(r, t),
 "lexical or pred>median": lambda r, t, c: lex(r, t) or r["pred"][t] > c["med"],
 "lexical or ?-share>mean": lambda r, t, c: lex(r, t) or c["b"][t] > 1 / c["n"],
 "lexical or (?-share>mean and pred>median)": lambda r, t, c: lex(r, t) or (c["b"][t] > 1 / c["n"] and r["pred"][t] > c["med"]),
 "lexical or (?-share>mean and s2-share>mean)": lambda r, t, c: lex(r, t) or (c["b"][t] > 1 / c["n"] and c["s"][t] > 1 / c["n"]),
 "lexical or ?-share > half seed's": lambda r, t, c: lex(r, t) or c["b"][t] > 0.5 * c["b"][c["seed"]],
}
P_OPTS = {
 "p_next>=0.5 or pred>median (no tokenizer cue)": lambda r, t, c: (r["p_next"][t] or 0) >= 0.5 or r["pred"][t] > c["med"],
 "lexical": lambda r, t, c: lex(r, t),
 "lexical or pred>median": lambda r, t, c: lex(r, t) or r["pred"][t] > c["med"],
 "lexical or (score>0 and s2-share>mean)": lambda r, t, c: lex(r, t) or (c["s"][t] - c["b"][t] > 0 and c["s"][t] > 1 / c["n"]),
 "lexical or score > half seed's": lambda r, t, c: lex(r, t) or (c["s"][t] - c["b"][t]) > 0.5 * (c["s"][c["seed"]] - c["b"][c["seed"]]),
 "lexical or s2-share > half seed's": lambda r, t, c: lex(r, t) or c["s"][t] > 0.5 * c["s"][c["seed"]],
}
G = ["overshadowed", "right", "coincidence", "context B", "context E"]
print("## Subject growth from the '?' seed (gold run containing the seed; miss = seed outside subject counts 0)\n")
print("| rule | " + " | ".join(f"{g} exact/cover/purity" for g in G) + " | mean len |")
print("|---|" + "---|" * (len(G) + 1))
for nm, f in R_OPTS.items():
    m = defaultdict(list); ln = []
    for r in rs:
        reg = user_region(r); regs = set(reg); n = len(reg)
        b = shares(np.array(r["bind_q"])[0:4].sum(0), reg); s = shares(np.array(r["s2"]), reg)
        seed = max(reg, key=lambda i: b[i])
        c = {"b": b, "s": s, "n": n, "seed": seed, "med": float(np.median([r["pred"][t] for t in reg[1:]]))}
        sp = grow(seed, regs, lambda t: f(r, t, c)); ln.append(len(sp))
        run = next((x for x in runs(r["gold"]["R"]) if seed in x), None)
        g = grp(r)
        if run is None:
            m[g].append((0, 0, 0)); continue
        i = len(set(sp) & set(run)); m[g].append((sp == run, i / len(run), i / len(sp)))
    print(f"| {nm} | " + " | ".join("/".join(f"{v:.0%}" for v in np.mean(m[g], 0)) for g in G) + f" | {np.mean(ln):.1f} |")

print("\n## Partner growth (overshadowed; internal subject = lexical growth from '?' seed, excluded; seed = top score; scored when seed in partner)\n")
print("| rule | seed in partner | exact | cover | purity | mean len | spills into question sentence |")
print("|---|---|---|---|---|---|---|")
for nm, f in P_OPTS.items():
    m = defaultdict(list)
    for r in rs:
        if grp(r) != "overshadowed": continue
        reg = user_region(r); regs = set(reg); n = len(reg)
        b = shares(np.array(r["bind_q"])[0:4].sum(0), reg); s = shares(np.array(r["s2"]), reg)
        rs_ = max(reg, key=lambda i: b[i])
        Rh = set(grow(rs_, regs, lambda t: lex(r, t)))
        seed = max([i for i in reg if i not in Rh], key=lambda i: s[i] - b[i])
        P = set(r["gold"].get("P", []))
        m["hit"].append(seed in P)
        if seed not in P: continue
        c = {"b": b, "s": s, "n": n, "seed": seed, "med": float(np.median([r["pred"][t] for t in reg[1:]]))}
        sp = grow(seed, regs, lambda t: f(r, t, c), frozenset(Rh))
        run = next(x for x in runs(sorted(P)) if seed in x)
        i = len(set(sp) & set(run))
        q = []
        for t in reversed(reg):
            if any(ch in r["tokens"][t] for ch in ".!?\n") and q: break
            q.insert(0, t)
        m["x"].append(sp == run); m["c"].append(i / len(run)); m["p"].append(i / len(sp)); m["l"].append(len(sp))
        m["q"].append(bool(set(sp) & set(q)))
    print(f"| {nm} | {np.mean(m['hit']):.0%} | {np.mean(m['x']):.0%} | {np.mean(m['c']):.0%} | {np.mean(m['p']):.0%} | {np.mean(m['l']):.1f} | {np.mean(m['q']):.0%} |")
