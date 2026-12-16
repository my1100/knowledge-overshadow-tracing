"""Dev-only diagnostics for M2 (p9_icp.py), on the p7 mechanism-check traces (same dev examples, gold spans).
Measures (1) how well each span-growth rule rebuilds the gold subject / partner from an internal seed, and
(2) which single-pass signal ranks the partner first among non-subject tokens without ranking question
(relation) words first. Gold spans and the question sentence are used for scoring only.

  python posthoc/icp_dev.py --trace out_internal/trace.jsonl --out posthoc/icp_dev.md
"""
import argparse
import glob
import json
from collections import defaultdict

import numpy as np


def load(path):
    rs, seen = [], set()
    for f in sorted(glob.glob(path + ".shard*")):
        for l in open(f):
            r = json.loads(l)
            if r["qid"] not in seen:
                seen.add(r["qid"]); rs.append(r)
    return rs


def user_region(r):
    return [i for i, (s, e) in enumerate(r["offs"]) if s >= r["r0"] and i < r["qend"] and e > s]


def runs(idx):
    idx = sorted(idx)
    out, cur = [], []
    for i in idx:
        if cur and i == cur[-1] + 1:
            cur.append(i)
        else:
            if cur:
                out.append(cur)
            cur = [i]
    if cur:
        out.append(cur)
    return out


def question_sentence(r, reg):
    """eval only: user tokens after the last sentence break before the final '?'"""
    q = []
    for i in reversed(reg):
        tok = r["tokens"][i]
        if any(c in tok for c in ".!?\n") and q:
            break
        q.insert(0, i)
    return q


def is_piece(tok):
    return bool(tok) and not tok[0].isspace() and tok[0].isalnum()


RULES = {
    "median pred (M2)": lambda r, t, ctx: r["pred"][t] > ctx["med"],
    "pred>=0.12 or p>=0.5 (M)": lambda r, t, ctx: r["pred"][t] >= 0.12 or (r["p_next"][t] or 0) >= 0.5,
    "p_next>=0.5": lambda r, t, ctx: (r["p_next"][t] or 0) >= 0.5,
    "word piece": lambda r, t, ctx: is_piece(r["tokens"][t]),
    "word piece or p_next>=0.5": lambda r, t, ctx: is_piece(r["tokens"][t]) or (r["p_next"][t] or 0) >= 0.5,
    "word piece or p_next > median": lambda r, t, ctx: is_piece(r["tokens"][t]) or (r["p_next"][t] or 0) > ctx["pmed"],
    "pred>median and p_next>median": lambda r, t, ctx: r["pred"][t] > ctx["med"] and (r["p_next"][t] or 0) > ctx["pmed"],
    "word piece or (pred>median and p_next>median)": lambda r, t, ctx: is_piece(r["tokens"][t]) or (
        r["pred"][t] > ctx["med"] and (r["p_next"][t] or 0) > ctx["pmed"]),
}


def grow(r, seed, regs, rule, ctx, forbid=frozenset()):
    j = lambda t: t in regs and (t - 1) in regs and rule(r, t, ctx)
    sp = [seed]
    while j(sp[0]) and sp[0] - 1 not in forbid:
        sp.insert(0, sp[0] - 1)
    while j(sp[-1] + 1) and sp[-1] + 1 not in forbid:
        sp.append(sp[-1] + 1)
    return sp


def shares(v, reg):
    v = np.clip(np.asarray(v, float), 0, None)
    out = np.zeros_like(v)
    tot = v[reg].sum()
    if tot > 0:
        out[reg] = v[reg] / tot
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="out_internal/trace.jsonl")
    ap.add_argument("--out", default="posthoc/icp_dev.md")
    a = ap.parse_args()
    rs = [r for r in load(a.trace) if r["gold"].get("R") and r["bind_q"]]
    grp = lambda r: ("overshadowed" if r["group"] in ("overshadowed", "enriched") else r["group"]) if r["src"] == "prov" \
        else "context " + r["group"]
    L = ["# M2 dev diagnostics on the mechanism-check traces\n", f"{len(rs)} prompts with a gold subject.\n"]

    # ---- pred / p_next distributions: name-internal vs boundary
    inside, boundary, pin, pbd = [], [], [], []
    for r in rs:
        reg = user_region(r)
        names = [run for k in ("R", "P") for run in runs(r["gold"].get(k, []))]
        internal = {t for run in names for t in run[1:]}
        for t in reg[1:]:
            (inside if t in internal else boundary).append(r["pred"][t])
            (pin if t in internal else pbd).append(r["p_next"][t] or 0)
    q = lambda x: " / ".join(f"{np.quantile(x, p):.2f}" for p in (0.1, 0.25, 0.5, 0.75, 0.9))
    L += ["## Join signals: name-internal tokens vs all other user tokens\n",
          "quantiles 10/25/50/75/90%\n", "| signal | name-internal | other |", "|---|---|---|",
          f"| pred (early read share of predecessor) | {q(inside)} | {q(boundary)} |",
          f"| p_next (model predicted the token) | {q(pin)} | {q(pbd)} |",
          f"\nn internal = {len(inside)}, other = {len(boundary)}\n"]

    # ---- span rules
    L += ["## Span growth: rebuilding the gold run that contains the seed\n",
          "Subject seed = token the '?' reads most (layers 0-15). Partner seed = the gold partner token with the "
          "highest two-hop supply (oracle seed: isolates the growth rule). exact = span equals the gold run.\n",
          "| rule | subject exact | subject cover | subject purity | partner exact | partner cover | partner purity |",
          "|---|---|---|---|---|---|---|"]
    best_rule = None
    for name, rule in RULES.items():
        m = defaultdict(list)
        for r in rs:
            reg = user_region(r); regs = set(reg)
            ctx = {"med": float(np.median([r["pred"][t] for t in reg[1:]])),
                   "pmed": float(np.median([r["p_next"][t] or 0 for t in reg[1:]]))}
            bq = np.array(r["bind_q"])[0:4].sum(0)
            for key, seed in (("R", max(reg, key=lambda i: bq[i])),
                              ("P", max(r["gold"]["P"], key=lambda i: r["s2"][i]) if r["gold"].get("P") else None)):
                if seed is None:
                    continue
                run = next((x for x in runs(r["gold"][key]) if seed in x), None)
                if run is None:
                    m[key + "x"].append(0); m[key + "c"].append(0); m[key + "p"].append(0)
                    continue
                sp = grow(r, seed, regs, rule, ctx)
                inter = len(set(sp) & set(run))
                m[key + "x"].append(sp == run); m[key + "c"].append(inter / len(run)); m[key + "p"].append(inter / len(sp))
        L.append(f"| {name} | " + " | ".join(f"{np.mean(m[k]):.0%}" for k in ("Rx", "Rc", "Rp", "Px", "Pc", "Pp")) + " |")

    # ---- candidate signals (gold subject excluded: isolates the ranking)
    def signals(r, reg):
        bq = np.array(r["bind_q"])[0:4].sum(0)
        S = np.array(r["s_bins"])
        s2 = np.array(r["s2"])
        late, mid = S[8:16].sum(0), S[4:8].sum(0)
        b, sh2, shl = shares(bq, reg), shares(s2, reg), shares(late, reg)
        return {"two-hop supply s2 (M, M2)": s2, "direct supply, layers 32-63": late,
                "direct supply, layers 16-31": mid, "direct supply, all": S.sum(0),
                "s2 share − '?' read share": sh2 - b, "late share − '?' read share": shl - b,
                "s2 × (1 − '?' share/max)": s2 * (1 - bq / max(bq[reg].max(), 1e-9))}
    names = list(signals(rs[0], user_region(rs[0])).keys())
    L += ["\n## Candidate ranking with the gold subject excluded\n",
          "top1/top2 P = the highest / two highest non-subject tokens include a partner token (overshadowed). "
          "rel@2 = a question-sentence (relation) word is among the top two (all prompts). ans@2 = the stated answer "
          "entity is in the top two (context prompts).\n",
          "| signal | top1 P, overshadowed | top2 P, overshadowed | top2 P, right | rel@2 overshadowed | rel@2 right | rel@2 coincidence | ans@2 context B/E |",
          "|---|---|---|---|---|---|---|---|"]
    for nm in names:
        m = defaultdict(list)
        for r in rs:
            reg = user_region(r)
            v = signals(r, reg)[nm]
            Rg = set(r["gold"]["R"])
            order = sorted([i for i in reg if i not in Rg], key=lambda i: -v[i])
            top2 = order[:2]
            g = grp(r)
            qs = set(question_sentence(r, reg)) - Rg
            P = set(r["gold"].get("P", []))
            if P:
                m[g + "t1"].append(bool(order) and order[0] in P)
                m[g + "t2"].append(bool(set(top2) & P))
            m[g + "rel"].append(bool(set(top2) & qs))
            A = set(r["gold"].get("ANS", []) or [])
            if g in ("context B", "context E") and A:
                m["ans"].append(bool(set(top2) & A))
        f = lambda k: f"{np.mean(m[k]):.0%}" if m[k] else "–"
        L.append(f"| {nm} | {f('overshadowedt1')} | {f('overshadowedt2')} | {f('rightt2')} | {f('overshadowedrel')} | "
                 f"{f('rightrel')} | {f('coincidencerel')} | {f('ans')} |")
    L.append("\ngroups: " + ", ".join(f"{k} {v}" for k, v in sorted(defaultdict(int, {g: sum(grp(r) == g for r in rs)
                                                                         for g in {grp(r) for r in rs}}).items())))
    L.append("\ngold keys seen: " + str(sorted({k for r in rs for k in r["gold"]})))
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__" and __import__("sys").argv[-1] != "--part2":
    main()


def part2():
    """seeds and signal-guided growth (appended section)"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="out_internal/trace.jsonl")
    ap.add_argument("--out", default="posthoc/icp_dev2.md")
    a, _ = ap.parse_known_args()
    rs = [r for r in load(a.trace) if r["gold"].get("R") and r["bind_q"]]
    grp = lambda r: ("overshadowed" if r["group"] in ("overshadowed", "enriched") else r["group"]) if r["src"] == "prov" \
        else "context " + r["group"]
    G = ["overshadowed", "right", "coincidence", "context A", "context B", "context D", "context E"]
    L = ["# M2 dev diagnostics, part 2: subject seed and signal-guided spans\n"]

    def sig(r, reg):
        bq = np.array(r["bind_q"])[0:4].sum(0)
        b, s = shares(bq, reg), shares(np.array(r["s2"]), reg)
        return b, s
    seeds = {"'?' reads (M2)": lambda b, s: b, "'?' share + s2 share": lambda b, s: b + s,
             "'?' share × s2 share": lambda b, s: b * s, "min('?' share, s2 share)": lambda b, s: np.minimum(b, s)}
    L += ["## Subject seed: hit = seed token is in the gold subject\n",
          "| seed | " + " | ".join(G) + " |", "|---|" + "---|" * len(G)]
    for nm, fn in seeds.items():
        h = defaultdict(list)
        for r in rs:
            reg = user_region(r); b, s = sig(r, reg); v = fn(b, s)
            h[grp(r)].append(max(reg, key=lambda i: v[i]) in set(r["gold"]["R"]))
        L.append(f"| {nm} | " + " | ".join(f"{np.mean(h[g]):.0%}" for g in G) + " |")

    lex = lambda r, t: is_piece(r["tokens"][t]) or (r["p_next"][t] or 0) >= 0.5
    growR = {
        "lexical (piece or p_next>=0.5)": lambda r, t, b, s, n: lex(r, t),
        "'?' share > mean": lambda r, t, b, s, n: b[t] > 1 / n,
        "lexical or '?' share > mean": lambda r, t, b, s, n: lex(r, t) or b[t] > 1 / n,
        "lexical or ('?' share > mean and s2 share > mean)": lambda r, t, b, s, n: lex(r, t) or (b[t] > 1 / n and s[t] > 1 / n),
        "lexical or s2 share > mean": lambda r, t, b, s, n: lex(r, t) or s[t] > 1 / n,
    }
    growP = {
        "lexical (piece or p_next>=0.5)": lambda r, t, b, s, n: lex(r, t),
        "score > 0": lambda r, t, b, s, n: s[t] - b[t] > 0,
        "lexical or score > 0": lambda r, t, b, s, n: lex(r, t) or s[t] - b[t] > 0,
        "s2 share > mean": lambda r, t, b, s, n: s[t] > 1 / n,
        "lexical or s2 share > mean": lambda r, t, b, s, n: lex(r, t) or s[t] > 1 / n,
        "lexical or (score > 0 and s2 share > mean)": lambda r, t, b, s, n: lex(r, t) or (s[t] - b[t] > 0 and s[t] > 1 / n),
    }

    def grow2(r, seed, regs, f, forbid=frozenset()):
        j = lambda t: t in regs and (t - 1) in regs and f(t)
        sp = [seed]
        while j(sp[0]) and sp[0] - 1 not in forbid:
            sp.insert(0, sp[0] - 1)
        while j(sp[-1] + 1) and sp[-1] + 1 not in forbid:
            sp.append(sp[-1] + 1)
        return sp
    for key, table, seedf in (("R", growR, lambda r, reg, b, s: max(reg, key=lambda i: b[i] + s[i])),
                              ("P", growP, None)):
        L += [f"\n## {'Subject' if key == 'R' else 'Partner'} span growth "
              f"({'seed = argmax ?-share + s2-share' if key == 'R' else 'seed = top-scoring non-subject token (score = s2 share − ?-share), overshadowed prompts, scored only when it is a partner token'})\n",
              "| rule | exact | cover | purity | mean length |", "|---|---|---|---|---|"]
        for nm, f in table.items():
            m = defaultdict(list)
            for r in rs:
                if key == "P" and grp(r) != "overshadowed":
                    continue
                reg = user_region(r); regs = set(reg); n = len(reg); b, s = sig(r, reg)
                if key == "R":
                    seed = seedf(r, reg, b, s)
                else:
                    Rg = set(r["gold"]["R"])
                    seed = max([i for i in reg if i not in Rg], key=lambda i: s[i] - b[i])
                    if seed not in set(r["gold"].get("P", [])):
                        continue
                run = next((x for x in runs(r["gold"][key]) if seed in x), None)
                forbid = frozenset(r["gold"]["R"]) if key == "P" else frozenset()
                sp = grow2(r, seed, regs, lambda t: f(r, t, b, s, n), forbid)
                m["len"].append(len(sp))
                if run is None:
                    m["x"].append(0); m["c"].append(0); m["p"].append(0)
                    continue
                inter = len(set(sp) & set(run))
                m["x"].append(sp == run); m["c"].append(inter / len(run)); m["p"].append(inter / len(sp))
            L.append(f"| {nm} | {np.mean(m['x']):.0%} | {np.mean(m['c']):.0%} | {np.mean(m['p']):.0%} | {np.mean(m['len']):.1f} |")
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__" and __import__("sys").argv[-1] == "--part2":
    part2()
