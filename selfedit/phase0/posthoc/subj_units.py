"""Dev only (p7 traces): subject finding at the level of units instead of tokens. Gold spans for scoring only.
Units = maximal runs of user tokens joined by a join rule (M2's: word piece | p_next >= .5 | pred > median).
M2 seeds the subject on one token (argmin of answer-supply share - '?' read share) and grows it; a long rare name
spreads its share over many tokens, so a single question word can win. Unit variants score each unit as a whole.
Metrics per group: exact (subject incl. text copies == gold), wrong (no overlap with gold), qword (takes a word of the
question sentence outside the gold subject); candidates: top-1 / top-2 non-subject units hold the partner
(overshadowed), off-entity@1 on right prompts (top candidate is neither partner nor answer)."""
import sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "posthoc"); sys.path.insert(0, ".")
from icp_dev import load, question_sentence, shares, user_region, is_piece
from common import normalize

rs = [r for r in load("out_internal/trace.jsonl") if r["gold"].get("R") and r["bind_q"]]
grp = lambda r: {"enriched": "overshadowed"}.get(r["group"], r["group"])
G = ("overshadowed", "right", "coincidence", "B", "E")


def joins_m2(r, reg):
    pred = np.array(r["pred"]); pn = np.array([x or 0.0 for x in r["p_next"]]); tok = r["tokens"]
    med = float(np.median(pred[reg[1:]])) if len(reg) > 1 else 1.0
    return lambda t: is_piece(tok[t]) or pn[t] >= 0.5 or pred[t] > med


def joins_pp(r, reg):
    pn = np.array([x or 0.0 for x in r["p_next"]]); tok = r["tokens"]
    return lambda t: is_piece(tok[t]) or pn[t] >= 0.5


def units(reg, jn):
    regs = set(reg); out = []
    for t in reg:
        if out and (t - 1) in regs and out[-1][-1] == t - 1 and jn(t):
            out[-1].append(t)
        else:
            out.append([t])
    return out


def with_copies(r, sp, reg):
    key = normalize("".join(r["tokens"][i] for i in sp)); R = set(sp)
    if key:
        for st in reg:
            for L2 in range(max(1, len(sp) - 1), len(sp) + 2):
                win = list(range(st, st + L2))
                if all(x in set(reg) for x in win) and normalize("".join(r["tokens"][x] for x in win)) == key:
                    R |= set(win)
    return R


def variants(r, reg):
    b = shares(np.array(r["bind_q"])[0:4].sum(0), reg); s = shares(np.array(r["s2"]), reg); sc = s - b
    out = {}
    for jname, jf in (("M2 join", joins_m2), ("piece|p≥.5 join", joins_pp)):
        jn = jf(r, reg); U = units(reg, jn)
        unit_of = {t: u for u in U for t in u}
        seed = min(reg, key=lambda i: sc[i])
        out[f"{jname}: M2 token seed"] = (unit_of[seed], U, sc, "sum")
        out[f"{jname}: unit sum(score)"] = (min(U, key=lambda u: sc[u].sum()), U, sc, "sum")
        out[f"{jname}: unit sum(bind)"] = (max(U, key=lambda u: b[u].sum()), U, sc, "sum")
        out[f"{jname}: unit sum(bind) − max(s2) "] = (min(U, key=lambda u: sc[u].sum() if len(u) > 1 else sc[u].sum()), U, sc, "sum")
    return out


M = defaultdict(lambda: defaultdict(list))
for r in rs:
    g = grp(r)
    if g not in G: continue
    reg = user_region(r); R = set(r["gold"]["R"]); P = set(r["gold"].get("P", [])); A = set(r["gold"].get("ANS", []) or [])
    Q = set(question_sentence(r, reg)) - R
    for name, (sub, U, sc, agg) in variants(r, reg).items():
        Rh = with_copies(r, sub, reg)
        m = M[name]
        m[g + ":exact"].append(Rh == R); m[g + ":wrong"].append(not (Rh & R)); m[g + ":qword"].append(bool(Rh & Q))
        bsh = shares(np.array(r["bind_q"])[0:4].sum(0), reg)
        cand = [u for u in sorted(U, key=lambda u: -sc[u].sum()) if not (set(u) & Rh) and float(np.mean(bsh[u])) < 1.0 / len(reg)][:2]
        if P and g == "overshadowed":
            m[g + ":t1P"].append(bool(cand[:1] and set(cand[0]) & P)); m[g + ":t2P"].append(any(set(u) & P for u in cand))
        if g == "right":
            m[g + ":off1"].append(bool(cand[:1]) and not (set(cand[0]) & (P | A)))
f = lambda n, k: f"{np.mean(M[n][k]):.0%}" if M[n][k] else "–"
print("# Subject finding by unit (dev traces)\n")
print("| variant | " + " | ".join(f"{g} exact / wrong / qword" for g in G) + " | partner top1 / top2 (overshadowed) | off-entity@1 (right) |")
print("|---|" + "---|" * (len(G) + 2))
for n in M:
    print(f"| {n} | " + " | ".join(f"{f(n, g + ':exact')} / {f(n, g + ':wrong')} / {f(n, g + ':qword')}" for g in G)
          + f" | {f(n, 'overshadowed:t1P')} / {f(n, 'overshadowed:t2P')} | {f(n, 'right:off1')} |")
