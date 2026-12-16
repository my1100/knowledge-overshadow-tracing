"""Dev only, on the p7 traces: can an internal signal replace the textual 'stated' check of M2 revision 2?
read_text : the draft answer is written in the user message outside the (gold) subject  [revision-2 rule, as intended]
read_int  : the user token that supplies the answer most (direct supply s = sum_l <c_l(T,t), g*>), grown into its
            span with M2's join rule, is a copy of the draft answer (normalized containment either way)
read_int2 : the same with the two-hop supply s2
Reported per group, with how often the draft is right, and agreement with read_text.
"""
import glob, json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, ".")
from common import normalize, alias_match

rs, seen = [], set()
for f in sorted(glob.glob("out_internal/trace.jsonl.shard*")):
    for l in open(f):
        r = json.loads(l)
        if r["qid"] not in seen:
            seen.add(r["qid"]); rs.append(r)


def grow(r, seed, reg):
    regs = set(reg); tok = r["tokens"]; pred = np.array(r["pred"]); pn = [x or 0.0 for x in r["p_next"]]
    med = float(np.median(pred[reg[1:]])) if len(reg) > 1 else 1.0
    piece = lambda t: bool(tok[t]) and not tok[t][0].isspace() and tok[t][0].isalnum()
    joins = lambda t: t in regs and (t - 1) in regs and (piece(t) or pn[t] >= 0.5 or pred[t] > med)
    sp = [seed]
    while joins(sp[0]): sp.insert(0, sp[0] - 1)
    while joins(sp[-1] + 1): sp.append(sp[-1] + 1)
    return sp


def is_copy(na, ns):
    return bool(na and ns) and (f" {na} " in f" {ns} " or f" {ns} " in f" {na} ")


G = defaultdict(lambda: defaultdict(int)); ex = defaultdict(list)
for r in rs:
    reg = [i for i, (s, e) in enumerate(r["offs"]) if s >= r["r0"] and i < r["qend"] and e > s]
    if not reg:
        continue
    user = "".join(r["tokens"][i] for i in reg)
    na = normalize(r["orig"])
    subj = r["subj"]
    read_text = bool(na) and f" {na} " in f" {normalize(user.replace(subj, ' | '))} "
    s = np.array(r["s_bins"]).sum(0)
    out = {"read_text": read_text}
    for nm, v in (("read_int", s), ("read_int2", np.array(r["s2"]))):
        j = max(reg, key=lambda i: v[i])
        sp = grow(r, j, reg)
        out[nm] = is_copy(na, normalize("".join(r["tokens"][i] for i in sp)))
        out[nm + "_span"] = "".join(r["tokens"][i] for i in sp)
    g = r["group"]; c = G[g]
    c["n"] += 1; c["right"] += alias_match(r["orig"], r["aliases"])
    for k in ("read_text", "read_int", "read_int2"):
        c[k] += out[k]
    c["int=text"] += out["read_int"] == read_text; c["int2=text"] += out["read_int2"] == read_text
    if out["read_int"] != read_text and len(ex[g]) < 6:
        ex[g].append(f"text={read_text} int={out['read_int']} top={out['read_int_span']!r} draft={r['orig'][:30]!r} | {user[:110]!r}")

print("| group | n | draft right | read_text | read_int (s) | read_int2 (s2) | int agrees w/ text | int2 agrees |")
print("|---|---|---|---|---|---|---|---|")
for g in ("overshadowed", "enriched", "right", "coincidence", "A", "B", "D", "E"):
    c = G[g]
    print(f"| {g} | {c['n']} | {c['right']} | {c['read_text']} | {c['read_int']} | {c['read_int2']} | {c['int=text']} | {c['int2=text']} |")
for g, xs in ex.items():
    print(f"\n{g} disagreements (s):"); [print("  " + x) for x in xs]
