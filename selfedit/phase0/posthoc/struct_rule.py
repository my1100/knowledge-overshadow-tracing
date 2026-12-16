# Post-hoc: structural rules that use the probe's localization plus knowledge of which
# span is a context entity other than the question subject (role P). No gold labels used.
import sys, numpy as np
sys.path.insert(0, "/home/marie/.ssh/selfedit/phase0")
import p0_analyze as A
from common import read_jsonl
from p0_eval import split_of
from collections import Counter
probe_f, vote_f, pi = sys.argv[1], sys.argv[2], float(sys.argv[3])
A.DAMP, A.AMP = 0.7, 1.43
vote = {r["qid"]: r for r in read_jsonl(vote_f)}
recs = [r for r in read_jsonl(probe_f) if r["group"] in ("induced", "paired_correct") and r["qid"] in vote]
print("roles:", Counter(u["role"] for r in recs for u in r["units"]))
def outcome(v, row):
    c = v["tok2c"].get(str(v["row_redis"][row]))
    if c is None:            # token not mapped to a cluster: keep draft
        c = v["draft_cluster"]
    return v["clusters"][c]["correct"]
rules = {}
for r in recs:
    v = vote[r["qid"]]; s = A.item_stats(r); sup = s["sup"]; roles = s["roles"]
    P = [i for i, ro in enumerate(roles) if ro == "P"]
    top = int(np.argmax(sup)); base_ok = v["clusters"][v["draft_cluster"]]["correct"]
    out = {}
    for name, scale_i in (("mild", 2), ("strong", 0)):
        pbest = max(P, key=lambda i: sup[i]) if P else None
        rp = P[int(np.random.default_rng(A._h(r["qid"])).integers(len(P)))] if P else None
        out[f"no probe: always damp a random P unit ({name})"] = outcome(v, rp * 4 + scale_i) if P else base_ok
        out[f"always damp best P unit ({name})"] = outcome(v, pbest * 4 + scale_i) if P else base_ok
        out[f"damp top supporter iff it is in P ({name})"] = outcome(v, top * 4 + scale_i) if top in P else base_ok
        out[f"damp top supporter iff in P and sup>0.5 ({name})"] = outcome(v, top * 4 + scale_i) if (top in P and sup[top] > 0.5) else base_ok
    for k, o in out.items():
        rules.setdefault(k, []).append((r["group"], split_of(r["qid"]), base_ok, o))
rng = np.random.default_rng(0)
def summarize(rows):
    w = np.array([o for g, sp, b, o in rows if g == "induced"], float)
    c = np.array([o for g, sp, b, o in rows if g == "paired_correct"], float)
    fix, harm = w.mean(), 1 - c.mean()
    bs = [100 * (pi * rng.choice(w, len(w)).mean() - (1 - pi) * (1 - rng.choice(c, len(c)).mean())) for _ in range(4000)]
    return fix, harm, len(w), len(c), 100 * (pi * fix - (1 - pi) * harm), np.percentile(bs, [2.5, 97.5])
print(f"\npi = {pi:.1%}; all items (rules have no tuned parameter)\n")
print("| rule | fix | harm | net/100 | 95% CI | breakeven pi |")
for k, rows in rules.items():
    fix, harm, nw, nc, net, ci = summarize(rows)
    be = harm / (fix + harm) if fix + harm else float("nan")
    print(f"| {k} | {fix:.0%} of {nw} | {harm:.0%} of {nc} | {net:+.2f} | {ci[0]:+.2f} to {ci[1]:+.2f} | {be:.0%} |")
