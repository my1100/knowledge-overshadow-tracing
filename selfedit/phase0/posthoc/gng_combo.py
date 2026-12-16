# Post-hoc (after the NO-GO): gate from the probe + 27B agent, combined with the stronger span edits.
import sys, numpy as np
sys.path.insert(0, "/home/marie/.ssh/selfedit/phase0")
from collections import defaultdict
from common import read_jsonl, is_non_answer
from p0_eval import split_of, target_id
gen = read_jsonl("data_gng/gen.jsonl"); J = {r["qid"]: r for r in read_jsonl("data_gng/judge27.jsonl")}
pairs = read_jsonl("data_gng/pairs_ans.jsonl")
lr = np.array([p["log_pop_ratio"] for p in pairs])
err = np.array([bool(p.get("is_partner_answer")) and not p["correct"] and not is_non_answer(p["answer"]) for p in pairs])
cut = float(np.median(lr))
rows = []
for r in gen:
    if r["ans"]["draft"]["correct"] != (r["group"] == "paired_correct"): continue
    j = J[r["qid"]]; r["jm"] = j["lp_yes"] - j["lp_no"]; r["_s"] = split_of(r["qid"]); r["_t"] = target_id(r["qid"]); rows.append(r)
THR = (-3, -2, -1, 0, 1, 2, 4)
def gated(gate, edit):
    return lambda r, g: r["ans"][edit(g[0])]["correct"] if gate(r, g[1]) else r["ans"]["draft"]["correct"]
agent = lambda r, t: r["jm"] > t
agentP = lambda r, t: r["jm"] > t and r["top_role"] == "P"
meth = {
  "agent gate + damp the word (M1, for reference)": (gated(agent, lambda k: f"top_{k}"), [(k, t) for k in (0.3, 0.7) for t in THR]),
  "agent gate + damp the other entity's whole name": (gated(agent, lambda k: f"P_{k}"), [(k, t) for k in (0.3, 0.7) for t in THR]),
  "agent gate + damp all context": (gated(agent, lambda k: f"ctx_{k}"), [(k, t) for k in (0.3, 0.7) for t in THR]),
  "perfect relevance gate + damp the other entity's whole name": (gated(lambda r, t: r["top_role"] == "P", lambda k: f"P_{k}"), [(k, None) for k in (0.3, 0.7)]),
}
def rates(rs, ok):
    w = [o for r, o in zip(rs, ok) if r["group"] == "induced"]; c = [o for r, o in zip(rs, ok) if r["group"] != "induced"]
    return np.mean(w), 1 - np.mean(c)
net = lambda f, h, pi: 100 * (pi * f - (1 - pi) * h)
rng = np.random.default_rng(0)
for sname, sel, pi in (("all", lambda r: True, err.mean()), ("high popularity ratio", lambda r: r["log_pop_ratio"] >= cut, err[lr >= cut].mean())):
    sub = [r for r in rows if sel(r)]; dev = [r for r in sub if r["_s"] == "dev"]; test = [r for r in sub if r["_s"] == "test"]
    bt = defaultdict(list)
    for i, r in enumerate(test): bt[r["_t"]].append(i)
    tt = list(bt); grp = np.array([r["group"] == "induced" for r in test])
    boots = [np.concatenate([bt[t] for t in rng.choice(tt, len(tt))]) for _ in range(2000)]
    print(f"\n{sname} (π = {pi:.1%}), test\n\n| method | (κ, thr) dev | fixes | breaks | net per 100 | 95% CI | break-even π |\n|---|---|---|---|---|---|---|")
    for name, (fn, grid) in meth.items():
        g = max(grid, key=lambda g: (net(*rates(dev, [fn(r, g) for r in dev]), pi), -grid.index(g)))
        ok = np.array([fn(r, g) for r in test], float); f, h = rates(test, ok)
        bn = [net(ok[b][grp[b]].mean(), 1 - ok[b][~grp[b]].mean(), pi) for b in boots]
        lo, hi = np.percentile(bn, [2.5, 97.5])
        print(f"| {name} | {g} | {f:.0%} | {h:.0%} | {net(f, h, pi):+.2f} | {lo:+.2f} to {hi:+.2f} | {h / (f + h):.0%} |")
