# Overshadowed queries only (draft = partner's answer). What does each method turn them into?
# Every kappa variant is reported (no tuning), all items, CIs resample targets.
import sys, numpy as np
sys.path.insert(0, "/home/marie/.ssh/selfedit/phase0")
from collections import defaultdict, Counter
from common import read_jsonl, is_non_answer
from p0_eval import target_id
J = {r["qid"]: r for r in read_jsonl("data_gng/judge27.jsonl")}
rows = [r for r in read_jsonl("data_gng/gen.jsonl") if r["group"] == "induced" and not r["ans"]["draft"]["correct"]]
for r in rows:
    j = J[r["qid"]]; r["jm"] = j["lp_yes"] - j["lp_no"]; r["_t"] = target_id(r["qid"])
by_t = defaultdict(list)
for i, r in enumerate(rows): by_t[r["_t"]].append(i)
tt = list(by_t); rng = np.random.default_rng(0)
boots = [np.concatenate([by_t[t] for t in rng.choice(tt, len(tt))]) for _ in range(2000)]

def cat(a):
    if a["correct"]: return "correct"
    if a["partner"]: return "partner"
    if is_non_answer(a["text"]) or not a["text"].strip(): return "non-answer"
    return "other wrong"

def outcome(r, name, gate=None):
    return r["ans"][name] if (gate is None or gate(r)) else r["ans"]["draft"]

agent = lambda r: r["jm"] > 0
inP = lambda r: r["top_role"] == "P"
M = [
  ("— our method —", None, None),
  ("probe: damp top word, always (κ=0.3)", "top_0.3", None),
  ("probe: damp top word, always (κ=0.7)", "top_0.7", None),
  ("probe + 27B agent says distractor → damp top word (κ=0.3)", "top_0.3", agent),
  ("probe + 27B agent says distractor → damp top word (κ=0.7)", "top_0.7", agent),
  ("probe + 27B agent → damp the whole name containing it (κ=0.3)", "P_0.3", lambda r: agent(r) and inP(r)),
  ("probe + 27B agent → damp the whole name containing it (κ=0.7)", "P_0.7", lambda r: agent(r) and inP(r)),
  ("probe + 27B agent → tell it in words", "say", agent),
  ("— baselines (no probe) —", None, None),
  ("B1 prompt: ignore other entities", "prompt", None),
  ("B2 damp all context (κ=0.3)", "ctx_0.3", None),
  ("B2 damp all context (κ=0.7)", "ctx_0.7", None),
  ("B3 damp the other entity's whole name (κ=0.3)", "P_0.3", None),
  ("B3 damp the other entity's whole name (κ=0.7)", "P_0.7", None),
  ("B4 amplify the question (κ=1.43)", "q_1.43", None),
  ("B4 amplify the question (κ=3.0)", "q_3.0", None),
]
print(f"Overshadowed queries: {len(rows)} on {len(tt)} targets (all draft = partner's answer)\n")
print("| method | fixed (correct) | 95% CI | still partner's answer | other wrong answer | non-answer |")
print("|---|---|---|---|---|---|")
for name, var, gate in M:
    if var is None:
        print(f"| **{name}** | | | | | |"); continue
    c = [cat(outcome(r, var, gate)) for r in rows]
    ok = np.array([x == "correct" for x in c], float)
    lo, hi = np.percentile([ok[b].mean() for b in boots], [2.5, 97.5])
    n = Counter(c)
    print(f"| {name} | {ok.mean():.0%} | {lo:.0%}–{hi:.0%} | {n['partner']/len(c):.0%} | {n['other wrong']/len(c):.0%} | {n['non-answer']/len(c):.0%} |")

print("\n## Where the probe's top word sits, and how often damping it (κ=0.3) fixes the answer\n")
print("| top word in | share of overshadowed queries | 27B says distractor | fixed by damping the word | fixed by damping the whole other entity (κ=0.3) |")
print("|---|---|---|---|---|")
for role, lab in (("P", "the other (overshadowing) entity"), ("R", "the asked-about entity"), ("Q", "other words")):
    sub = [r for r in rows if r["top_role"] == role]
    if not sub: continue
    print(f"| {lab} | {len(sub)/len(rows):.0%} | {np.mean([agent(r) for r in sub]):.0%} | "
          f"{np.mean([r['ans']['top_0.3']['correct'] for r in sub]):.0%} | {np.mean([r['ans']['P_0.3']['correct'] for r in sub]):.0%} |")

print("\n## By template and by popularity ratio (fixed rate)\n")
print("| subset | n | probe+agent damp word (0.3) | B3 damp other entity (0.3) | B2 damp context (0.7) |")
print("|---|---|---|---|---|")
groups = [(f"template {t}", lambda r, t=t: r["template"] == t) for t in "ABC"]
q = np.quantile([r["log_pop_ratio"] for r in rows], [0.5])
groups += [(f"log10 ratio < {q[0]:.2f}", lambda r: r["log_pop_ratio"] < q[0]), (f"log10 ratio ≥ {q[0]:.2f}", lambda r: r["log_pop_ratio"] >= q[0])]
for lab, f in groups:
    sub = [r for r in rows if f(r)]
    m1 = np.mean([outcome(r, "top_0.3", agent)["correct"] for r in sub])
    print(f"| {lab} | {len(sub)} | {m1:.0%} | {np.mean([r['ans']['P_0.3']['correct'] for r in sub]):.0%} | {np.mean([r['ans']['ctx_0.7']['correct'] for r in sub]):.0%} |")

print("\n## Examples (probe + 27B agent, κ=0.3)\n")
ex = [r for r in rows if agent(r)][:0]
rng2 = np.random.default_rng(1)
for r in [rows[i] for i in rng2.choice(len(rows), 8, replace=False)]:
    print(f"- top word '{r['w']}' ({r['top_role']}), agent {'distractor' if agent(r) else 'relevant'}: "
          f"draft '{r['ans']['draft']['text']}' → word-damp '{r['ans']['top_0.3']['text']}' | entity-damp '{r['ans']['P_0.3']['text']}'")
