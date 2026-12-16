"""Dev only: does the attention-scaling effect (p10_scale.py) rank the overshadower better than M2's score?
Joined with the p7 traces (same prompts; gold spans used for scoring only). Gold subject excluded from the ranking
(isolates candidate ranking); subject seeding evaluated separately.
  top1/top2 P   the highest / two highest non-subject tokens include a partner token
  off-entity@1  the highest non-subject token is in neither the partner nor the subject (template or question word:
                the cause of all 6 broken right answers on the test set)
  rel@2         a question-sentence word among the top two; ans@2 the stated answer among the top two (B/E)
  subject seed  argmin of the score is a gold subject token
  python posthoc/scale_dev.py > posthoc/scale_dev.md
"""
import glob, json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "posthoc"); sys.path.insert(0, ".")
from icp_dev import load, question_sentence, shares

tr = {r["qid"]: r for r in load("out_internal/trace.jsonl")}
sc = {}
for f in sorted(glob.glob("out_scale/scale.jsonl.shard*")):
    for l in open(f):
        r = json.loads(l); sc[r["qid"]] = r
grp = lambda r: {"enriched": "overshadowed"}.get(r["group"], r["group"])
rows, bad = [], 0
for q, s in sc.items():
    r = tr.get(q)
    if r is None or r["tokens"] != s["tokens"] or not r["gold"].get("R") or not r["bind_q"]:
        bad += 1; continue
    rows.append((r, s))
print(f"# Attention-scaling effect vs M2 score (dev)\n\n{len(rows)} prompts joined ({bad} skipped: no trace, token "
      f"mismatch or no gold subject). |lp(alpha=1) - lp(clean)| max = "
      f"{max(abs(s['lp_identity'] - s['lp0']) for _, s in rows):.4f}.\n")


def sigs(r, s, reg):
    b = shares(np.array(r["bind_q"])[0:4].sum(0), reg)
    s2, g0, ig = np.array(r["s2"]), np.array(s["g0"]), np.array(s["ig"])
    return {"M2: s2 share − '?' share": shares(s2, reg) - b,
            "g0 share − '?' share": shares(g0, reg) - b,
            "ig share − '?' share": shares(ig, reg) - b,
            "g0 alone": g0, "ig alone": ig,
            "g0 share − '?' share, g0 > 0 only": np.where(g0 > 0, shares(g0, reg) - b, -1.0)}


names = list(sigs(*rows[0], [0]).keys())
m = {n: defaultdict(list) for n in names}
for r, s in rows:
    reg = [i for i, (a, e) in enumerate(r["offs"]) if a >= r["r0"] and i < r["qend"] and e > a]
    if len(reg) < 3:
        continue
    g = grp(r); R = set(r["gold"]["R"]); P = set(r["gold"].get("P", [])); A = set(r["gold"].get("ANS", []) or [])
    qs = set(question_sentence(r, reg)) - R
    for n, v in sigs(r, s, reg).items():
        order = sorted([i for i in reg if i not in R], key=lambda i: -v[i])
        top1, top2 = order[:1], order[:2]
        mm = m[n]
        if P:
            mm[g + ":t1P"].append(bool(set(top1) & P)); mm[g + ":t2P"].append(bool(set(top2) & P))
            mm[g + ":off1"].append(not (set(top1) & (P | A)))
        mm[g + ":rel2"].append(bool(set(top2) & qs))
        if A:
            mm[g + ":ans2"].append(bool(set(top2) & A))
        mm[g + ":seed"].append(min(reg, key=lambda i: v[i]) in R)
f = lambda n, k: f"{np.mean(m[n][k]):.0%} ({len(m[n][k])})" if m[n][k] else "–"
print("## Candidate ranking (gold subject excluded)\n")
print("| score | top1 P, overshadowed | top2 P, overshadowed | off-entity@1 overshadowed | off-entity@1 right | "
      "off-entity@1 coincidence | rel@2 right | ans@2 B | ans@2 E |")
print("|---|---|---|---|---|---|---|---|---|")
for n in names:
    print(f"| {n} | {f(n, 'overshadowed:t1P')} | {f(n, 'overshadowed:t2P')} | {f(n, 'overshadowed:off1')} | "
          f"{f(n, 'right:off1')} | {f(n, 'coincidence:off1')} | {f(n, 'right:rel2')} | {f(n, 'B:ans2')} | {f(n, 'E:ans2')} |")
print("\n## Subject seed = argmin score (hit = gold subject token)\n")
print("| score | overshadowed | right | coincidence | B | E |\n|---|---|---|---|---|---|")
for n in names:
    print(f"| {n} | " + " | ".join(f(n, g + ':seed') for g in ("overshadowed", "right", "coincidence", "B", "E")) + " |")
