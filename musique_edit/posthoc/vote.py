"""Offline: pick an answer per item by agreement across stored edit arms (no gold, no model calls)."""
import collections, glob, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import m0_baseline as m0, m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
RUNS = {k: ld(p) for k, p in {"combo": "out_combo/records*.jsonl", "strength": "out_strength/records.part*.jsonl",
        "amprules": "out_amprules/records.part*.jsonl", "global": "out_global/records.part*.jsonl",
        "o2heads": "out_o2heads/records.part*.jsonl", "filter": "out_filter/records.part*.jsonl"}.items()}
W = list(RUNS["combo"])
right = lambda i, a: m0.correct(a, [items[i]["r"]["answer"]] + list(items[i]["r"].get("answer_aliases") or []))[0]
def answers(i, fam=None):
    out = []
    for run, R in RUNS.items():
        if i not in R or (fam and run not in fam):
            continue
        for arm, v in R[i]["arms"].items():
            if "self-check" in arm or "repro" in arm or "rerun" in arm:
                continue
            out.append((run, arm, v["answer"]))
    return out
short = lambda a: 0 < len(m0.norm(a).split()) <= 8
print("| rule | items answered (changed) | right | precision |\n|---|---|---|---|")
for k in (1, 2, 3, 5, 8, 12):
    n = r = 0
    for i in W:
        d = m0.norm(items[i]["g"]["final"])
        c = collections.Counter(m0.norm(a) for _, _, a in answers(i) if m0.norm(a) != d and short(a))
        if c and c.most_common(1)[0][1] >= k:
            best = c.most_common(1)[0][0]
            a = next(x for _, _, x in answers(i) if m0.norm(x) == best)
            n += 1; r += right(i, a)
    print(f"| most common non-draft answer, given by >= {k} arms | {n} | {r} | {r / max(1, n):.0%} |")
for share in (0.25, 0.4, 0.5):
    n = r = 0
    for i in W:
        d = m0.norm(items[i]["g"]["final"]); A = answers(i)
        c = collections.Counter(m0.norm(a) for _, _, a in A if m0.norm(a) != d and short(a))
        if c and c.most_common(1)[0][1] >= share * len(A):
            best = c.most_common(1)[0][0]; a = next(x for _, _, x in A if m0.norm(x) == best)
            n += 1; r += right(i, a)
    print(f"| most common non-draft answer, given by >= {share:.0%} of arms | {n} | {r} | {r / max(1, n):.0%} |")
# agreement across mechanistically different families only
fams = {"clause outlier": {"combo", "strength", "amprules", "filter"}, "option 2": {"global", "o2heads"}}
n = r = 0
for i in W:
    d = m0.norm(items[i]["g"]["final"])
    s = [set(m0.norm(a) for _, _, a in answers(i, f) if m0.norm(a) != d and short(a)) for f in fams.values()]
    both = s[0] & s[1]
    if both:
        c = collections.Counter(m0.norm(a) for _, _, a in answers(i) if m0.norm(a) in both)
        best = c.most_common(1)[0][0]; a = next(x for _, _, x in answers(i) if m0.norm(x) == best)
        n += 1; r += right(i, a)
print(f"| a non-draft answer produced by both families (clause outlier, option 2) | {n} | {r} | {r / max(1, n):.0%} |")
n = sum(any(right(i, a) and m0.norm(a) != m0.norm(items[i]["g"]["final"]) for _, _, a in answers(i)) for i in W)
print(f"\nOracle (some arm right): {n} of {len(W)}. Distinct non-draft short answers per item: median "
      f"{sorted(len(set(m0.norm(a) for _, _, a in answers(i) if short(a)) - {m0.norm(items[i]['g']['final'])}) for i in W)[len(W)//2]}.")
