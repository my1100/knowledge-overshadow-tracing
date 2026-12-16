"""Result check of out_combo (nlpgpu run): plain != baseline items, reproduction mismatches, fixes counted against plain."""
import collections, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import m8_olmo_combo as C8
import m0_baseline as m0
import m3_olmo_e2e as E
import glob
items = {x["r"]["id"]: x for x in E.load_items()}
recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(C8.OUT, "records*.jsonl"))) for l in open(f)]
T6 = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(HERE, "out_target", "records.jsonl"))}
gold = lambda it: [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or [])
right = lambda it, a: bool(m0.correct(a, gold(it))[0]) if m0.norm(a) != m0.norm(it["g"]["final"]) else it["base_right"]
print("## 1. Items where plain != stored baseline")
diff = [r for r in recs if not r["plain"]["same_as_baseline"]]
for r in diff:
    it = items[r["id"]]
    nfx = sum(right(it, r["arms"][a]["answer"]) for a in C8.ARMS)
    print(f"- {r['id']}: baseline {it['g']['final']!r} -> plain {r['plain']['answer']!r} (plain right: {right(it, r['plain']['answer'])}; "
          f"plain margin {r['plain']['margin']:+.2f}); arms counted fixed {nfx}/{len(C8.ARMS)}")
print("\n## 2. Reproduction arm vs targeted run (B200)")
mm = []
for r in recs:
    t = T6[r["id"]]["arms"]["soft p8"]
    a = r["arms"][C8.ARMS[-1]]
    if m0.norm(a["answer"]) != m0.norm(t["answer"]):
        mm.append((r["id"], t["answer"], a["answer"], t.get("margin"), a["margin"], right(items[r["id"]], t["answer"]), right(items[r["id"]], a["answer"])))
print(f"mismatches {len(mm)}; of them plain != baseline: {sum(i in {r['id'] for r in diff} for i, *_ in mm)}")
fx_t = {r["id"] for r in recs if right(items[r["id"]], T6[r["id"]]["arms"]["soft p8"]["answer"])}
fx_r = {r["id"] for r in recs if right(items[r["id"]], r["arms"][C8.ARMS[-1]]["answer"])}
print(f"fixed: targeted {len(fx_t)}, repro {len(fx_r)}, both {len(fx_t & fx_r)}, only targeted {len(fx_t - fx_r)}, only repro {len(fx_r - fx_t)}")
for i, ta, ra, tm, rm, tr, rr in mm:
    print(f"- {i}: B200 {ta[:40]!r} ({tm if tm is None else f'{tm:+.2f}'}{', right' if tr else ''}) | A6000 {ra[:40]!r} ({rm:+.2f}{', right' if rr else ''})")
print("\n## 3. Fixed per arm: as reported / excluding the 5 / against plain (arm right, plain wrong)")
keep = [r for r in recs if r["plain"]["same_as_baseline"]]
sets = {}
print("| arm | reported | excl. 5 (of 123) | vs plain |\n|---|---|---|---|")
for a in C8.ARMS:
    s = {r["id"] for r in recs if right(items[r["id"]], r["arms"][a]["answer"])}
    sets[a] = s
    ex = sum(r["id"] in s for r in keep)
    vp = sum(r["id"] in s and not right(items[r["id"]], r["plain"]["answer"]) for r in recs)
    print(f"| {a} | {len(s)} | {ex} | {vp} |")
print("\n## 4. Overlap of fixes")
for rule in C8.RULES:
    ss = [sets[a] for a in C8.ARMS if a.startswith(rule + " |")]
    print(f"{rule}: union over 12 arms {len(set().union(*ss))}, fixed in every arm {len(set.intersection(*ss))}")
    alls = [sets[f"{rule} | all heads | {m}"] for m in C8.MAGS]
    print(f"  all-heads arms identical sets: {all(x == alls[0] for x in alls)}; union {len(set().union(*alls))}")
best = max(C8.ARMS[:-1], key=lambda a: len(sets[a]))
print(f"union of all 24 arms {len(set().union(*[sets[a] for a in C8.ARMS[:-1]]))}; best arm {best} {len(sets[best])}; "
      f"outlier 64 power vs soft p8 repro: both {len(sets[best] & sets[C8.ARMS[-1]])}")
