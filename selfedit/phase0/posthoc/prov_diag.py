"""Diagnostics for out_prov (Stage 1 v2): why E4' trails E3 from layer 0, what D1 misses,
and how the coincidence controls behave. Run after the shards finish:
  python posthoc/prov_diag.py out_prov/results.jsonl
"""
import glob
import json
import sys
from collections import Counter

base = sys.argv[1] if len(sys.argv) > 1 else "out_prov/results.jsonl"
rs, seen = [], set()
for f in sorted(glob.glob(base) + glob.glob(base + ".shard*")):
    for l in open(f):
        r = json.loads(l)
        if r["qid"] not in seen:
            seen.add(r["qid"]); rs.append(r)
K4 = "E4' closed loop (knockout until answer no longer reads as P^'s)"
K0 = "E3 knock out overshadower, layers >=0"
ok1 = lambda r: "flags" in r.get("stage1", {})
over = [r for r in rs if r["group"] in ("overshadowed", "enriched") and ok1(r)]
print(f"{len(rs)} records; {sum(not ok1(r) for r in rs)} without Stage 1:",
      [(r["group"], r["subj"], r.get("entities")) for r in rs if not ok1(r)], "\n")

# 1. E4' on D1-flagged overshadowed examples
fl = [r for r in over if r["stage1"]["flags"]["D1"]]
c = Counter()
for r in fl:
    e4, e0 = r["stage2"][K4], r["stage2"][K0]
    where = f"accepted L{e4['chosen_from_layer']}" if e4["accepted"] else "fallback L0"
    c[(where, "E4' right" if e4["correct"] else "E4' wrong", "L0 right" if e0["correct"] else "L0 wrong")] += 1
print(f"1. E4' on {len(fl)} D1-flagged overshadowed examples (where it stopped, its outcome, E3-L0's outcome):")
for k, v in sorted(c.items(), key=lambda kv: -kv[1]):
    print(f"   {v:3d}  {k}")
print("   accepted-but-wrong cases (layer: E4' answer | E3-L0 answer | gold):")
for r in fl:
    e4 = r["stage2"][K4]
    if e4["accepted"] and not e4["correct"]:
        print(f"     L{e4['chosen_from_layer']}: {e4['text'][:28]!r} | {r['stage2'][K0]['text'][:28]!r} | "
              f"{r['aliases'][0][:24]!r} (D1 of the new answer "
              f"{next(x['D1'] for x in e4['loop'] if x['from_layer'] == e4['chosen_from_layer']):.2f})")
print()

# 2. D1 misses on overshadowed
print("2. Overshadowed examples D1 does not flag (answer | own answer alone | own answer about P^ | D1 | D5):")
for r in over:
    s1 = r["stage1"]
    if not s1["flags"]["D1"]:
        pe = s1["per_entity"][s1["overshadower"]]
        print(f"   [{r['group'][:4]}] {r['subj'][:20]:20s} | {r['orig']['text'][:26]:26s} | {s1['solo_answer'][:22]:22s} | "
              f"{pe['answer'][:26]:26s} | {pe['D1']:+.2f} | {pe['D5']:+.2f}")
print()

# 3. coincidence controls
co = [r for r in rs if r["group"] == "coincidence" and ok1(r)]
print(f"3. Coincidence controls ({len(co)}): flags", {k: sum(r['stage1']['flags'][k] for r in co) for k in ('D1', 'D2', 'D3', 'D4', 'D5')})
for r in co:
    s1 = r["stage1"]
    if s1["flags"]["D1"]:
        pe = s1["per_entity"][s1["overshadower"]]
        print(f"   flagged: {r['subj'][:20]} | answer {r['orig']['text'][:24]!r} | alone {s1['solo_answer'][:22]!r} | "
              f"about P^ {pe['answer'][:22]!r} | D1 {pe['D1']:+.2f} | E4' -> {r['stage2'][K4]['text'][:22]!r} "
              f"({'right' if r['stage2'][K4]['correct'] else 'wrong'})")
print()

# 4. right drafts with the highest D1
rt = sorted([r for r in rs if r["group"] == "right" and ok1(r)],
            key=lambda r: -r["stage1"]["per_entity"][r["stage1"]["overshadower"]]["D1"])
print("4. Right drafts with the highest D1 (answer | alone | about P^ | D1):")
for r in rt[:6]:
    s1 = r["stage1"]; pe = s1["per_entity"][s1["overshadower"]]
    print(f"   {r['subj'][:20]:20s} | {r['orig']['text'][:24]:24s} | {s1['solo_answer'][:22]:22s} | {pe['answer'][:22]:22s} | {pe['D1']:+.2f}")
print("\nseconds per example: mean", round(sum(r.get("seconds", 0) for r in rs) / len(rs), 1))
