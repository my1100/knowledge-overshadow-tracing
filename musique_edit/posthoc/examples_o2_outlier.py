"""2 random items fixed only by option 2 λ1 attention, 2 only by clause outlier | 64 heads | power, 2 by both (seed 0)."""
import glob, json, os, random, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import m8_olmo_combo as C8
import m6_olmo_target as M6
import m0_baseline as m0
import m3_olmo_e2e as E
from m1_olmo_cause import holds
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
G, R = ld("out_global/records.part*.jsonl"), ld("out_combo/records*.jsonl")
S, C = C8.signals(), M6.stored()
def right(it, a):
    return it["base_right"] if m0.norm(a) == m0.norm(it["g"]["final"]) else bool(m0.correct(a, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0])
A, B = "o2 l1 attn", "outlier | 64 heads | power"
fa = {i for i in R if right(items[i], G[i]["arms"][A]["answer"])}
fb = {i for i in R if right(items[i], R[i]["arms"][B]["answer"])}
rng = random.Random(0)
grp = lambda it: "confirmed overshadowing" if it["confirmed"] else ("other overshadowing" if (it["loose_stands"] or it["cause"] == "overshadowing by a distractor") else it["cause"])
def kind(it, d):
    p = it["r"]["paragraphs"][d]
    return "supporting" if p["is_supporting"] else ("holds the wrong answer" if holds(p, it["g"]["final"]) else "other")
for name, pool in (("Fixed only by option 2, λ 1, attention", fa - fb), ("Fixed only by clause outlier, 64 heads, power", fb - fa), ("Fixed by both", fa & fb)):
    print(f"\n## {name} ({len(pool)} items; 2 drawn, seed 0)\n")
    for i in rng.sample(sorted(pool), 2):
        it = items[i]
        ps = it["r"]["paragraphs"]
        print(f"### {i} ({grp(it)})")
        print(f"- Question: {it['r']['question']}")
        print(f"- Gold: {it['r']['answer']!r}; baseline: {it['g']['final'][:120]!r}")
        print(f"- Option 2 λ 1: {G[i]['arms'][A]['answer'][:120]!r}{' (right)' if i in fa else ''}")
        pm = G[i]["stats"]["o2 l1"]["para_mean"]
        lo = sorted(range(len(pm)), key=lambda k: pm[k])[:3]
        print("  - lowest mean α paragraphs: " + "; ".join(f"doc {k + 1} {ps[k]['title']!r} ({kind(it, k)}) α {pm[k]:.2f}" for k in lo))
        print(f"- Clause outlier 64 heads power: {R[i]['arms'][B]['answer'][:120]!r}{' (right)' if i in fb else ''}")
        sel = R[i]["sel"]["outlier"]
        z = C8.robust_z([u["r"] for u in S[i]["units"]])
        cls = C[i]["classes"]
        if not sel:
            print("  - no clause selected (no edit)")
        for u, (d, w) in sel.items():
            u = int(u)
            doc = S[i]["units"][u]["doc"]
            print(f"  - {'suppressed' if d == 'down' else 'amplified'}: {cls[u]['text'].strip()[:90]!r} (doc {doc + 1} {ps[doc]['title']!r}, {kind(it, doc)}; z {z[u]:+.1f})")
        print("- Supporting paragraphs: " + "; ".join(f"doc {k + 1} {p['title']!r}" for k, p in enumerate(ps) if p["is_supporting"]))
        print()
