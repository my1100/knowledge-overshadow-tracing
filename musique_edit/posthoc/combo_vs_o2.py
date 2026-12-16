"""Offline: option 2 lambda 1 attention (out_global) vs clause outlier | 64 heads | power (out_combo), 128 wrong items."""
import collections, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import m8_olmo_combo as C8
import m0_baseline as m0
import m3_olmo_e2e as E
from m1_olmo_cause import holds
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
G, R, S = ld("out_global/records.part*.jsonl"), ld("out_combo/records*.jsonl"), C8.signals()
gold = lambda it: [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or [])
def right(it, a):
    return it["base_right"] if m0.norm(a) == m0.norm(it["g"]["final"]) else bool(m0.correct(a, gold(it))[0])
A, B = "o2 l1 attn", "outlier | 64 heads | power"
W = [i for i in R]
fa = {i for i in W if right(items[i], G[i]["arms"][A]["answer"])}
fb = {i for i in W if right(items[i], R[i]["arms"][B]["answer"])}
print(f"fixed: o2 {len(fa)}, outlier {len(fb)}, both {len(fa & fb)}, only o2 {len(fa - fb)}, only outlier {len(fb - fa)}, union {len(fa | fb)}")
allc = set().union(*[{i for i in W if right(items[i], R[i]["arms"][a]["answer"])} for a in C8.ARMS])
print(f"union of all 25 combo arms {len(allc)}; o2 fixes outside it {len(fa - allc)}; o2 + all combo {len(fa | allc)}")
grp = lambda it: "confirmed" if it["confirmed"] else ("other overshadowing" if (it["loose_stands"] or it["cause"] == "overshadowing by a distractor") else it["cause"])
print("\nby cause (n / o2 fixed / outlier fixed / outlier edits prompt):")
for g, n in collections.Counter(grp(items[i]) for i in W).most_common():
    ii = [i for i in W if grp(items[i]) == g]
    print(f"  {g}: {n} / {len(fa & set(ii))} / {len(fb & set(ii))} / {sum(bool(R[i]['sel']['outlier']) for i in ii)}")
print("\nby hops (n / o2 / outlier):")
for h in ("2hop", "3hop", "4hop"):
    ii = {i for i in W if i.startswith(h)}
    print(f"  {h}: {len(ii)} / {len(fa & ii)} / {len(fb & ii)}")
# what each edit touches
def para_kind(it):
    ps = it["r"]["paragraphs"]
    return ["sup" if p["is_supporting"] else ("wrong" if holds(p, it["g"]["final"]) else "other") for p in ps]
pm = collections.defaultdict(list)
for i in W:
    for k, a in zip(para_kind(items[i]), G[i]["stats"]["o2 l1"]["para_mean"]):
        pm[k].append(a)
print("\noption 2 lambda 1, mean alpha per paragraph: " + "; ".join(f"{k} {np.mean(v):.3f} (n {len(v)})" for k, v in pm.items()))
low = lambda i, kind: [a for k, a in zip(para_kind(items[i]), G[i]["stats"]["o2 l1"]["para_mean"]) if k == kind]
print("  wrong-answer paragraph has the lowest mean alpha of 20:",
      sum(1 for i in W if low(i, "wrong") and min(low(i, "wrong")) == min(G[i]["stats"]["o2 l1"]["para_mean"])), "of",
      sum(1 for i in W if low(i, "wrong")))
print("  a supporting paragraph has the lowest:", sum(1 for i in W if low(i, "sup") and min(low(i, "sup")) == min(G[i]["stats"]["o2 l1"]["para_mean"])), "of", len(W))
print("  mean alpha over region tokens (median over prompts):", round(float(np.median([G[i]["stats"]["o2 l1"]["mean"] for i in W])), 3))
# outlier selection coverage
def osel(i):
    out = collections.Counter()
    k = para_kind(items[i])
    for u, (d, w) in R[i]["sel"]["outlier"].items():
        out[(d, k[S[i]["units"][int(u)]["doc"]])] += 1
    return out
nd = [i for i in W if any(d == "down" for d, _ in osel(i))]
nu = [i for i in W if any(d == "up" for d, _ in osel(i))]
haswrong = [i for i in W if "wrong" in para_kind(items[i])]
print(f"\noutlier rule: prompts edited {sum(bool(R[i]['sel']['outlier']) for i in W)}; with any suppressed clause {len(nd)}; with any amplified {len(nu)}; "
      f"amplify only {len(set(nu) - set(nd))}; suppress only {len(set(nd) - set(nu))}")
print(f"  prompts with a wrong-answer paragraph {len(haswrong)}; outlier suppresses a clause in one {sum(1 for i in haswrong if osel(i)[('down', 'wrong')])}; "
      f"suppresses a clause in a supporting paragraph {sum(1 for i in W if osel(i)[('down', 'sup')])} prompts; "
      f"amplifies in a supporting paragraph {sum(1 for i in W if osel(i)[('up', 'sup')])} prompts; amplifies in the wrong-answer paragraph {sum(1 for i in W if osel(i)[('up', 'wrong')])}")
tot = collections.Counter()
for i in W:
    tot.update(osel(i))
print("  clause counts:", dict(tot))
# the o2-only fixes
print("\no2-only fixes: what the outlier arm did")
c = collections.Counter()
for i in sorted(fa - fb):
    it, o = items[i], osel(i)
    ans = R[i]["arms"][B]["answer"]
    st = "no edit" if not R[i]["sel"]["outlier"] else ("unchanged" if m0.norm(ans) == m0.norm(it["g"]["final"]) else "changed, wrong")
    c[st] += 1
    wa = low(i, "wrong")
    print(f"- {i} [{grp(it)}] gold {it['r']['answer'][:25]!r} base {it['g']['final'][:25]!r} | outlier: {st}, sel {dict(o)} -> {ans[:30]!r} | o2 min para alpha {min(G[i]['stats']['o2 l1']['para_mean']):.2f}, wrong-para alpha {min(wa) if wa else float('nan'):.2f} | fixed by any combo arm {i in allc}")
print(c)
print("\noutlier-only fixes: o2's answer")
for i in sorted(fb - fa):
    it = items[i]
    a = G[i]["arms"][A]["answer"]
    print(f"- {i} [{grp(it)}] gold {it['r']['answer'][:25]!r} | o2 {'unchanged' if m0.norm(a) == m0.norm(it['g']['final']) else 'changed'} {a[:40]!r} | outlier sel {dict(osel(i))}")
# answers changed
ch = lambda recs, arm: sum(m0.norm(recs[i]["arms"][arm]["answer"]) != m0.norm(items[i]["g"]["final"]) for i in W)
print(f"\nanswers changed of 128 wrong: o2 {ch(G, A)}, outlier {ch(R, B)}")
rt = [i for i in G if items.get(i) and items[i]["base_right"]]
print(f"right items (o2 only): broken {sum(not right(items[i], G[i]['arms'][A]['answer']) for i in rt)} of {len(rt)}")
