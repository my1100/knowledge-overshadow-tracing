import glob, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import m0_baseline as m0, m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
G, Cb = ld("out_global/records.part*.jsonl"), ld("out_combo/records*.jsonl")
ok = lambda i, a: m0.norm(a) != m0.norm(items[i]["g"]["final"]) and m0.correct(a, [items[i]["r"]["answer"]] + list(items[i]["r"].get("answer_aliases") or []))[0]
def grp(it):
    if it["confirmed"]: return "confirmed"
    if it["loose_stands"] or it["cause"] == "overshadowing by a distractor": return "other overshadowing"
    return it["cause"]
for g in ("confirmed", "other overshadowing", "other"):
    ii = [i for i in Cb if grp(items[i]) == g]
    o2 = {i for i in ii if ok(i, G[i]["arms"]["o2 l1 attn"]["answer"])}
    ou = {i for i in ii if ok(i, Cb[i]["arms"]["outlier | 64 heads | power"]["answer"])}
    print(f"{g}: n {len(ii)} | o2 {len(o2)} | outlier {len(ou)} | both {len(o2 & ou)} | either {len(o2 | ou)}")
    if g != "other":
        for i in ii:
            print(f"   {'O2 ' if i in o2 else '   '}{'OUT' if i in ou else '   '} {items[i]['r']['question'][:70]!r} gold {items[i]['r']['answer'][:20]!r} draft {items[i]['g']['final'][:25]!r}")
