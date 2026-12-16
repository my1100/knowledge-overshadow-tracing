import collections, glob, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import m0_baseline as m0
import m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
R, O2 = ld("out_combo/records*.jsonl"), ld("out_o2heads/records.part*.jsonl")
c = collections.Counter(); ex = collections.defaultdict(list)
for i in R:
    o = O2[i]; q = items[i]["r"]["question"]; s = o["subject"].strip()
    if o["subject_src"] != "selfq":
        k = "fallback"
    elif m0.norm(s) in m0.norm(q):
        k = "in question"
    else:
        ps = items[i]["r"]["paragraphs"]
        sup = any(p["is_supporting"] and m0.norm(s) in m0.norm(p["title"] + " " + p["paragraph_text"]) for p in ps)
        golds = [items[i]["r"]["answer"]] + list(items[i]["r"].get("answer_aliases") or [])
        k = "not in question: " + ("is the gold answer" if m0.correct(s, golds)[0] else "is the draft answer" if m0.norm(s) == m0.norm(items[i]["g"]["final"]) else "in a supporting paragraph" if sup else "elsewhere only")
    c[k] += 1; ex[k].append((q, s))
    c[i[:4] + " | " + ("in question" if k == "in question" else "other")] += 1
for k, v in sorted(c.items()):
    print(k, v)
for k in ex:
    print("\n", k)
    for q, s in ex[k][:4]:
        print("  ", repr(q), "->", repr(s))
