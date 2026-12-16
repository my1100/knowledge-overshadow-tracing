import collections, glob, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import m0_baseline as m0, m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
RUNS = [ld(p) for p in ("out_combo/records*.jsonl", "out_strength/records.part*.jsonl", "out_amprules/records.part*.jsonl",
        "out_global/records.part*.jsonl", "out_o2heads/records.part*.jsonl", "out_filter/records.part*.jsonl")]
W = list(RUNS[0])
def grp(it):
    if it["confirmed"]: return "confirmed overshadowing"
    if it["loose_stands"] or it["cause"] == "overshadowing by a distractor": return "other overshadowing (K5 stands)"
    return it["cause"]
ok = lambda i, a: m0.norm(a) != m0.norm(items[i]["g"]["final"]) and m0.correct(a, [items[i]["r"]["answer"]] + list(items[i]["r"].get("answer_aliases") or []))[0]
nfix = {i: sum(ok(i, v["answer"]) for R in RUNS if i in R for k, v in R[i]["arms"].items() if "rerun" not in k and "repro" not in k and "self-check" not in k) for i in W}
narm = {i: sum(1 for R in RUNS if i in R for k in R[i]["arms"] if "rerun" not in k and "repro" not in k and "self-check" not in k) for i in W}
OS = {"confirmed overshadowing", "other overshadowing (K5 stands)", "other"}
print("| group | items | fixed by >= 1 arm | >= 3 arms | >= 10 arms | median arms fixing (of fixed) |\n|---|---|---|---|---|---|")
G = collections.defaultdict(list)
for i in W: G[grp(items[i])].append(i)
for g, ii in list(G.items()) + [("overshadowing set", [i for i in W if grp(items[i]) in OS]), ("rest", [i for i in W if grp(items[i]) not in OS]), ("all", W)]:
    f = sorted(nfix[i] for i in ii if nfix[i])
    print(f"| {g} | {len(ii)} | {sum(nfix[i] >= 1 for i in ii)} | {sum(nfix[i] >= 3 for i in ii)} | {sum(nfix[i] >= 10 for i in ii)} | {f[len(f)//2] if f else 0} |")
print("arms per item:", min(narm.values()), max(narm.values()))
