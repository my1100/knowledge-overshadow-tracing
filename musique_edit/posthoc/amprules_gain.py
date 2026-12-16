import glob, json, os, sys
HERE = "/mnt/nlpgpu-io1/data/mariey/musique_edit"; sys.path.insert(0, HERE)
import m0_baseline as m0, m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
R = [json.loads(l) for f in sorted(glob.glob(f"{HERE}/out_amprules/records.part*.jsonl")) for l in open(f)]
ok = lambda i, a: m0.norm(a) != m0.norm(items[i]["g"]["final"]) and m0.correct(a, [items[i]["r"]["answer"]] + list(items[i]["r"].get("answer_aliases") or []))[0]
for arm in ("subject x3", "top-1 amplification", "amplify |z| >= 12", "subject redirect"):
    g = [r for r in R if ok(r["id"], r["arms"][arm]["answer"]) and not ok(r["id"], r["arms"]["power (rerun)"]["answer"])]
    print(arm, "gains", len(g), "on prompts with no outlier clause:", sum(not r["sel"] for r in g), [items[r["id"]]["r"]["answer"] for r in g])
x3 = {r["id"] for r in R if ok(r["id"], r["arms"]["subject x3"]["answer"])}; rr = {r["id"] for r in R if ok(r["id"], r["arms"]["power (rerun)"]["answer"])}
print("union rerun|x3", len(x3 | rr)); nos = [r for r in R if not r["sel"]]
print("no-outlier prompts", len(nos), "subject x3 fixed", sum(ok(r["id"], r["arms"]["subject x3"]["answer"]) for r in nos), "changed", sum(m0.norm(r["arms"]["subject x3"]["answer"]) != m0.norm(items[r["id"]]["g"]["final"]) for r in nos))
