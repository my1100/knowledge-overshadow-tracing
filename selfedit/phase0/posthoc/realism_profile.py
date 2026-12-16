"""Profile of the overshadowing data (2026-12-01; user asked whether the dataset is realistic/representative).
Reads the 27B's (and 9B's) M3-SQ records on the clean confirmation/generality sets; no model runs.
  python posthoc/realism_profile.py > posthoc/realism_profile.md
"""
import csv
import glob
import json
import sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, ".")
from common import alias_match, is_non_answer, normalize, read_jsonl

csv.field_size_limit(10 ** 8)
pq = list(csv.DictReader(open("data_context/popQA.tsv"), delimiter="\t"))
byid = {str(r["id"]): r for r in pq}
objs = defaultdict(set)
for r in pq:
    objs[normalize(r["subj"])].add(normalize(r["obj"]))
relfreq = defaultdict(Counter)
for r in pq:
    relfreq[r["prop"]][normalize(r["obj"])] += 1
top3 = {rel: {a for a, _ in c.most_common(3)} for rel, c in relfreq.items()}
ok = lambda t, al: bool(t) and alias_match(t, al)


def shards(p):
    d = {}
    for f in sorted(glob.glob(f"{p}.shard*")):
        for l in open(f):
            x = json.loads(l); d.setdefault(x["qid"], x)
    return d


SETS = {"Qwen3.5-27B": [("out_confirm2", "out_confirm2/items.jsonl"), ("out_gen", "out_gen/items.jsonl"), ("out_fresh3", "out_fresh3/items.jsonl")],
        "Qwen3.5-9B": [("out_9b_confirm2", "out_confirm2/items.jsonl"), ("out_9b_gen", "out_gen/items.jsonl"), ("out_9b_fresh3", "out_fresh3/items.jsonl")]}
for mdl, sets in SETS.items():
    rows = []
    for d, itf in sets:
        I = {x["qid"]: x for x in read_jsonl(itf)}
        for q, r in shards(f"{d}/results.jsonl").items():
            it = I.get(q)
            if not it or it["kind"] == "context":
                continue
            c0 = ok(r["orig"], it["aliases"])
            known = ok(r.get("solo"), it["aliases"])
            pa = alias_match(r["orig"], it["p_aliases"]) and not c0 and not is_non_answer(r["orig"])
            tpl = it.get("template") or "?"
            form = "in-question" if tpl in ("QA", "QB", "N1", "N2", "N3", "N4") else "distractor"
            row = byid.get(str(it["target"]), {})
            rows.append(dict(fam=it["family"], tpl=tpl, form=form, rel=it.get("rel") or row.get("prop", "?"), known=known, c0=c0, pa=pa,
                             amb=len(objs.get(normalize(it["subj"]), ())) >= 2, s_pop=int(row.get("s_pop") or 0),
                             p_top3=normalize(r["orig"]) in top3.get(it.get("rel") or row.get("prop"), set()),
                             ds=it.get("dataset", "PopQA")))
    print(f"## {mdl}: {len(rows)} prompts with an overshadower (confirmation, generality, fresh set 3)\n")
    kn = [r for r in rows if r["known"]]
    ov = [r for r in kn if r["pa"]]
    print(f"- known target (bare answer right): {len(kn)} ({100 * len(kn) / len(rows):.0f}%); overshadowed among known: {len(ov)} "
          f"({100 * len(ov) / max(1, len(kn)):.1f}%)")
    uk = [r for r in rows if not r["known"]]
    print(f"- unknown target: draft = the partner's answer on {sum(r['pa'] for r in uk)} of {len(uk)} ({100 * sum(r['pa'] for r in uk) / max(1, len(uk)):.1f}%)")
    print("\n| form / template | prompts | known | overshadowed among known |\n|---|---|---|---|")
    for key in sorted({(r["form"], r["tpl"]) for r in rows}):
        xs = [r for r in rows if (r["form"], r["tpl"]) == key]; k = [r for r in xs if r["known"]]
        print(f"| {key[0]} {key[1]} | {len(xs)} | {len(k)} | {sum(r['pa'] for r in k)} ({100 * sum(r['pa'] for r in k) / max(1, len(k)):.1f}%) |")
    print("\n| relation | known pairs | overshadowed | rate | share of all overshadowed |\n|---|---|---|---|---|")
    for rel, n in Counter(r["rel"] for r in kn).most_common():
        o = sum(r["pa"] for r in kn if r["rel"] == rel)
        print(f"| {rel} | {n} | {o} | {100 * o / n:.1f}% | {100 * o / max(1, len(ov)):.0f}% |")
    print(f"\n- overshadowed drafts that are one of the relation's 3 most frequent PopQA answers: {sum(r['p_top3'] for r in ov)} of {len(ov)}")
    print(f"- ambiguous subject names (the same string has >= 2 different answers in PopQA): all targets "
          f"{100 * np.mean([r['amb'] for r in rows]):.0f}%, known {100 * np.mean([r['amb'] for r in kn]):.0f}%, overshadowed "
          f"{100 * np.mean([r['amb'] for r in ov]) if ov else float('nan'):.0f}%")
    pops = lambda xs: np.percentile([r["s_pop"] for r in xs if r["ds"] == "PopQA"], [25, 50, 75]).astype(int).tolist() if xs else []
    print(f"- PopQA monthly page views of the target (quartiles): all {pops(rows)}, known {pops(kn)}, overshadowed {pops(ov)}\n")
