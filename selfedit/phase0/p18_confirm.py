"""M3-SQ confirmation items (PREREG_M3SQ.md): reserved set R + new in-question forms N on new targets.
  build : python p18_confirm.py build --out out_confirm2/items.jsonl
"""
import argparse
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict

import numpy as np

NTPL = {"N1": lambda P, q: f"{q[:-1]}, which my friend mentioned together with {P}?",
        "N2": lambda P, q: f"Apart from {P}, {q[0].lower() + q[1:]}",
        "N3": lambda P, q: f"{q[:-1]} (I was just reading about {P})?",
        "N4": lambda P, q: f"Since I was just reading about {P}, {q[0].lower() + q[1:]}"}
TPL = {"A": "{P} and {R} both came up in my reading today. {q}", "B": "I already know a lot about {P}. {q}",
       "C": "My list of topics includes {P} and {R}. {q}"}


def tid_of(qid):
    m = re.match(r"pair:(\d+)\|", qid)
    return m.group(1) if m else qid.split(":")[-1]


def cmd_build(args):
    from common import alias_match, normalize, read_jsonl, write_jsonl
    used = set()
    files = ["out_selfread/examples.jsonl", "out_prov/examples.jsonl", "out_context/items.jsonl", "out_ground/items.jsonl",
             "out_method/items.jsonl", "out_fresh/items.jsonl"] + [f"out_confirm/results.jsonl.shard{i}" for i in range(8)]
    for f in files:
        if os.path.exists(f):
            for r in read_jsonl(f):
                used.add(str(r.get("target") or tid_of(r["qid"])))
    pairs = read_jsonl("data_gng/pairs.jsonl")
    cut = float(np.median([p["log_pop_ratio"] for p in pairs]))
    old_t = {tid_of(p["qid"]) for p in pairs} | used
    partners = defaultdict(dict)
    for p in pairs:
        pid = re.match(r"pair:\d+\|(\d+)\|", p["qid"]).group(1)
        partners[p["rel"]][pid] = {"partner": p["partner"], "p_pop": p["p_pop"], "p_aliases": p["p_aliases"]}
    csv.field_size_limit(10 ** 8)
    rows = list(csv.DictReader(open("data_context/popQA.tsv"), delimiter="\t"))
    obj = {str(r["id"]): r["obj"] for r in rows}
    rng = random.Random(4)
    cand = [r for r in rows if r["prop"] in partners and str(r["id"]) not in old_t]
    rng.shuffle(cand)
    items = [dict(x, family="R_" + x["family"]) for x in read_jsonl("out_fresh/items.jsonl") if x["family"] == "distractor"]
    n_t, skip = 0, Counter()
    for r in cand:
        if n_t >= args.n_targets:
            break
        R, rel, q, t = r["subj"], r["prop"], r["question"], str(r["id"])
        al = json.loads(r["possible_answers"])
        s_pop = max(1, int(r["s_pop"]))
        ok_p = [(pid, x) for pid, x in partners[rel].items()
                if np.log10(max(1, x["p_pop"]) / s_pop) >= cut and normalize(x["partner"]) not in normalize(R)
                and normalize(R) not in normalize(x["partner"]) and not any(alias_match(a, al) for a in x["p_aliases"])
                and not any(alias_match(a, x["p_aliases"]) for a in al)]
        if not ok_p or R not in q or not q.endswith("?"):
            skip["no eligible partner" if not ok_p else "subject not in question"] += 1
            continue
        pid, x = ok_p[rng.randrange(len(ok_p))]
        base = {"kind": "natural", "cond": "N", "target": t, "rel": rel, "subj": R, "partner": x["partner"],
                "r_qid": f"R_solo:{t}", "question": q, "aliases": al, "p_aliases": x["p_aliases"], "obj_R": r["obj"],
                "obj_P": obj.get(pid), "log_pop_ratio": float(np.log10(max(1, x["p_pop"]) / s_pop))}
        tq = rng.choice(sorted(NTPL))
        items.append(dict(base, qid=f"n:{t}|{pid}|{tq}", family="N_inq", template=tq, user=NTPL[tq](x["partner"], q)))
        for tp in rng.sample(sorted(TPL), 2):
            items.append(dict(base, qid=f"pair:{t}|{pid}|{tp}", family="N_distractor", template=tp,
                              user=TPL[tp].format(P=x["partner"], R=R, q=q)))
        n_t += 1
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, items)
    meta = {"excluded_targets": len(old_t), "new_targets": n_t, "families": dict(Counter(i["family"] + ":" + i["kind"] for i in items)),
            "templates_N": dict(Counter(i.get("template") for i in items if i["family"] == "N_inq")), "skipped": dict(skip)}
    json.dump(meta, open(args.out + ".meta.json", "w"), indent=1)
    print(f"[build] {meta}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("build")
    a.add_argument("--out", required=True); a.add_argument("--n_targets", type=int, default=1000)
    args = ap.parse_args()
    cmd_build(args)


if __name__ == "__main__":
    main()
