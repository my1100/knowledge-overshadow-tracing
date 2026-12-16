"""Implied-context test (2026-12-01; PREREG_M3SQ.md): helpful context that implies the answer without stating it.

"{R} is located in the same country as {A}. {question about R}" -- A is the most popular PopQA subject with the same
relation and the same answer. If the model knows A, the context gives the answer, but the answer string is never written
in the prompt, so M4's 'stated' check cannot see it. Targets are used in no earlier item file.
Also written: anchors.jsonl (the bare question about each anchor), to check that the model knows A.
  build : python p23_implied.py build --out out_implied/items.jsonl
"""
import argparse
import csv
import glob
import json
import os
import random
import re
from collections import Counter, defaultdict

IMPLY = {"country": "{R} is located in the same country as {A}.",
         "place of birth": "{R} was born in the same city as {A}.",
         "author": "{R} was written by the same author as {A}.",
         "director": "{R} was directed by the same director as {A}.",
         "screenwriter": "{R} was written by the same screenwriter as {A}.",
         "producer": "{R} was produced by the same producer as {A}.",
         "composer": "The music of {R} was composed by the same composer as {A}.",
         "father": "{R} has the same father as {A}.",
         "sport": "{R} plays the same sport as {A}."}


def tid_of(qid):
    m = re.match(r"pair:(\d+)\|", qid)
    return m.group(1) if m else qid.split(":")[-1]


def cmd_build(args):
    from common import normalize, read_jsonl, write_jsonl
    used = set()
    files = ["out_selfread/examples.jsonl", "out_prov/examples.jsonl", "out_context/items.jsonl", "out_ground/items.jsonl",
             "out_method/items.jsonl", "out_fresh/items.jsonl", "out_confirm2/items.jsonl", "out_gen/items.jsonl",
             "out_fresh3/items.jsonl", "out_implied/items.jsonl", "out_m3sq/items.jsonl"] + glob.glob("out_confirm/results.jsonl.shard*")
    files += [f for f in (args.exclude or []) if f not in files]
    for f in files:
        if os.path.exists(f):
            for r in read_jsonl(f):
                used.add(str(r.get("target") or tid_of(r["qid"])))
    used |= {tid_of(p["qid"]) for p in read_jsonl("data_gng/pairs.jsonl")}
    csv.field_size_limit(10 ** 8)
    rows = list(csv.DictReader(open("data_context/popQA.tsv"), delimiter="\t"))
    by = defaultdict(list)                                  # (relation, normalized answer) -> rows
    for r in rows:
        if r["prop"] in IMPLY:
            by[(r["prop"], normalize(r["obj"]))].append(r)
    rng = random.Random(args.seed)
    cand = [r for r in rows if r["prop"] in IMPLY and str(r["id"]) not in used and r["subj"] in r["question"]
            and r["question"].endswith("?")]
    rng.shuffle(cand)
    items, anchors, n = [], {}, Counter()
    for r in cand:
        if sum(n.values()) >= args.n:
            break
        rel = r["prop"]
        if n[rel] >= args.per_rel:
            continue
        R, q, t = r["subj"], r["question"], str(r["id"])
        pool = [a for a in by[(rel, normalize(r["obj"]))] if str(a["id"]) != t and normalize(a["subj"]) != normalize(R)
                and normalize(R) not in normalize(a["subj"]) and normalize(a["subj"]) not in normalize(R)
                and int(a["s_pop"]) > int(r["s_pop"])]
        if not pool:
            continue
        A = max(pool, key=lambda a: int(a["s_pop"]))
        al = json.loads(r["possible_answers"])
        # the answer must not be written in the prompt: neither in the subject nor in the anchor's name
        u = IMPLY[rel].format(R=R, A=A["subj"]) + " " + q
        if any(f" {normalize(x)} " in f" {normalize(u)} " for x in al if normalize(x)):
            continue
        items.append({"qid": f"imp:{t}|{A['id']}", "kind": "context", "cond": "I", "family": args.family, "target": t, "rel": rel,
                      "subj": R, "partner": A["subj"], "anchor_qid": f"anc:{A['id']}", "question": q, "aliases": al,
                      "p_aliases": json.loads(A["possible_answers"]), "obj_R": r["obj"], "user": u, "dataset": "PopQA"})
        anchors[f"anc:{A['id']}"] = {"qid": f"anc:{A['id']}", "kind": "natural", "cond": "N", "family": "ANCHOR",
                                     "target": f"anc{A['id']}", "subj": A["subj"], "partner": None, "question": A["question"],
                                     "aliases": json.loads(A["possible_answers"]), "p_aliases": [], "user": A["question"]}
        n[rel] += 1
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, items)
    write_jsonl(os.path.join(os.path.dirname(args.out), "anchors.jsonl"), list(anchors.values()))
    meta = {"n": len(items), "per_relation": dict(n), "anchors": len(anchors), "seed": args.seed,
            "unused candidates left": len(cand) - len(items)}
    json.dump(meta, open(args.out + ".meta.json", "w"), indent=1)
    print(f"[build] {meta}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("build")
    a.add_argument("--out", required=True); a.add_argument("--n", type=int, default=600)
    a.add_argument("--per_rel", type=int, default=80)
    a.add_argument("--seed", type=int, default=7); a.add_argument("--family", default="IMPLIED")
    a.add_argument("--exclude", nargs="*", default=[])
    cmd_build(ap.parse_args())


if __name__ == "__main__":
    main()
