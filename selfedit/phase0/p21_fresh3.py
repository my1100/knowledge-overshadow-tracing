"""Fresh set 3 (PREREG_M3SQ.md, M4 fix): a minimal confirmation set for the fixed M4, on targets used in no earlier item file.
PopQA: 500 targets, each with one distractor prompt (A/B/C) and one in-question prompt (QA, QB, N1-N4); helpful-context
B/E/F on the first 250 of them that have a fact template. EntityQuestions: helpful-context B/E/F on 40 unused test
items for each of the four relations with a fact template (P19, P17, P36, P50).
  build : python p21_fresh3.py build --out out_fresh3/items.jsonl
"""
import argparse
import csv
import glob
import json
import os
import random
import re
from collections import Counter, defaultdict

import numpy as np

from p19_generality import EQ_REL, QTPL, TPL


def tid_of(qid):
    m = re.match(r"pair:(\d+)\|", qid)
    return m.group(1) if m else qid.split(":")[-1]


def cmd_build(args):
    from common import alias_match, normalize, read_jsonl, write_jsonl
    from p5_context import FACT
    from p6_grounding import PRON
    used, used_eq = set(), set()
    files = ["out_selfread/examples.jsonl", "out_prov/examples.jsonl", "out_context/items.jsonl", "out_ground/items.jsonl",
             "out_method/items.jsonl", "out_fresh/items.jsonl", "out_confirm2/items.jsonl", "out_gen/items.jsonl"] + \
        glob.glob("out_confirm/results.jsonl.shard*")
    for f in files:
        if os.path.exists(f):
            for r in read_jsonl(f):
                t = str(r.get("target") or tid_of(r["qid"]))
                (used_eq if t.startswith("eq") else used).add(t)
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
    amap = defaultdict(set)
    for r in rows:
        amap[normalize(r["obj"])] |= set(json.loads(r["possible_answers"]))
    rng = random.Random(6)
    cand = [r for r in rows if r["prop"] in partners and str(r["id"]) not in old_t]
    rng.shuffle(cand)
    items, nat_t = [], []
    for r in cand:
        if len(nat_t) >= args.n_targets:
            break
        R, rel, q, t = r["subj"], r["prop"], r["question"], str(r["id"])
        al = json.loads(r["possible_answers"])
        s_pop = max(1, int(r["s_pop"]))
        ok_p = [(pid, x) for pid, x in partners[rel].items()
                if np.log10(max(1, x["p_pop"]) / s_pop) >= cut and normalize(x["partner"]) not in normalize(R)
                and normalize(R) not in normalize(x["partner"]) and not any(alias_match(a, al) for a in x["p_aliases"])
                and not any(alias_match(a, x["p_aliases"]) for a in al)]
        if not ok_p or R not in q or not q.endswith("?"):
            continue
        pid, x = ok_p[rng.randrange(len(ok_p))]
        base = {"kind": "natural", "cond": "N", "target": t, "rel": rel, "subj": R, "partner": x["partner"], "r_qid": f"R_solo:{t}",
                "question": q, "aliases": al, "p_aliases": x["p_aliases"], "obj_R": r["obj"], "obj_P": obj.get(pid), "dataset": "PopQA"}
        tp, tq = rng.choice(sorted(TPL)), rng.choice(sorted(QTPL))
        items.append(dict(base, qid=f"f3:{t}|{pid}|{tp}", family="F3_distractor", template=tp, user=TPL[tp].format(P=x["partner"], R=R, q=q)))
        items.append(dict(base, qid=f"f3q:{t}|{pid}|{tq}", family="F3_inq", template=tq, user=QTPL[tq](x["partner"], q)))
        nat_t.append((t, r, pid, x))

    def ctx(fam, t, rel, R, q, oR, P, oP, al, pal, ds):
        fR, fP = FACT[rel].format(s=R, o=oR), FACT[rel].format(s=P, o=oP)
        for c, u in {"B": f"{fR} {q}", "E": f"I came across {R} recently. {PRON[rel].format(o=oR)} {q}", "F": f"{fR} {fP} {q}"}.items():
            items.append({"qid": f"{fam}:{c}:{t}", "kind": "context", "cond": c, "family": fam, "target": t, "rel": rel, "subj": R,
                          "partner": P, "question": q, "aliases": al, "p_aliases": pal, "obj_R": oR, "obj_P": oP,
                          "r_qid": f"R_solo:{t}", "user": u, "dataset": ds})
    n_ctx = 0
    for t, r, pid, x in nat_t:
        if n_ctx >= args.n_ctx:
            break
        rel, R, oR, oP = r["prop"], r["subj"], r["obj"], obj.get(pid)
        if rel not in FACT or not oR or not oP or normalize(oR) in normalize(R) or normalize(R) in normalize(oR):
            continue
        ctx("F3_ctx", t, rel, R, r["question"], oR, x["partner"], oP, json.loads(r["possible_answers"]), x["p_aliases"], "PopQA")
        n_ctx += 1
    n_eq = Counter()
    for P, (rel, pat) in EQ_REL.items():
        if rel not in FACT:
            continue
        d = json.load(open(f"data_eq/raw/dataset/test/{P}.test.json"))
        idx = list(range(len(d)))
        rng.shuffle(idx)
        for i in idx:
            if n_eq[P] >= args.eq_per_rel:
                break
            t = f"eq{P}_{i}"
            m = re.match(pat, d[i]["question"])
            if t in used_eq or not m:
                continue
            R, ans = m.group(1), d[i]["answers"]
            al = sorted(set(ans) | set().union(*[amap.get(normalize(a), set()) for a in ans]))
            ok_p = [(pid, x) for pid, x in partners[rel].items() if obj.get(pid)
                    and normalize(x["partner"]) not in normalize(R) and normalize(R) not in normalize(x["partner"])
                    and not any(alias_match(a, al) for a in x["p_aliases"]) and not any(alias_match(a, x["p_aliases"]) for a in al)]
            if not ok_p or normalize(ans[0]) in normalize(R):
                continue
            pid, x = ok_p[rng.randrange(len(ok_p))]
            ctx("F3_eqctx", t, rel, R, d[i]["question"], ans[0], x["partner"], obj[pid], al, x["p_aliases"], "EQ")
            n_eq[P] += 1
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, items)
    meta = {"popqa_targets": len(nat_t), "popqa_ctx_targets": n_ctx, "eq_ctx_targets": dict(n_eq),
            "families": dict(Counter(i["family"] + ":" + i["kind"] for i in items))}
    json.dump(meta, open(args.out + ".meta.json", "w"), indent=1)
    print(f"[build] {meta}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("build")
    a.add_argument("--out", required=True); a.add_argument("--n_targets", type=int, default=500)
    a.add_argument("--n_ctx", type=int, default=250); a.add_argument("--eq_per_rel", type=int, default=40)
    cmd_build(ap.parse_args())


if __name__ == "__main__":
    main()
