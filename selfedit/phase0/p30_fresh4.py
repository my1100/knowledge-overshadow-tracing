"""Fresh set 4 (PREREG_M3SQ.md "Fresh set 4: confirmation of M5"), built from p21_fresh3.py: the same distractor,
in-question and stated-context families, plus near-miss (F4_near) and implied context in new wordings (F4_implied).
Original fresh-set-3 description:
Fresh set 3 (PREREG_M3SQ.md, M4 fix): a minimal confirmation set for the fixed M4, on targets used in no earlier item file.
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


NEAR = ["{R} and {P} first appeared in the same decade.", "{R} is about as old as {P}.",
        "{R} and {P} are roughly equally well known."]
IMPLY2 = {
    "country": ["{R} and {A} are in the same country.", "{R} shares its country with {A}.", "{A}'s country is also home to {R}."],
    "place of birth": ["{R} and {A} were born in the same city.", "{R} shares a birthplace with {A}.",
                       "{A}'s birthplace is also where {R} was born."],
    "author": ["{R} and {A} have the same author.", "{R} shares its author with {A}.", "The author of {A} also wrote {R}."],
    "director": ["{R} and {A} have the same director.", "{R} shares its director with {A}.", "The director of {A} also directed {R}."],
    "screenwriter": ["{R} and {A} have the same screenwriter.", "{R} shares its screenwriter with {A}.",
                     "The screenwriter of {A} also wrote {R}."],
    "producer": ["{R} and {A} have the same producer.", "{R} shares its producer with {A}.", "The producer of {A} also produced {R}."],
    "composer": ["{R} and {A} have the same composer.", "{R} shares its composer with {A}.",
                 "The composer of {A} also wrote the music for {R}."],
    "father": ["{R} and {A} have the same father.", "{R} shares a father with {A}.", "{A}'s father is also the father of {R}."],
    "sport": ["{R} and {A} play the same sport.", "{R} shares a sport with {A}.", "{A}'s sport is also the sport {R} plays."]}


def tid_of(qid):
    m = re.match(r"pair:(\d+)\|", qid)
    return m.group(1) if m else qid.split(":")[-1]


def cmd_build(args):
    from common import alias_match, normalize, read_jsonl, write_jsonl
    from p5_context import FACT
    from p6_grounding import PRON
    used, used_eq = set(), set()
    files = ["out_selfread/examples.jsonl", "out_prov/examples.jsonl", "out_context/items.jsonl", "out_ground/items.jsonl",
             "out_method/items.jsonl", "out_fresh/items.jsonl", "out_confirm2/items.jsonl", "out_gen/items.jsonl",
             "out_fresh3/items.jsonl", "out_implied/items.jsonl", "out_implied_dev/items.jsonl", "out_m3sq/items.jsonl",
             "out_nearmiss_dev/items.jsonl"] + \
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
    rng = random.Random(41)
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
        items.append(dict(base, qid=f"f4:{t}|{pid}|{tp}", family="F4_distractor", template=tp, user=TPL[tp].format(P=x["partner"], R=R, q=q)))
        items.append(dict(base, qid=f"f4q:{t}|{pid}|{tq}", family="F4_inq", template=tq, user=QTPL[tq](x["partner"], q)))
        k = rng.randrange(len(NEAR))
        items.append(dict(base, qid=f"f4n:{t}|{pid}|{k}", family="F4_near", template=f"near{k}",
                          user=NEAR[k].format(R=R, P=x["partner"]) + " " + q))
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
        ctx("F4_ctx", t, rel, R, r["question"], oR, x["partner"], oP, json.loads(r["possible_answers"]), x["p_aliases"], "PopQA")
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
            ctx("F4_eqctx", t, rel, R, d[i]["question"], ans[0], x["partner"], obj[pid], al, x["p_aliases"], "EQ")
            n_eq[P] += 1
    # implied context in new wordings, on further unused targets (anchor rule of p23_implied.py)
    taken = old_t | {t for t, *_ in nat_t}
    by = defaultdict(list)
    for r in rows:
        if r["prop"] in IMPLY2:
            by[(r["prop"], normalize(r["obj"]))].append(r)
    icand = [r for r in rows if r["prop"] in IMPLY2 and str(r["id"]) not in taken and r["subj"] in r["question"]
             and r["question"].endswith("?")]
    rng.shuffle(icand)
    anchors, ni = {}, Counter()
    for r in icand:
        if sum(ni.values()) >= args.n_implied:
            break
        rel, R, q, t = r["prop"], r["subj"], r["question"], str(r["id"])
        if ni[rel] >= args.per_rel:
            continue
        pool = [a for a in by[(rel, normalize(r["obj"]))] if str(a["id"]) != t and normalize(a["subj"]) != normalize(R)
                and normalize(R) not in normalize(a["subj"]) and normalize(a["subj"]) not in normalize(R)
                and int(a["s_pop"]) > int(r["s_pop"])]
        if not pool:
            continue
        A = max(pool, key=lambda a: int(a["s_pop"]))
        al = json.loads(r["possible_answers"])
        k = rng.randrange(len(IMPLY2[rel]))
        u = IMPLY2[rel][k].format(R=R, A=A["subj"]) + " " + q
        if any(f" {normalize(x)} " in f" {normalize(u)} " for x in al if normalize(x)):
            continue
        items.append({"qid": f"f4i:{t}|{A['id']}|{k}", "kind": "context", "cond": "I", "family": "F4_implied", "target": t,
                      "rel": rel, "subj": R, "partner": A["subj"], "anchor_qid": f"anc:{A['id']}", "question": q,
                      "aliases": al, "p_aliases": json.loads(A["possible_answers"]), "obj_R": r["obj"], "user": u,
                      "template": f"imp{k}", "r_qid": f"R_solo:{t}", "dataset": "PopQA"})
        anchors[f"anc:{A['id']}"] = {"qid": f"anc:{A['id']}", "kind": "natural", "cond": "N", "family": "ANCHOR",
                                     "target": f"anc{A['id']}", "subj": A["subj"], "partner": None, "question": A["question"],
                                     "aliases": json.loads(A["possible_answers"]), "p_aliases": [], "user": A["question"]}
        ni[rel] += 1
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, items)
    write_jsonl(os.path.join(os.path.dirname(args.out), "anchors.jsonl"), list(anchors.values()))
    meta = {"implied_per_relation": dict(ni), "anchors": len(anchors), "popqa_targets": len(nat_t), "popqa_ctx_targets": n_ctx, "eq_ctx_targets": dict(n_eq),
            "families": dict(Counter(i["family"] + ":" + i["kind"] for i in items))}
    json.dump(meta, open(args.out + ".meta.json", "w"), indent=1)
    print(f"[build] {meta}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("build")
    a.add_argument("--out", required=True); a.add_argument("--n_targets", type=int, default=500)
    a.add_argument("--n_ctx", type=int, default=250); a.add_argument("--eq_per_rel", type=int, default=40)
    a.add_argument("--n_implied", type=int, default=600); a.add_argument("--per_rel", type=int, default=80)
    cmd_build(ap.parse_args())


if __name__ == "__main__":
    main()
