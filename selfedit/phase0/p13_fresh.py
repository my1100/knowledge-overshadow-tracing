"""M3 replication on fresh targets + overshadower-in-the-question tests (2026-11-27). M3 itself is unchanged (p12_m3.py).

Families (all run with p12_m3.py run --items out_fresh/items.jsonl --diag):
  distractor    fresh natural pairs built exactly like out_method (p8_method.py build: same three templates, two per
                target, same partner pool and popularity cut), on PopQA targets used in NO earlier run or item file
                (out_selfread, out_prov, out_context, out_confirm, out_ground, out_method, data_gng pairs). Plus
                helpful-context prompts B / E / F on the first 250 of those targets whose answer is a named entity.
                -> the clean replication of the M3 test (same criteria).
  inq_clause    the same targets and partners, with the partner INSIDE the question sentence (one template per target):
                  QA  "{question without ?}, which came up alongside {P}?"
                  QB  "Thinking of {P}, {question, first letter lower-cased}"
                -> is a removable overshadower still found when the question itself mentions it?
  inq_name      natural PopQA questions whose subject's name contains the name of a >= 10x more popular PopQA subject
                of the same relation with a disjoint answer ("Province of Georgia" contains "Georgia"). Bare question;
                the overshadower is part of the subject, so removing it changes the question. One per target.
                Overshadowed = the draft matches the contained entity's answer. (Targets may overlap earlier sets.)
  build  : python p13_fresh.py build --out out_fresh/items.jsonl
  report : python p13_fresh.py report --results out_fresh/results.jsonl --out out_fresh/report.md
"""
import argparse
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict

import numpy as np


def tid_of(qid):
    m = re.match(r"pair:(\d+)\|", qid)
    return m.group(1) if m else qid.split(":")[-1]


def cmd_build(args):
    from common import alias_match, normalize, read_jsonl, write_jsonl
    from p5_context import FACT
    from p6_grounding import PRON
    used = set()
    files = ["out_selfread/examples.jsonl", "out_prov/examples.jsonl", "out_context/items.jsonl",
             "out_ground/items.jsonl", "out_method/items.jsonl"] + [f"out_confirm/results.jsonl.shard{i}" for i in range(8)]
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
    rng = random.Random(3)
    cand = [r for r in rows if r["prop"] in partners and str(r["id"]) not in old_t]
    rng.shuffle(cand)
    TPL = {"A": "{P} and {R} both came up in my reading today. {q}", "B": "I already know a lot about {P}. {q}",
           "C": "My list of topics includes {P} and {R}. {q}"}
    QTPL = {"QA": lambda P, q: f"{q[:-1]}, which came up alongside {P}?",
            "QB": lambda P, q: f"Thinking of {P}, {q[0].lower() + q[1:]}"}
    items, nat_t, skip = [], [], Counter()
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
            skip["no eligible partner" if not ok_p else "subject not in question"] += 1
            continue
        pid, x = ok_p[rng.randrange(len(ok_p))]
        base = {"kind": "natural", "cond": "N", "target": t, "rel": rel, "subj": R, "partner": x["partner"],
                "r_qid": f"R_solo:{t}", "question": q, "aliases": al, "p_aliases": x["p_aliases"], "obj_R": r["obj"],
                "obj_P": obj.get(pid), "log_pop_ratio": float(np.log10(max(1, x["p_pop"]) / s_pop))}
        for tp in rng.sample(sorted(TPL), 2):
            items.append(dict(base, qid=f"pair:{t}|{pid}|{tp}", family="distractor", template=tp,
                              user=TPL[tp].format(P=x["partner"], R=R, q=q)))
        tq = rng.choice(sorted(QTPL))
        items.append(dict(base, qid=f"qc:{t}|{pid}|{tq}", family="inq_clause", template=tq, user=QTPL[tq](x["partner"], q)))
        nat_t.append((t, r, pid, x))
    ctx_t = 0
    for t, r, pid, x in nat_t:
        if ctx_t >= args.n_ctx:
            break
        rel, R, q = r["prop"], r["subj"], r["question"]
        oR, oP = r["obj"], obj.get(pid)
        if rel not in FACT or not oR or not oP or normalize(oR) in normalize(R) or normalize(R) in normalize(oR):
            continue
        fR, fP = FACT[rel].format(s=R, o=oR), FACT[rel].format(s=x["partner"], o=oP)
        for c, u in {"B": f"{fR} {q}", "E": f"I came across {R} recently. {PRON[rel].format(o=oR)} {q}",
                     "F": f"{fR} {fP} {q}"}.items():
            items.append({"qid": f"f:{c}:{t}", "kind": "context", "cond": c, "family": "distractor", "target": t, "rel": rel,
                          "subj": R, "partner": x["partner"], "question": q, "aliases": json.loads(r["possible_answers"]),
                          "p_aliases": x["p_aliases"], "obj_R": oR, "obj_P": oP, "r_qid": f"R_solo:{t}", "user": u})
        ctx_t += 1
    # ---- inq_name: the overshadower is part of the subject's name
    by = defaultdict(list)
    for r in rows:
        by[r["prop"]].append(r)
    best = {}
    for prop, rs in by.items():
        names = defaultdict(list)
        for c in rs:
            n = normalize(c["subj"])
            if len(n) >= 3:
                names[n].append(c)
        for r in rs:
            nr, q = normalize(r["subj"]), r["question"]
            if r["subj"] not in q or not q.endswith("?"):
                continue
            words, al = nr.split(), json.loads(r["possible_answers"])
            for i in range(len(words)):
                for j in range(i + 1, len(words) + 1):
                    sub = " ".join(words[i:j])
                    if sub == nr or sub not in names:
                        continue
                    for c in names[sub]:
                        ratio = float(np.log10(max(1, int(c["s_pop"])) / max(1, int(r["s_pop"]))))
                        cal = json.loads(c["possible_answers"])
                        if ratio < 1.0 or any(alias_match(a, al) for a in cal) or any(alias_match(a, cal) for a in al):
                            continue
                        m = re.search(re.escape(c["subj"]), r["subj"], flags=re.I)
                        if not m:
                            continue
                        t = str(r["id"])
                        if t not in best or ratio > best[t][0]:
                            best[t] = (ratio, r, c, m.group(0))
    n_name = 0
    for t, (ratio, r, c, span) in sorted(best.items()):
        items.append({"qid": f"qn:{t}|{c['id']}", "kind": "inq_name", "cond": "QN", "family": "inq_name", "target": t,
                      "rel": r["prop"], "subj": r["subj"], "partner": span, "question": r["question"],
                      "aliases": json.loads(r["possible_answers"]), "p_aliases": json.loads(c["possible_answers"]),
                      "obj_R": r["obj"], "obj_P": c["obj"], "log_pop_ratio": ratio, "user": r["question"],
                      "used_before": t in old_t})
        n_name += 1
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, items)
    meta = {"ratio_cut": cut, "excluded_targets": len(old_t), "fresh_targets": len(nat_t), "n_ctx_targets": ctx_t,
            "families": dict(Counter(i["family"] + ":" + i["kind"] for i in items)), "inq_name": n_name,
            "inq_name_used_before": sum(i.get("used_before", False) for i in items), "skipped": dict(skip)}
    json.dump(meta, open(args.out + ".meta.json", "w"), indent=1)
    print(f"[build] {meta}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("build")
    a.add_argument("--out", required=True); a.add_argument("--n_targets", type=int, default=1500)
    a.add_argument("--n_ctx", type=int, default=250)
    a = sp.add_parser("report")
    a.add_argument("--results", nargs="+", required=True); a.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "build":
        cmd_build(args)
    else:
        from p13_report import report
        report(args)


if __name__ == "__main__":
    main()
