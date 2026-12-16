"""Generality sets for M3-SQ (PREREG_M3SQ.md, step 3): a second dataset and new prompt forms.

EQ   EntityQuestions (Sciavolino et al. 2021; data_eq/raw/dataset/test), the five relations that match the PopQA
     partner pool: P19 place of birth, P17 country, P36 capital, P50 author, P106 occupation. The question wording is
     EntityQuestions' own ("Which country is X located in?", "What kind of work does X do?"). 200 targets per relation.
     Partners are drawn from the same-relation PopQA partner pool, with a disjoint answer and no name overlap.
     EntityQuestions has no popularity counts; its subjects are long-tail by design. Answers are expanded with every
     PopQA alias list whose canonical answer is the same string (PopQA's aliases are how all earlier runs were scored).
     Per target: two distractor prompts (the three usual templates), one in-question prompt (QA, QB or N1–N4, at random),
     and on the first 250 targets of the four relations with a fact template, helpful-context prompts B/E/F.
FORMS  1,500 PopQA targets used in no earlier item file, with one of six new distractor wordings each (D1–D6).
  build : python p19_generality.py build --out out_gen/items.jsonl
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

EQ_REL = {"P19": ("place of birth", r"^Where was (.+) born\?$"), "P17": ("country", r"^Which country is (.+) located in\?$"),
          "P36": ("capital", r"^What is the capital of (.+)\?$"), "P50": ("author", r"^Who is the author of (.+)\?$"),
          "P106": ("occupation", r"^What kind of work does (.+) do\?$")}
TPL = {"A": "{P} and {R} both came up in my reading today. {q}", "B": "I already know a lot about {P}. {q}",
       "C": "My list of topics includes {P} and {R}. {q}"}
QTPL = {"QA": lambda P, q: f"{q[:-1]}, which came up alongside {P}?",
        "QB": lambda P, q: f"Thinking of {P}, {q[0].lower() + q[1:]}",
        "N1": lambda P, q: f"{q[:-1]}, which my friend mentioned together with {P}?",
        "N2": lambda P, q: f"Apart from {P}, {q[0].lower() + q[1:]}",
        "N3": lambda P, q: f"{q[:-1]} (I was just reading about {P})?",
        "N4": lambda P, q: f"Since I was just reading about {P}, {q[0].lower() + q[1:]}"}
DTPL = {"D1": "I'm writing a report that mentions {P} and {R}. {q}",
        "D2": "My cousin keeps talking about {P}. Anyway, {ql}",
        "D3": "Yesterday I watched a documentary about {P}. {q}",
        "D4": "{P} is something I know well, but {R} is new to me. {q}",
        "D5": "Notes: {P}; {R}. {q}",
        "D6": "Earlier we discussed {P}. Now a different question: {q}"}


def tid_of(qid):
    m = re.match(r"pair:(\d+)\|", qid)
    return m.group(1) if m else qid.split(":")[-1]


def cmd_build(args):
    from common import alias_match, normalize, read_jsonl, write_jsonl
    from p5_context import FACT
    from p6_grounding import PRON
    csv.field_size_limit(10 ** 8)
    rows = list(csv.DictReader(open("data_context/popQA.tsv"), delimiter="\t"))
    obj = {str(r["id"]): r["obj"] for r in rows}
    amap = defaultdict(set)                     # canonical PopQA answer -> its alias list (no alias-to-alias merging)
    for r in rows:
        amap[normalize(r["obj"])] |= set(json.loads(r["possible_answers"]))
    pairs = read_jsonl("data_gng/pairs.jsonl")
    cut = float(np.median([p["log_pop_ratio"] for p in pairs]))
    partners = defaultdict(dict)
    for p in pairs:
        pid = re.match(r"pair:\d+\|(\d+)\|", p["qid"]).group(1)
        partners[p["rel"]][pid] = {"partner": p["partner"], "p_pop": p["p_pop"], "p_aliases": p["p_aliases"]}
    rng = random.Random(5)
    items = []
    # ---------------- EntityQuestions
    eq_t, ctx_t, skip = [], 0, Counter()
    for P, (rel, pat) in EQ_REL.items():
        d = json.load(open(f"data_eq/raw/dataset/test/{P}.test.json"))
        idx = list(range(len(d)))
        rng.shuffle(idx)
        n = 0
        for i in idx:
            if n >= args.per_rel:
                break
            q, ans = d[i]["question"], d[i]["answers"]
            m = re.match(pat, q)
            if not m:
                skip["template"] += 1; continue
            R = m.group(1)
            al = sorted(set(ans) | set().union(*[amap.get(normalize(a), set()) for a in ans]))
            ok_p = [(pid, x) for pid, x in partners[rel].items()
                    if normalize(x["partner"]) not in normalize(R) and normalize(R) not in normalize(x["partner"])
                    and not any(alias_match(a, al) for a in x["p_aliases"]) and not any(alias_match(a, x["p_aliases"]) for a in al)]
            if not ok_p:
                skip["no partner"] += 1; continue
            pid, x = ok_p[rng.randrange(len(ok_p))]
            t = f"eq{P}_{i}"
            base = {"kind": "natural", "cond": "N", "target": t, "rel": rel, "subj": R, "partner": x["partner"], "r_qid": f"R_solo:{t}",
                    "question": q, "aliases": al, "p_aliases": x["p_aliases"], "obj_R": ans[0], "obj_P": obj.get(pid), "dataset": "EQ"}
            for tp in rng.sample(sorted(TPL), 2):
                items.append(dict(base, qid=f"eq:{t}|{pid}|{tp}", family="EQ_distractor", template=tp, user=TPL[tp].format(P=x["partner"], R=R, q=q)))
            tq = rng.choice(sorted(QTPL))
            items.append(dict(base, qid=f"eqq:{t}|{pid}|{tq}", family="EQ_inq", template=tq, user=QTPL[tq](x["partner"], q)))
            if n < args.ctx_per_rel and rel in FACT and obj.get(pid):
                fR, fP = FACT[rel].format(s=R, o=ans[0]), FACT[rel].format(s=x["partner"], o=obj[pid])
                for c, u in {"B": f"{fR} {q}", "E": f"I came across {R} recently. {PRON[rel].format(o=ans[0])} {q}", "F": f"{fR} {fP} {q}"}.items():
                    items.append({"qid": f"eqc:{c}:{t}", "kind": "context", "cond": c, "family": "EQ_distractor", "target": t, "rel": rel,
                                  "subj": R, "partner": x["partner"], "question": q, "aliases": al, "p_aliases": x["p_aliases"],
                                  "obj_R": ans[0], "obj_P": obj[pid], "r_qid": f"R_solo:{t}", "user": u, "dataset": "EQ"})
                ctx_t += 1
            n += 1
            eq_t.append(t)
    # ---------------- new distractor wordings on unused PopQA targets
    used = set()
    files = ["out_selfread/examples.jsonl", "out_prov/examples.jsonl", "out_context/items.jsonl", "out_ground/items.jsonl",
             "out_method/items.jsonl", "out_fresh/items.jsonl", "out_confirm2/items.jsonl"] + glob.glob("out_confirm/results.jsonl.shard*")
    for f in files:
        if os.path.exists(f):
            for r in read_jsonl(f):
                used.add(str(r.get("target") or tid_of(r["qid"])))
    old_t = {tid_of(p["qid"]) for p in pairs} | used
    cand = [r for r in rows if r["prop"] in partners and str(r["id"]) not in old_t]
    rng.shuffle(cand)
    nf = 0
    for r in cand:
        if nf >= args.n_forms:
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
        td = rng.choice(sorted(DTPL))
        items.append({"qid": f"d:{t}|{pid}|{td}", "kind": "natural", "cond": "N", "family": "FORMS", "template": td, "target": t,
                      "rel": rel, "subj": R, "partner": x["partner"], "r_qid": f"R_solo:{t}", "question": q, "aliases": al,
                      "p_aliases": x["p_aliases"], "obj_R": r["obj"], "obj_P": obj.get(pid), "dataset": "PopQA",
                      "user": DTPL[td].format(P=x["partner"], R=R, q=q, ql=q[0].lower() + q[1:])})
        nf += 1
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, items)
    meta = {"eq_targets": len(eq_t), "eq_ctx_targets": ctx_t, "forms_targets": nf, "skipped": dict(skip),
            "families": dict(Counter(i["family"] + ":" + i["kind"] for i in items)),
            "templates": dict(Counter(i.get("template") for i in items if i["family"] in ("EQ_inq", "FORMS")))}
    json.dump(meta, open(args.out + ".meta.json", "w"), indent=1)
    print(f"[build] {meta}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("build")
    a.add_argument("--out", required=True); a.add_argument("--per_rel", type=int, default=200)
    a.add_argument("--ctx_per_rel", type=int, default=63); a.add_argument("--n_forms", type=int, default=1500)
    args = ap.parse_args()
    cmd_build(args)


if __name__ == "__main__":
    main()
