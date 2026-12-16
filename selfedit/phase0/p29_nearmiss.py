"""Near-miss dev set (2026-12-01; PREREG_M3SQ.md "Relation check and gate improvements"): the subject is linked to its
dev2 partner by a property the question does not ask about, so the link does not license the partner's answer.
  build : python p29_nearmiss.py build --out out_nearmiss_dev/items.jsonl
"""
import argparse
import json
import os
import re


def template(q):
    if re.match(r"(In what country|What is the capital)", q):
        return "{R} was founded in the same year as {P}."
    if re.match(r"(Where was|What is .*'s occupation|What sport|Who is the father|Who was the father)", q):
        return "{R} was born in the same year as {P}."
    return "{R} was released in the same year as {P}."


def cmd_build(args):
    from common import read_jsonl, write_jsonl
    seen, items = set(), []
    for x in read_jsonl("out_m3sq/items.jsonl"):
        if x["family"] not in ("dev2", "dev") or x["kind"] == "context" or x["target"] in seen or not x.get("partner"):
            continue
        seen.add(x["target"])
        q = x.get("question") or re.split(r"(?<=[.!?])\s+", x["user"].strip())[-1]
        x = dict(x, question=q, r_qid=x.get("r_qid") or f"R_solo:{x['target']}")
        u = template(q).format(R=x["subj"], P=x["partner"]) + " " + q
        items.append({**{k: x[k] for k in ("target", "subj", "partner", "aliases", "p_aliases", "question", "r_qid")},
                      "qid": f"near:{x['target']}|{x['partner']}", "kind": "natural", "cond": "N", "family": "NEAR_DEV", "src": x["family"],
                      "set": "dev", "user": u})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    write_jsonl(args.out, items)
    print(f"[build] {len(items)} near-miss prompts; e.g. {items[0]['user']!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("build"); a.add_argument("--out", required=True)
    cmd_build(ap.parse_args())
