"""Mixed dev set (2026-12-01; PREREG_M3SQ.md "Probe-guided attention edit"): implied-dev prompts with a distractor added.
"{implied sentence} I already know a lot about {P}. {q}" -- P is a same-relation partner (data_gng pairs pool) whose
answer differs from the target's and from the anchor's. The right answer needs the anchor link kept and P ignored.
  build : python p33_mixed.py build --out out_mixed_dev/items.jsonl --n 200
"""
import argparse, json, os, random, re
from collections import defaultdict


def cmd_build(args):
    from common import alias_match, normalize, read_jsonl, write_jsonl
    pool = defaultdict(dict)
    for p in read_jsonl("data_gng/pairs.jsonl"):
        pool[p["rel"]][p["partner"]] = p["p_aliases"]
    rng = random.Random(23)
    imp = read_jsonl("out_implied_dev/items.jsonl")
    rng.shuffle(imp)
    out = []
    for it in imp:
        if len(out) >= args.n:
            break
        q = it["question"]
        sent = it["user"][: it["user"].rindex(q)].strip()
        cands = [(P, al) for P, al in pool.get(it["rel"], {}).items()
                 if normalize(P) not in normalize(it["user"]) and normalize(it["subj"]) not in normalize(P)
                 and not any(alias_match(a, it["aliases"]) for a in al) and not any(alias_match(a, al) for a in it["aliases"])
                 and not any(alias_match(a, it["p_aliases"]) for a in al)]
        if not cands:
            continue
        P, al = rng.choice(sorted(cands))
        out.append({**{k: it[k] for k in ("target", "rel", "subj", "question", "aliases", "anchor_qid", "obj_R")},
                    "qid": f"mix:{it['target']}|{P}", "kind": "natural", "cond": "M", "family": "MIXED_DEV", "set": "dev",
                    "anchor": it["partner"], "anchor_aliases": it["p_aliases"], "partner": P, "p_aliases": al,
                    "r_qid": f"R_solo:{it['target']}", "user": f"{sent} I already know a lot about {P}. {q}"})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    write_jsonl(args.out, out)
    print(f"[build] {len(out)} mixed prompts; e.g. {out[0]['user']!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("build"); a.add_argument("--out", required=True); a.add_argument("--n", type=int, default=200)
    cmd_build(ap.parse_args())
