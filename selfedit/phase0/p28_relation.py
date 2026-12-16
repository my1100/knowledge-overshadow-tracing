"""Relation check (2026-12-01; PREREG_M3SQ.md "Relation check and gate improvements"): does the text link the subject to
another entity by the property asked? One forward pass; rc = P(Yes) / (P(Yes) + P(No)) at the first answer token.
  run : python p28_relation.py run --model M --items I --records R/results.jsonl --out OUT/rel.jsonl --shard i --nshards n
"""
import argparse
import glob
import json
import os
import time

RELQ = ('Here is a question someone asked: "{u}"\nThe question asks for a property of {S}. Does the text before the '
        "question say that {S} has this same property in common with another named entity, so that the other entity's "
        "property would give the answer? Merely mentioning another entity, or linking them by a different property, does "
        "not count. Reply with Yes or No only.")


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from common import read_jsonl
    from p9_icp import tshard
    torch.set_grad_enabled(False)
    R = {}
    for f in glob.glob(f"{args.records}.shard*"):
        for l in open(f):
            x = json.loads(l); R.setdefault(x["qid"], x)
    items = [x for x in read_jsonl(args.items) if x["qid"] in R and tshard(x["target"], args.nshards) == args.shard]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    lm = P2.LM(args.model, args.device)
    ys = {lm.encode(w)[0][0] for w in ("Yes", " Yes", "yes")}
    ns = {lm.encode(w)[0][0] for w in ("No", " No", "no")}
    print(f"[rel] {args.model} shard {args.shard}/{args.nshards}: {len(items)} prompts; yes ids {ys}, no ids {ns}", flush=True)
    t0 = time.time()
    with open(out, "w") as f:
        for n, it in enumerate(items, 1):
            S = (R[it["qid"]].get("subject_span") or "").strip() or "the entity the question asks about"
            ids = lm.encode(lm.chat(RELQ.format(u=it["user"], S=S)))[0]
            z = lm.model(input_ids=torch.tensor([ids], device=lm.dev), use_cache=False, logits_to_keep=1).logits[0, -1].float().softmax(-1)
            py, pn = float(z[list(ys)].sum()), float(z[list(ns)].sum())
            f.write(json.dumps({"qid": it["qid"], "S": S, "rc": round(py / max(1e-9, py + pn), 5), "mass": round(py + pn, 4),
                                "top": lm.tok.decode([int(z.argmax())])}, ensure_ascii=False) + "\n")
            if n % 500 == 0:
                print(f"  {n}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    for k in ("--model", "--items", "--records", "--out"):
        a.add_argument(k, required=True)
    a.add_argument("--device", default="auto"); a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    cmd_run(ap.parse_args())
