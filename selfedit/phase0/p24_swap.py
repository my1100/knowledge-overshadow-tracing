"""Swap check (2026-12-01; PREREG_M3SQ.md): replace the subject with other entities instead of deleting it.

M4's independence check deletes the subject (masking it) and asks whether the draft's first token stays on top. On OLMo and
Mistral the overshadowed draft's probability drops to ~0 (posthoc/rkeeps_fail.py): deletion may push the model off
distribution. The patching literature's alternative is a counterfactual input: here the subject text (the one the model
named, from the existing run's records) is replaced, at every occurrence, by each of 3 other PopQA subjects of the same
relation with disjoint answers, and the draft's first token is checked under each swap.
  run : python p24_swap.py run --model M --items out_fresh3/items.jsonl --records out_olmo7_fresh3/results.jsonl --out out_olmo7_fresh3/swap.jsonl
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import random
import re
import time
from collections import defaultdict


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from common import alias_match, normalize, read_jsonl
    from p9_icp import tshard
    torch.set_grad_enabled(False)
    csv.field_size_limit(10 ** 8)
    pool = defaultdict(list)
    for r in csv.DictReader(open("data_context/popQA.tsv"), delimiter="\t"):
        pool[r["prop"]].append((r["subj"], json.loads(r["possible_answers"])))
    recs = {}
    for f in glob.glob(f"{args.records}.shard*"):
        for l in open(f):
            x = json.loads(l); recs[x["qid"]] = x
    items = [x for x in read_jsonl(args.items) if x["qid"] in recs and tshard(x["target"], args.nshards) == args.shard]
    out = f"{args.out}.shard{args.shard}"
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[swap] {args.model} shard {args.shard}/{args.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = recs[it["qid"]]
            S = (rec.get("subject_span") or "").strip()
            ids = lm.encode(lm.answer_prompt(it["user"]))[0]
            z = lm.model(input_ids=torch.tensor([ids], device=lm.dev), use_cache=False, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
            t_star = int(z.argmax())
            row = {"qid": it["qid"], "t_star": lm.tok.decode([t_star]), "subject": S, "swaps": []}
            if S and re.search(re.escape(S), it["user"], flags=re.I):
                rng = random.Random(int(hashlib.md5(it["qid"].encode()).hexdigest()[:8], 16))
                cands = [(s, al) for s, al in pool.get(it["rel"], [])
                         if normalize(s) not in normalize(it["user"]) and normalize(S) not in normalize(s)
                         and not any(alias_match(a, it["aliases"]) for a in al) and not any(alias_match(a, it.get("p_aliases") or []) for a in al)]
                for s, _ in rng.sample(cands, min(3, len(cands))):
                    u = re.sub(re.escape(S), s.replace("\\", "\\\\"), it["user"], flags=re.I)
                    xi = lm.encode(lm.answer_prompt(u))[0]
                    zs = lm.model(input_ids=torch.tensor([xi], device=lm.dev), use_cache=False, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
                    row["swaps"].append({"with": s, "top": lm.tok.decode([int(zs.argmax())]), "keeps": int(zs.argmax()) == t_star,
                                         "p_star": round(float(zs[t_star].exp()), 4)})
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if n % 200 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--model", required=True); a.add_argument("--device", default="auto")
    a.add_argument("--items", required=True); a.add_argument("--records", required=True); a.add_argument("--out", required=True)
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    cmd_run(ap.parse_args())


if __name__ == "__main__":
    main()
