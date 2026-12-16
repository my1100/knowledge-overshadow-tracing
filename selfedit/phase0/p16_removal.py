"""Phase 2 check for M3-SQ (dev, dev2, in-question families): with the self-query subject, is M2's removal edit safe again?
For every prompt M3-SQ flags (out_m3sq), decode the answer with the chosen span S^ removed from layer 0 for every later
token (M2's Stage 2) instead of scaled by alpha. Decision unchanged; only the edit differs.
  python p16_removal.py run --records out_m3sq/results.jsonl --items out_m3sq/items.jsonl --out out_m3sq/removal.jsonl --shard i --nshards n
"""
import argparse
import glob
import json
import os
import time

L_REM = 0


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from common import read_jsonl
    from p7_internal import Tracer
    from p9_icp import tshard
    torch.set_grad_enabled(False)
    items = {x["qid"]: x for x in read_jsonl(args.items)}
    recs = []
    for f in sorted(glob.glob(f"{args.records}.shard*")):
        recs += [json.loads(l) for l in open(f)]
    jobs = [r for r in recs if r["flag"] and tshard(r["target"], args.nshards) == args.shard]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [r for r in jobs if r["qid"] not in done]
    print(f"[removal] shard {args.shard}/{args.nshards}: {len(jobs)} flagged, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    tr = Tracer(lm)
    t0 = time.time()
    with open(out, "a") as f:
        for n, r in enumerate(todo, 1):
            ids = lm.encode(lm.answer_prompt(items[r["qid"]]["user"]))[0]
            X = sorted(next(x["pos"] for x in r["trials"] if x["span"] == r["S"]))
            gen = []
            while len(gen) < 10:
                xx = ids + gen
                tr.mode, tr.blk_src, tr.blk_from, tr.blk_full = "block", X, L_REM, True
                tr.blk_q = [p for p in range(X[0] + 1, len(xx)) if p not in set(X)]
                try:
                    t = int(lm.model(input_ids=torch.tensor([xx], device=lm.dev), use_cache=False,
                                     logits_to_keep=1).logits[0, -1].argmax())
                finally:
                    tr.mode = None
                if t in lm.eos or "\n" in lm.tok.decode([t]):
                    break
                gen.append(t)
            f.write(json.dumps({"qid": r["qid"], "removal": P2.first_line(lm.tok.decode(gen, skip_special_tokens=True))},
                               ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--records", required=True); a.add_argument("--items", required=True); a.add_argument("--out", required=True)
    a.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct"); a.add_argument("--device", default="auto")
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    cmd_run(args)


if __name__ == "__main__":
    main()
