"""Same-compute text baseline for M3-SQ (pre-registered in PREREG_M3SQ.md, 2026-11-28).

SQ-rewrite: (1) the model rewrites its question to mention only the entity it asks about (REWRITE, greedy);
(2) the model answers the rewritten question with the usual answer instruction; (3) that answer replaces the draft.
Also recorded (reference, not a method): solo = the answer to the bare PopQA question.
  python p17_baseline.py run --items out_confirm2/items.jsonl --out out_confirm2/baseline.jsonl --shard i --nshards n
"""
import argparse
import json
import os
import time

REWRITE = ('Here is a question someone asked: "{u}"\nRewrite it as one short question that mentions only the entity it '
           'asks about, leaving out every other entity and any context sentences. Reply with the rewritten question only.')


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from common import read_jsonl
    from p3_provenance import greedy_ids
    from p9_icp import tshard
    torch.set_grad_enabled(False)
    items = [x for x in read_jsonl(args.items) if tshard(x["target"], args.nshards) == args.shard]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[baseline] shard {args.shard}/{args.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    solo = {}
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            t1 = time.time()
            rw = greedy_ids(lm, lm.encode(lm.chat(REWRITE.format(u=it["user"])))[0], max_new=48)[1].strip().strip('"')
            ans = greedy_ids(lm, lm.encode(lm.answer_prompt(rw))[0])[1] if rw else ""
            q = it.get("question")
            if q and q not in solo:
                solo[q] = greedy_ids(lm, lm.encode(lm.answer_prompt(q))[0])[1]
            f.write(json.dumps({"qid": it["qid"], "rewrite": rw, "baseline": ans, "solo_q": solo.get(q),
                                "seconds": round(time.time() - t1, 2)}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 200 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--items", required=True); a.add_argument("--out", required=True)
    a.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct"); a.add_argument("--device", default="auto")
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    cmd_run(args)


if __name__ == "__main__":
    main()
