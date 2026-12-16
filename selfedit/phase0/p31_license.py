"""Licensing-probe signals (2026-12-01; PREREG_M3SQ.md "Abstention extension and licensing probe", part 2).
Per prompt, one forward pass each of (a) the original answer prompt and (b) the RELQ prompt (p28_relation.py), recording
the residual stream at the final position at depths L/8 ... 7L/8 (float16 .npz per shard) and rc (as a check).
  run : python p31_license.py run --model M --items I --records R/results.jsonl --out OUT/lic --shard i --nshards n
"""
import argparse
import glob
import json
import os
import time

import numpy as np


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from common import read_jsonl
    from p9_icp import tshard
    from p28_relation import RELQ
    torch.set_grad_enabled(False)
    R = {}
    for f in glob.glob(f"{args.records}.shard*"):
        for l in open(f):
            x = json.loads(l); R.setdefault(x["qid"], x)
    items = [x for x in read_jsonl(args.items) if x["qid"] in R and tshard(x["target"], args.nshards) == args.shard]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    lm = P2.LM(args.model, args.device)
    layers = [round(k * lm.L / 8) for k in range(1, 8)]
    ys = [lm.encode(w)[0][0] for w in ("Yes", " Yes", "yes")]
    ns = [lm.encode(w)[0][0] for w in ("No", " No", "no")]
    print(f"[lic] {args.model} shard {args.shard}/{args.nshards}: {len(items)} prompts, layers {layers}", flush=True)
    rows, HA, HR = [], [], []
    t0 = time.time()
    for n, it in enumerate(items, 1):
        S = (R[it["qid"]].get("subject_span") or "").strip() or "the entity the question asks about"
        hs = []
        for text in (lm.answer_prompt(it["user"]), lm.chat(RELQ.format(u=it["user"], S=S))):
            ids = lm.encode(text)[0]
            o = lm.model(input_ids=torch.tensor([ids], device=lm.dev), use_cache=False, output_hidden_states=True, logits_to_keep=1)
            hs.append(np.stack([o.hidden_states[l][0, -1].float().cpu().numpy() for l in layers]).astype(np.float16))
            z = o.logits[0, -1].float().softmax(-1)
        py, pn = float(z[ys].sum()), float(z[ns].sum())
        HA.append(hs[0]); HR.append(hs[1])
        rows.append({"qid": it["qid"], "h": len(HA) - 1, "layers": layers, "rc": round(py / max(1e-9, py + pn), 5)})
        if n % 500 == 0:
            print(f"  {n}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    np.savez(out + ".npz", H_ans=np.stack(HA), H_rel=np.stack(HR))
    print(f"[lic] done {len(rows)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    for k in ("--model", "--items", "--records", "--out"):
        a.add_argument(k, required=True)
    a.add_argument("--device", default="auto"); a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    cmd_run(ap.parse_args())
