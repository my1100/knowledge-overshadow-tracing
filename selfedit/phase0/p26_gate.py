"""Idea 1 (2026-12-01; PREREG_M3SQ.md "Ideas 1 and 2"): signals for a subject-knowledge gate on M4's rewrite.

One forward pass of the rewritten question (the text M4 already produces; recorded in baseline.jsonl) with the usual
answer instruction, then a greedy decode of its answer. Recorded per prompt:
  conf  : probability of the answer's first token (also the top1-top2 margin, entropy, sum and min token log-prob)
  agree : the decoded answer matches the recorded rewrite answer (bf16 near-ties can differ)
  H_subj: residual stream at the self-query subject's last token in the rewritten question (else the token before '?')
  H_end : residual stream at the answer position
at depths L/8 ... 7L/8 (hidden_states index l = output of the first l layers), saved as float16 in an .npz per shard.
  run : python p26_gate.py run --model M --items I --records R/results.jsonl --baseline R/baseline.jsonl --out OUT/gate --shard i --nshards n
"""
import argparse
import glob
import json
import os
import re
import time

import numpy as np


def load_shards(path):
    d = {}
    for f in sorted(glob.glob(f"{path}.shard*")):
        for l in open(f):
            x = json.loads(l); d.setdefault(x["qid"], x)
    return d


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from common import normalize, read_jsonl
    from p7_internal import tokens_in
    from p9_icp import tshard
    torch.set_grad_enabled(False)
    R, B = load_shards(args.records), load_shards(args.baseline)
    items = [x for x in read_jsonl(args.items) if x["qid"] in R and x["qid"] in B
             and tshard(x["target"], args.nshards) == args.shard][: args.limit or None]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    print(f"[gate] {args.model} shard {args.shard}/{args.nshards}: {len(items)} prompts", flush=True)
    lm = P2.LM(args.model, args.device)
    layers = [round(k * lm.L / 8) for k in range(1, 8)]
    rows, Hs, He = [], [], []
    t0 = time.time()
    for n, it in enumerate(items, 1):
        rec, bas = R[it["qid"]], B[it["qid"]]
        rw = (bas.get("rewrite") or "").strip()
        row = {"qid": it["qid"], "rewrite": rw, "layers": layers}
        if not rw:
            row["skip"] = "empty rewrite"; rows.append(row); continue
        P = lm.answer_prompt(rw); ids, offs = lm.encode(P)
        r0 = P.find(rw)
        S = (rec.get("subject_span") or "").strip()
        pos, found = None, False
        if S:
            ms = list(re.finditer(re.escape(S), rw, flags=re.I))
            if ms:
                tk = tokens_in(offs, r0 + ms[-1].start(), r0 + ms[-1].end())
                if tk:
                    pos, found = tk[-1], True
        if pos is None:
            q = rw.rfind("?")
            tk = tokens_in(offs, r0, r0 + (q if q > 0 else len(rw)))
            pos = tk[-1] if tk else len(ids) - 1
        out_ = lm.model(input_ids=torch.tensor([ids], device=lm.dev), use_cache=True, output_hidden_states=True, logits_to_keep=1)
        hs = out_.hidden_states
        Hs.append(np.stack([hs[l][0, pos].float().cpu().numpy() for l in layers]).astype(np.float16))
        He.append(np.stack([hs[l][0, -1].float().cpu().numpy() for l in layers]).astype(np.float16))
        z = out_.logits[0, -1].float().log_softmax(-1)
        top2 = z.topk(2)
        past, gen, lps = out_.past_key_values, [], []
        logits = out_.logits[0, -1].float()
        del out_, hs
        while len(gen) < 16:
            lz = logits.log_softmax(-1); t = int(lz.argmax())
            if t in lm.eos or "\n" in lm.tok.decode([t]):
                break
            gen.append(t); lps.append(float(lz[t]))
            o = lm.model(input_ids=torch.tensor([[t]], device=lm.dev), past_key_values=past, use_cache=True, logits_to_keep=1)
            logits, past = o.logits[0, -1].float(), o.past_key_values
        ans = P2.first_line(lm.tok.decode(gen, skip_special_tokens=True))
        row.update({"subj_pos": pos, "subj_found": found, "n_tok": len(ids),
                    "conf": round(float(top2.values[0].exp()), 5), "margin": round(float(top2.values[0] - top2.values[1]), 4),
                    "entropy": round(float(-(z.exp() * z).nan_to_num().sum()), 4),
                    "lp_sum": round(sum(lps), 4), "lp_min": round(min(lps), 4) if lps else None,
                    "ans": ans, "agree": normalize(ans) == normalize(bas.get("baseline") or ""), "h": len(Hs) - 1})
        rows.append(row)
        if n % 200 == 0:
            print(f"  {n}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.savez(out + ".npz", H_subj=np.stack(Hs) if Hs else np.zeros((0,)), H_end=np.stack(He) if He else np.zeros((0,)))
    print(f"[gate] done {len(rows)} rows, {len(Hs)} with states ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--model", required=True); a.add_argument("--device", default="auto")
    a.add_argument("--items", required=True); a.add_argument("--records", required=True)
    a.add_argument("--baseline", required=True); a.add_argument("--out", required=True)
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    a.add_argument("--limit", type=int, default=0)
    cmd_run(ap.parse_args())


if __name__ == "__main__":
    main()
