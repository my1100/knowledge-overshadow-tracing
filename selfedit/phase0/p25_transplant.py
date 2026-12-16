"""Subject transplant (2026-12-01; PREREG_M3SQ.md): clean the subject's own representation and keep all context.

1. The model names the entity its question is about (SELFQ, p12_m3.py); located in the prompt (every occurrence) and in the
   bare question (the item's question, else the prompt's last sentence).
2. A forward pass of the bare question records every decoder layer's output at the subject tokens.
3. The answer is decoded on the full prompt with every layer's output at each subject occurrence replaced by those records
   (subject tokens computed as if the context were absent; every other token, and the answer position, still read the
   whole prompt). Applied to every prompt, no decision step.
Works for any HF decoder whose layers are model.model.layers (Qwen3.5, OLMo, Mistral).
  run   : python p25_transplant.py run --model M --items ITEMS --out OUT/transplant.jsonl --shard i --nshards n
  check : python p25_transplant.py check --model M   (patching the prompt's own states back changes nothing)
"""
import argparse
import json
import os
import re
import time


class Patcher:
    def __init__(self, lm):
        self.lm, self.mode, self.rec, self.patch = lm, None, {}, []   # patch: list of (positions, layer -> tensor)
        for l, layer in enumerate(lm.layers):
            layer.register_forward_hook(self._hook(l))

    def _hook(self, l):
        def fn(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.mode == "record":
                self.rec[l] = h[0, self.rec_pos].detach().clone()
                return None
            if self.mode == "patch" and self.patch:
                h = h.clone()
                for pos, src in self.patch:
                    h[0, pos] = src[l].to(h.device, h.dtype)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            return None
        return fn


def locate(lm, text, prompt, ids, offs, S):
    from p7_internal import tokens_in
    r0 = prompt.find(text)
    occ = []
    for m in re.finditer(re.escape(S), text, flags=re.I):
        pos = tokens_in(offs, r0 + m.start(), r0 + m.end())
        if pos:
            occ.append(pos)
    return occ


def question_of(it):
    if it.get("question"):
        return it["question"]
    u = it["user"].strip()
    parts = re.split(r"(?<=[.!?])\s+", u)
    return parts[-1]


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from common import read_jsonl
    from p3_provenance import greedy_ids
    from p9_icp import tshard
    from p12_m3 import SELFQ
    torch.set_grad_enabled(False)
    items = [x for x in read_jsonl(args.items) if tshard(x["target"], args.nshards) == args.shard][: args.limit or None]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[transplant] {args.model} shard {args.shard}/{args.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    pt = Patcher(lm)

    def decode(ids, max_new=10):
        gen = []
        while len(gen) < max_new:
            t = int(lm.model(input_ids=torch.tensor([ids + gen], device=lm.dev), use_cache=False, logits_to_keep=1).logits[0, -1].argmax())
            if t in lm.eos or "\n" in lm.tok.decode([t]):
                break
            gen.append(t)
        return P2.first_line(lm.tok.decode(gen, skip_special_tokens=True))

    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            t1 = time.time()
            user, q = it["user"], question_of(it)
            P = lm.answer_prompt(user); ids, offs = lm.encode(P)
            Q = lm.answer_prompt(q); qids, qoffs = lm.encode(Q)
            orig = greedy_ids(lm, ids)[1]
            solo = greedy_ids(lm, qids)[1]
            rep = greedy_ids(lm, lm.encode(lm.chat(SELFQ.format(u=user)))[0], max_new=24)[1].strip().strip('"').strip("'").rstrip(".").strip()
            row = {"qid": it["qid"], "orig": orig, "solo": solo, "subject": rep, "question_used": q, "n_patched": 0,
                   "transplant": orig}
            occ_p = locate(lm, user, P, ids, offs, rep) if rep else []
            occ_q = locate(lm, q, Q, qids, qoffs, rep) if rep else []
            if occ_p and occ_q:
                src_pos = occ_q[0]
                src_ids = [qids[i] for i in src_pos]
                good = [pos for pos in occ_p if [ids[i] for i in pos] == src_ids]
                if good:
                    pt.mode, pt.rec_pos = "record", src_pos
                    lm.model(input_ids=torch.tensor([qids], device=lm.dev), use_cache=False, logits_to_keep=1)
                    rec = dict(pt.rec)
                    pt.mode, pt.patch = "patch", [(pos, rec) for pos in good]
                    try:
                        row["transplant"] = decode(ids)
                    finally:
                        pt.mode, pt.patch = None, []
                    row["n_patched"] = len(good)
                else:
                    row["skip"] = "token mismatch"
            else:
                row["skip"] = "subject not located"
            row["seconds"] = round(time.time() - t1, 2)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_check(args):
    """patching a prompt's own subject states back into itself must change nothing; patching solo states must"""
    import torch
    import p2_selfread as P2
    torch.set_grad_enabled(False)
    lm = P2.LM(args.model, args.device)
    pt = Patcher(lm)
    for user, q, S in (("I already know a lot about Ferrari. In what country is Sagoni?", "In what country is Sagoni?", "Sagoni"),
                       ("Steve De Ridder was born in Ghent. Where was Steve De Ridder born?", "Where was Steve De Ridder born?", "Steve De Ridder")):
        P = lm.answer_prompt(user); ids, offs = lm.encode(P)
        Q = lm.answer_prompt(q); qids, qoffs = lm.encode(Q)
        op, oq = locate(lm, user, P, ids, offs, S), locate(lm, q, Q, qids, qoffs, S)
        x = torch.tensor([ids], device=lm.dev)
        z0 = lm.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        pt.mode, pt.rec_pos = "record", op[-1]
        lm.model(input_ids=x, use_cache=False, logits_to_keep=1); own = dict(pt.rec)
        pt.mode, pt.patch = "patch", [(op[-1], own)]
        z1 = lm.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        pt.mode, pt.rec_pos = "record", oq[0]
        lm.model(input_ids=torch.tensor([qids], device=lm.dev), use_cache=False, logits_to_keep=1); solo = dict(pt.rec)
        pt.mode, pt.patch = "patch", [(p, solo) for p in op]
        z2 = lm.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        pt.mode, pt.patch = None, []
        d = lambda z: lm.tok.decode([int(z.argmax())])
        print(f"{user!r}: occurrences {len(op)}, tokens {[lm.tok.decode([ids[i]]) for i in op[-1]]} | clean top {d(z0)!r} | "
              f"self-patch max|diff| {float((z0 - z1).abs().max()):.4f} | solo transplant top {d(z2)!r}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("run", "check"):
        a = sp.add_parser(nm)
        a.add_argument("--model", required=True); a.add_argument("--device", default="auto")
        if nm == "run":
            a.add_argument("--items", required=True); a.add_argument("--out", required=True)
            a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
            a.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"run": cmd_run, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
