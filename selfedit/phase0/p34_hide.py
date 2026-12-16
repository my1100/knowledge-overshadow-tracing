"""The 50 cases (PREREG_M3SQ.md "The 50 cases: hiding the whole distractor sentence"). Qwen3.5-9B, dev, oracle spans.
For each overshadowed prompt: greedy answer and answer-position ranks under full / name hidden / frame hidden /
sentence hidden (internal, M2-style block from layer 0) and bare question / recorded rewrite (text).
  python p34_hide.py run --model allenai/Olmo-3-7B-Instruct --out out_hide50/results.jsonl
"""
import argparse, glob, json, os, re, sys


def question_of(it):
    u = it["user"]
    if it.get("question") and it["question"] in u:
        return it["question"]
    parts = re.split(r"(?<=[.!])\s+", u)
    return parts[-1]


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from common import read_jsonl
    from p7_internal import Tracer, tokens_in
    torch.set_grad_enabled(False)
    items = read_jsonl(args.items)[: args.limit or None]
    items = [x for i, x in enumerate(items) if i % args.nshards == args.shard]
    RW = {}
    for d in ("out_9b_dev", "out_9b_dev2", "out_nearmiss_dev/q9", "out_implied_dev/q9"):
        for f in sorted(glob.glob(f"{d}/baseline.jsonl.shard*")):
            for l in open(f):
                x = json.loads(l); RW.setdefault(x["qid"], x)
    done = {json.loads(l)["qid"] for l in open(args.out)} if os.path.exists(args.out) else set()
    lm = P2.LM(args.model, args.device)
    tr = Tracer(lm)

    def fwd(xx):
        return lm.model(input_ids=torch.tensor([xx], device=lm.dev), use_cache=False, logits_to_keep=1).logits[0, -1].float()

    def run(ids, X=None, max_new=10):
        """first-step log-probs and greedy first line, with token set X hidden from every later token (all layers)."""
        X = sorted(set(X or []))
        gen, first = [], None
        while len(gen) < max_new:
            xx = ids + gen
            if X:
                tr.mode, tr.blk_src, tr.blk_from, tr.blk_full = "block", X, 0, True
                tr.blk_q = [p for p in range(X[0] + 1, len(xx)) if p not in set(X)]
            try:
                lp = fwd(xx).log_softmax(-1)
            finally:
                tr.mode = None
            if first is None:
                first = lp.cpu()
            t = int(lp.argmax())
            if t in lm.eos or "\n" in lm.tok.decode([t]):
                break
            gen.append(t)
        return first, P2.first_line(lm.tok.decode(gen, skip_special_tokens=True))

    def seq_lp(ids, ans, X=None):
        """teacher-forced log-prob of the answer string (as the model writes it) with token set X hidden."""
        a = lm.tok(ans, add_special_tokens=False)["input_ids"]
        xx = ids + a
        X = sorted(set(X or []))
        if X:
            tr.mode, tr.blk_src, tr.blk_from, tr.blk_full = "block", X, 0, True
            tr.blk_q = [p for p in range(X[0] + 1, len(xx)) if p not in set(X)]
        try:
            z = lm.model(input_ids=torch.tensor([xx], device=lm.dev), use_cache=False,
                         logits_to_keep=len(a) + 1).logits[0, :-1].float().log_softmax(-1)
        finally:
            tr.mode = None
        return float(z.gather(1, torch.tensor(a, device=z.device)[:, None]).sum())

    def first_ids(names):
        s = set()
        for a in names:
            for v in (a, " " + a):
                e = lm.tok(v, add_special_tokens=False)["input_ids"]
                if e:
                    s.add(e[0])
        return sorted(s)

    def stats(lp, gold, draft_t):
        order = torch.argsort(lp, descending=True)
        rank = torch.empty_like(order); rank[order] = torch.arange(len(order))
        g = min(gold, key=lambda t: int(rank[t]))
        return {"rank_right": int(rank[g]) + 1, "p_right": round(float(lp[g].exp()), 4), "right_tok": lm.tok.decode([g]),
                "p_draft": round(float(lp[draft_t].exp()), 4), "top": lm.tok.decode([int(order[0])])}

    with open(args.out, "a") as fo:
        for n, it in enumerate(items, 1):
            if it["qid"] in done:
                continue
            u, q = it["user"], question_of(it)
            prompt = lm.answer_prompt(u)
            ids, offs = lm.encode(prompt)
            r0 = prompt.find(u)
            qs = u.rindex(q)
            ctx = tokens_in(offs, r0, r0 + qs) if qs > 0 else []
            name = []
            if it.get("partner"):
                for m in re.finditer(re.escape(it["partner"]), u):
                    name += tokens_in(offs, r0 + m.start(), r0 + m.end())
            name = sorted(set(name))
            gold = first_ids(it["aliases"])
            bids, _ = lm.encode(lm.answer_prompt(q))
            cands = sorted({a for a in it["aliases"] if a.strip()}, key=len)[:12]
            from common import alias_match
            _, bare_a = run(bids)
            right_s = bare_a if bare_a and alias_match(bare_a, it["aliases"]) else max(cands, key=lambda a: seq_lp(bids, a))
            draft_s = it["draft"]
            lp0, a0 = run(ids)
            draft_t = int(lp0.argmax())
            rec = {"right_s": right_s, "draft_s": draft_s, "qid": it["qid"], "group": it["group"], "family": it["family"], "user": u, "question": q,
                   "has_ctx": bool(ctx), "name_in_ctx": bool(name) and all(t in ctx for t in name) if ctx else False,
                   "n_name": len(name), "conds": {}}
            rec["conds"]["full"] = {"answer": a0, **stats(lp0, gold, draft_t)}
            if name:
                lp, a = run(ids, name); rec["conds"]["name hidden"] = {"answer": a, **stats(lp, gold, draft_t)}
            if ctx:
                if name and set(name) <= set(ctx) and len(set(ctx) - set(name)) > 0:
                    lp, a = run(ids, [t for t in ctx if t not in set(name)])
                    rec["conds"]["frame hidden"] = {"answer": a, **stats(lp, gold, draft_t)}
                lp, a = run(ids, ctx); rec["conds"]["sentence hidden"] = {"answer": a, **stats(lp, gold, draft_t)}
            lp, a = run(bids); rec["conds"]["bare question"] = {"answer": a, **stats(lp, gold, draft_t)}
            rw = (RW.get(it["qid"]) or {}).get("rewrite")
            if rw:
                wids, _ = lm.encode(lm.answer_prompt(rw))
                lp, a = run(wids); rec["conds"]["rewrite"] = {"answer": a, "text": rw, **stats(lp, gold, draft_t)}
            HID = {"full": None, "name hidden": name, "frame hidden": [t for t in ctx if t not in set(name)],
                   "sentence hidden": ctx}
            for c, v in rec["conds"].items():
                if c in HID:
                    v["lp_right"], v["lp_draft"] = seq_lp(ids, right_s, HID[c]), seq_lp(ids, draft_s, HID[c])
                else:
                    xi = bids if c == "bare question" else lm.encode(lm.answer_prompt(v["text"]))[0]
                    v["lp_right"], v["lp_draft"] = seq_lp(xi, right_s), seq_lp(xi, draft_s)
                v["margin"] = round(v["lp_right"] - v["lp_draft"], 3)
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush()
            if n % 20 == 0:
                print(f"[hide] {n}/{len(items)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="cmd", required=True)
    a = s.add_parser("run")
    a.add_argument("--items", default="out_hide50/items.jsonl"); a.add_argument("--out", required=True)
    a.add_argument("--model", default="allenai/Olmo-3-7B-Instruct"); a.add_argument("--device", default="auto")
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    args = p.parse_args()
    sys.path.insert(0, ".")
    cmd_run(args)
