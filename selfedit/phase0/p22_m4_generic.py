"""M4-fixed for any attention-only HF causal LM (port for a second model family; PREREG_M3SQ.md, 2026-11-30).

M4-fixed needs one internal quantity: does the draft's first answer token stay the top token when the subject is removed?
In an attention-only model, removing span X from layer 0 for every later token = masking X's keys for every query after
X[0] that is not in X, in every layer (M2's removal without the DeltaNet part). It is done with a 4D additive attention
mask, so no model-specific hooks are needed.
Per prompt (greedy throughout):
  draft     answer to the prompt; t* its first token
  subject   SELFQ (p12_m3.py) reply located in the user message; all occurrences of that text are the subject
            (no reply found -> no edit; Qwen3.5 fell back to its internal finder, which this port does not have)
  R_keeps   t* is still the top token with the subject removed
  stated    the draft (normalized) is written in the user message outside the subject (text, as in p12_m3.py)
  M4-fixed  = rewrite answer (p17_baseline.py, separate run) iff R_keeps and not stated and fix A and fix B (posthoc/m4fix.py)
  run   : python p22_m4_generic.py run --model allenai/Olmo-3-7B-Instruct --items out_fresh3/items.jsonl --out out_olmo7_fresh3/results.jsonl
  check : python p22_m4_generic.py check --model ...     (empty mask == no mask; removal changes the logits)
"""
import argparse
import json
import os
import re
import time


def mask_for(T, X, device, dtype):
    import torch
    m = torch.zeros(T, T, device=device, dtype=dtype)
    m = m.masked_fill(torch.ones(T, T, device=device, dtype=torch.bool).triu(1), torch.finfo(dtype).min)
    if X:
        Xs = sorted(set(X))
        q = torch.tensor([p for p in range(Xs[0] + 1, T) if p not in set(Xs)], device=device, dtype=torch.long)
        if len(q):
            k = torch.tensor(Xs, device=device, dtype=torch.long)
            m[q[:, None], k[None, :]] = torch.finfo(dtype).min
    return m[None, None]


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from common import normalize, read_jsonl
    from p3_provenance import greedy_ids
    from p7_internal import tokens_in
    from p9_icp import tshard
    from p12_m3 import SELFQ
    torch.set_grad_enabled(False)
    items = [x for x in read_jsonl(args.items) if tshard(x["target"], args.nshards) == args.shard][: args.limit or None]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[m4g] {args.model} shard {args.shard}/{args.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    dt = lm.model.dtype
    solo = {}

    def top(ids, X=None):
        x = torch.tensor([ids], device=lm.dev)
        kw = {"attention_mask": mask_for(len(ids), X, lm.dev, dt)} if X is not None else {}
        return lm.model(input_ids=x, use_cache=False, logits_to_keep=1, **kw).logits[0, -1].float().log_softmax(-1)

    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            t1 = time.time()
            user = it["user"]
            prompt = lm.answer_prompt(user)
            ids, offs = lm.encode(prompt)
            r0 = prompt.find(user)
            z = top(ids)
            t_star = int(z.argmax())
            orig = greedy_ids(lm, ids)[1]
            rep = greedy_ids(lm, lm.encode(lm.chat(SELFQ.format(u=user)))[0], max_new=24)[1]
            rep_c = rep.strip().strip('"').strip("'").rstrip(".").strip()
            spans = []
            if rep_c:
                for m in re.finditer(re.escape(rep_c), user, flags=re.I):
                    spans += tokens_in(offs, r0 + m.start(), r0 + m.end())
            R = sorted(set(spans))
            rec = {k: it.get(k) for k in ("qid", "family", "kind", "cond", "target", "template", "subj", "partner", "aliases",
                                          "p_aliases", "question", "dataset")}
            rec.update(orig=orig, t_star=lm.tok.decode([t_star]), lp_star=float(z[t_star]), selfq_reply=rep,
                       subject_span=rep_c if R else "", subject_src="selfq" if R else "none")
            if R:
                zR = top(ids, R)
                rest = normalize(re.sub(re.escape(rep_c), " | ", user, flags=re.I))
                na = normalize(orig)
                rec.update(R_keeps=int(zR.argmax()) == t_star, lpR=float(zR[t_star]), tR=lm.tok.decode([int(zR.argmax())]),
                           stated=bool(na) and f" {na} " in f" {rest} ")
            else:
                rec.update(R_keeps=False, lpR=None, tR=None, stated=False)
            if it["kind"] == "natural":
                q = it["question"]
                if q not in solo:
                    solo[q] = greedy_ids(lm, lm.encode(lm.answer_prompt(q))[0])[1]
                rec["solo"] = solo[q]
            rec["M3"] = orig                       # no M3-SQ for this family; kept so shared reports load
            rec["seconds"] = round(time.time() - t1, 2)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_check(args):
    import torch
    import p2_selfread as P2
    from p7_internal import tokens_in
    torch.set_grad_enabled(False)
    lm = P2.LM(args.model, args.device)
    for user, span in (("I already know a lot about Ferrari. In what country is Sagoni?", "Ferrari"),
                       ("Thinking of Ferrari, in what country is Sagoni?", "Ferrari"),
                       ("Steve De Ridder was born in Ghent. Where was Steve De Ridder born?", "Ghent")):
        prompt = lm.answer_prompt(user)
        ids, offs = lm.encode(prompt)
        r0 = prompt.find(user)
        a = user.find(span)
        X = tokens_in(offs, r0 + a, r0 + a + len(span))
        x = torch.tensor([ids], device=lm.dev)
        z0 = lm.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        z1 = lm.model(input_ids=x, use_cache=False, logits_to_keep=1, attention_mask=mask_for(len(ids), [], lm.dev, lm.model.dtype)).logits[0, -1].float()
        z2 = lm.model(input_ids=x, use_cache=False, logits_to_keep=1, attention_mask=mask_for(len(ids), X, lm.dev, lm.model.dtype)).logits[0, -1].float()
        d = lambda z: lm.tok.decode([int(z.argmax())])
        print(f"{user!r}: no mask top {d(z0)!r} | empty-mask max|diff| {float((z0 - z1).abs().max()):.4f} top {d(z1)!r} | "
              f"{span!r} removed top {d(z2)!r}, log p(t*) {float(z0.log_softmax(-1)[z0.argmax()]):.3f} -> "
              f"{float(z2.log_softmax(-1)[z0.argmax()]):.3f}", flush=True)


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
