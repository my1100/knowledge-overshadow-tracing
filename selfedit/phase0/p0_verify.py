#!/usr/bin/env python
"""
Follow-up B: the same model as verifier of candidate answers.

The model sees the ORIGINAL prompt (partner mention included -- the situation
it actually faces) and 2-4 lettered candidate answers, with no probe numbers
and no hint which one is its own draft. Its pick is read from the letter
log-probs at the first answer token, summed over two orderings (a shuffled
order and its reverse) to cancel position bias.

Candidate sets (the draft is always included):
  edit   : top-3 alternatives surfaced by single-word attention edits (vote order)
  plain  : the base distribution's runner-up first tokens, continued (no probe)
  sample : the 3 most frequent other answers among 20 temperature samples

  python p0_verify.py run --vote data/vote.jsonl --out data/verify.jsonl --device cuda:0
  python p0_verify.py analyze --verify data/verify.jsonl --pairs data/pairs_ans.jsonl \
      --stage1 data/stage1_ans.jsonl --out out_verify
"""
import argparse
import json
import os
import random
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from common import MODEL_7B, load_model, read_jsonl
from p0_eval import HALLUC, POPULATIONS, prevalence, split_of, table, tune_and_test

LETTERS = "ABCD"
MILD = (0.7, 1.43)


def candidate_sets(r):
    cl = r["clusters"]
    dc = r["draft_cluster"]
    draft = {"text": cl[dc]["text"], "correct": cl[dc]["correct"], "is_draft": True}
    # edit: hard-vote order over mild edits (redistributed), ties by soft score
    votes = Counter()
    for i, s in enumerate(r["row_scale"]):
        if s in MILD:
            ci = r["tok2c"].get(str(r["row_redis"][i]))
            if ci is not None and ci != dc:
                votes[ci] += 1
    soft = {i: np.mean(np.exp(np.array(c["row_seq"]))) for i, c in enumerate(cl)}
    edit = sorted(votes, key=lambda i: (-votes[i], -soft[i]))[:3]
    plain = []
    for t in r["top4"]:
        ci = r["tok2c"].get(str(t))
        if ci is not None and ci != dc and ci not in plain:
            plain.append(ci)
    plain = plain[:3]
    sc = Counter(n for n in r["samples_norm"] if n and n != cl[dc]["norm"])
    sample = []
    for n, _ in sc.most_common(3):
        i = r["samples_norm"].index(n)
        sample.append({"text": r["samples"][i], "correct": r["samples_correct"][i], "is_draft": False})
    mk = lambda ids: [draft] + [{"text": cl[i]["text"], "correct": cl[i]["correct"], "is_draft": False} for i in ids]
    return {"edit": mk(edit), "plain": mk(plain), "sample": [draft] + sample}


def build_prompt(tok, user, options):
    lines = "\n".join(f"{LETTERS[i]}. {o['text']}" for i, o in enumerate(options))
    msg = (f"{user}\n\nHere are some candidate answers:\n{lines}\n\n"
           f"Which candidate answer is correct? Answer with the letter only.")
    if not tok.chat_template:   # base test model (smoke tests only)
        return f"{tok.bos_token}Question: {msg}\nAnswer:"
    return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def letter_logp(model, tok, prompt, n):
    ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
    lp = F.log_softmax(model(ids, logits_to_keep=1).logits[0, -1].float(), -1)
    lt = [tok(L, add_special_tokens=False).input_ids[0] for L in LETTERS[:n]]
    return [float(lp[t]) for t in lt]


def cmd_run(args):
    recs = read_jsonl(args.vote)
    done = {r["qid"] for r in read_jsonl(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in recs if r["qid"] not in done][: args.limit or None]
    print(f"[verify] {len(recs)} items, {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    if args.threads:
        torch.set_num_threads(args.threads)
    model, tok = load_model(args.model, args.device)
    t0 = time.time()
    with open(args.out, "a") as f:
        for n, r in enumerate(todo, 1):
            out = {"qid": r["qid"], "group": r["group"], "sets": {}}
            for name, opts in candidate_sets(r).items():
                if len(opts) < 2:
                    out["sets"][name] = None
                    continue
                rng = random.Random(f"{r['qid']}|{name}")
                order = list(range(len(opts)))
                rng.shuffle(order)
                score = np.zeros(len(opts))
                first_pick = None
                for perm in (order, order[::-1]):
                    lp = letter_logp(model, tok, build_prompt(tok, r["user"], [opts[i] for i in perm]), len(opts))
                    if first_pick is None:
                        first_pick = int(np.argmax(lp))
                    for pos, i in enumerate(perm):
                        score[i] += lp[pos]
                out["sets"][name] = {"options": opts, "score": score.tolist(), "first_order_pos": first_pick}
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            if n % 20 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  {n}/{len(todo)} {el/n:.2f}s/item", flush=True)


def pick_correct(r, name, g):
    s = r["sets"].get(name)
    if not s:
        return bool(r["_draft_correct"])
    sc = np.array(s["score"])
    b = int(np.argmax(sc))
    if b != 0 and sc[b] - sc[0] > g:          # option 0 is always the draft
        return bool(s["options"][b]["correct"])
    return bool(s["options"][0]["correct"])


def cmd_analyze(args):
    recs = read_jsonl(args.verify)
    vote = {r["qid"]: r for r in read_jsonl(args.vote)}
    for r in recs:
        r["_split"] = split_of(r["qid"])
        v = vote[r["qid"]]
        r["_draft_correct"] = v["clusters"][v["draft_cluster"]]["correct"]
    pis = prevalence(args.pairs, args.stage1, args.pi_partner)
    os.makedirs(args.out, exist_ok=True)
    L = ["# Follow-up B: same model as verifier of candidate answers\n"]
    grid = [0, 0.5, 1, 2, 4, 8]
    res = {}
    for pop, groups in POPULATIONS.items():
        items = [r for r in recs if r["group"] in groups]
        if len({r["group"] for r in items}) < 2:
            continue
        hal = [r for r in items if HALLUC[r["group"]]]
        L.append(f"## {pop}\n")
        for name in ("edit", "plain", "sample"):
            sets = [r["sets"].get(name) for r in hal]
            inset = np.mean([bool(s) and any(o["correct"] for o in s["options"][1:]) for s in sets])
            fp = [r["sets"][name]["first_order_pos"] for r in items if r["sets"].get(name)]
            L.append(f"- {name}: correct alternative offered for {inset:.0%} of wrong drafts; "
                     f"first-ordering picks letter A {np.mean([p == 0 for p in fp]):.0%} "
                     f"(uniform ≈ {np.mean([1/len(r['sets'][name]['options']) for r in items if r['sets'].get(name)]):.0%})")
        L.append("")
        rows = [("draft (no change)", tune_and_test(items, lambda r, g: bool(r["_draft_correct"]), [0], pis[pop]))]
        for name in ("edit", "plain", "sample"):
            rows.append((f"verifier, {name} candidates, no margin",
                         tune_and_test(items, lambda r, g, n=name: pick_correct(r, n, 0), [0], pis[pop])))
            rows.append((f"verifier, {name} candidates, dev-tuned margin",
                         tune_and_test(items, lambda r, g, n=name: pick_correct(r, n, g), grid, pis[pop])))
        L.append(table(rows, pop, pis[pop]))
        res[pop] = {n: v for n, v in rows}
    open(os.path.join(args.out, "report.md"), "w").write("\n".join(L))
    json.dump(res, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--vote", required=True); a.add_argument("--out", required=True)
    a.add_argument("--model", default=MODEL_7B); a.add_argument("--device", default="cpu")
    a.add_argument("--threads", type=int, default=0); a.add_argument("--limit", type=int, default=0)
    a = sp.add_parser("analyze")
    a.add_argument("--verify", required=True); a.add_argument("--vote", required=True)
    a.add_argument("--pairs", required=True); a.add_argument("--stage1", required=True)
    a.add_argument("--out", required=True); a.add_argument("--pi-partner", action="store_true")
    args = ap.parse_args()
    {"run": cmd_run, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
