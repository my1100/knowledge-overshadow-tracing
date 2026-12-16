#!/usr/bin/env python
"""
Follow-up A: consistency voting over single-word attention edits (full answers).

run (model): for every probed item
  1. recompute the single-unit edited distributions at the commit token (all
     units x all scales), with KL(base || edited) per edit
  2. candidate first tokens = draft + every first token an edit proposes
     (redistributed and direct argmax) + the base top-4 tokens
  3. continue each candidate greedily (no intervention) into a full answer;
     cluster answers by normalized text
  4. score every cluster's answer sequence under the base pass and under
     every edited pass (sequence log-prob)
  5. self-consistency baseline: 20 samples at T=0.7 from the plain prompt
analyze (CPU): label-free selection rules, switching margin tuned on dev,
  reported on test; gold is used only to score the final answers.

  python p0_vote.py run --probe data/probe.jsonl --out data/vote.jsonl --device cuda:0
  python p0_vote.py analyze --vote data/vote.jsonl --pairs data/pairs_ans.jsonl \
      --stage1 data/stage1_ans.jsonl --out out_vote
"""
import argparse
import hashlib
import json
import os
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from common import (MODEL_7B, KappaPatch, alias_match, first_line, greedy_continue, load_model,
                    normalize, read_jsonl, smooth_gate)
from p0_eval import HALLUC, POPULATIONS, prevalence, split_of, table, tune_and_test

MAX_CANDS = int(os.environ.get("MAX_CANDS", 8))
N_SAMPLES = 20
MILD, STRONG = (0.7, 1.43), (0.3, 3.0)


def answer_tokens(tok, toks):
    """answers are scored on their first line: cut at the first newline token"""
    out = []
    for t in toks:
        if "\n" in tok.decode([t]):
            break
        out.append(t)
    return out


def kappa_rows(r, T):
    rows = []
    for u in r["units"]:
        for s in r["scales"]:
            k = torch.ones(T)
            k[u["positions"]] = s
            rows.append(k)
    return torch.stack(rows)


@torch.no_grad()
def last_logp(model, x, kp=None, kappa=None, chunk=16):
    if kappa is None:
        if kp is not None:
            kp.kappa = None
        return F.log_softmax(model(x, logits_to_keep=1).logits[:, -1].float(), -1)
    out = []
    for s in range(0, kappa.shape[0], chunk):
        kp.kappa = kappa[s : s + chunk]
        out.append(F.log_softmax(model(x.expand(kp.kappa.shape[0], -1), logits_to_keep=1).logits[:, -1].float(), -1))
    kp.kappa = None
    return torch.cat(out)


@torch.no_grad()
def seq_logp(model, ids, n_ans, kp=None, kappa=None, chunk=16):
    """sum log p of the last n_ans tokens of ids; one value per kappa row"""
    x = torch.tensor([ids], device=model.device)
    tgt = x[0, -n_ans:]

    def score(m):
        lg = m.logits[:, :-1].float()            # predictions for the last n_ans tokens
        lp = F.log_softmax(lg, -1)
        return lp.gather(-1, tgt.expand(lp.shape[0], -1)[..., None])[..., 0].sum(-1)

    if kappa is None:
        if kp is not None:
            kp.kappa = None
        return score(model(x, logits_to_keep=n_ans + 1))
    out = []
    for s in range(0, kappa.shape[0], chunk):
        kp.kappa = kappa[s : s + chunk]
        out.append(score(model(x.expand(kp.kappa.shape[0], -1), logits_to_keep=n_ans + 1)))
    kp.kappa = None
    return torch.cat(out)


@torch.no_grad()
def run_item(model, tok, kp, r, chunk, seed):
    ctx, c = r["ctx_ids"], r["commit"]
    prefix, pids = r["draft_ids"][:c], ctx[: len(ctx) - c]
    x = torch.tensor([ctx], device=model.device)
    T = len(ctx)
    K = kappa_rows(r, T)
    base = last_logp(model, x)[0]
    rows = last_logp(model, x, kp, K, chunk)
    kl = (base.exp()[None] * (base[None] - rows)).sum(-1)
    redis = (base[None] + smooth_gate(rows - base[None])).argmax(-1).tolist()
    direct = rows.argmax(-1).tolist()
    d = int(base.argmax())
    top4 = torch.topk(base, 4).indices.tolist()
    cr, cd = Counter(redis), Counter(direct)
    voted = sorted((set(redis) | set(direct)) - {d}, key=lambda t: (-cr[t], -cd[t], -float(base[t])))
    # draft + base runner-ups (always kept: baselines and the verifier's plain set use them) + voted tokens
    cand_toks = list(dict.fromkeys([d] + [t for t in top4 if t != d] + voted))[: MAX_CANDS + 3]

    clusters, tok2c = [], {}
    for t in cand_toks:
        if t == d:
            toks = answer_tokens(tok, r["draft_ids"][c:]) or [d]
        else:
            toks = answer_tokens(tok, [t] + greedy_continue(model, tok, ctx + [t], 16)) or [t]
        text = first_line(tok.decode(prefix + toks, skip_special_tokens=True))
        key = normalize(text)
        idx = next((i for i, cl in enumerate(clusters) if cl["norm"] == key), None)
        if idx is None:
            idx = len(clusters)
            clusters.append({"norm": key, "text": text, "toks": toks, "first_toks": [],
                             "correct": alias_match(text, r["aliases"]) if r["aliases"] else None,
                             "is_partner": alias_match(text, r["p_aliases"]) if r.get("p_aliases") else None})
        clusters[idx]["first_toks"].append(t)
        tok2c[t] = idx
    for cl in clusters:
        ids = ctx + cl["toks"]
        Kx = torch.cat([K, torch.ones(K.shape[0], len(cl["toks"]))], 1)
        cl["base_seq"] = float(seq_logp(model, ids, len(cl["toks"]))[0])
        cl["row_seq"] = [round(float(v), 4) for v in seq_logp(model, ids, len(cl["toks"]), kp, Kx, chunk)]

    torch.manual_seed(seed)
    px = torch.tensor([pids], device=model.device)
    kp.kappa = None
    out = model.generate(input_ids=px, attention_mask=torch.ones_like(px), do_sample=True, temperature=0.7,
                         top_p=1.0, num_return_sequences=N_SAMPLES, max_new_tokens=16,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    samples = [first_line(tok.decode(o[len(pids):], skip_special_tokens=True)) for o in out]

    return {
        "qid": r["qid"], "group": r["group"], "user": r["user"], "aliases": r["aliases"],
        "p_aliases": r.get("p_aliases", []), "draft": r["draft"], "d": d,
        "conf": float(base[d].exp()), "scales": r["scales"], "n_units": len(r["units"]),
        "row_scale": [s for _ in r["units"] for s in r["scales"]],
        "row_kl": [round(float(v), 5) for v in kl], "row_redis": redis, "row_direct": direct,
        "top4": top4, "tok2c": {str(k): v for k, v in tok2c.items()}, "clusters": clusters,
        "draft_cluster": tok2c[d],
        "samples": samples, "samples_norm": [normalize(s) for s in samples],
        "samples_correct": [alias_match(s, r["aliases"]) if r["aliases"] else None for s in samples],
    }


def cmd_run(args):
    probes = [r for r in read_jsonl(args.probe) if r["group"] in HALLUC
              and not r["draft_non_answer"] and bool(r["draft_correct"]) != HALLUC[r["group"]]]
    probes = [r for i, r in enumerate(probes) if i % args.nshards == args.shard]
    done = {r["qid"] for r in read_jsonl(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in probes if r["qid"] not in done][: args.limit or None]
    print(f"[vote] {len(probes)} items, {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    if args.threads:
        torch.set_num_threads(args.threads)
    model, tok = load_model(args.model, args.device)
    t0 = time.time()
    with KappaPatch(model) as kp, open(args.out, "a") as f:
        for n, r in enumerate(todo, 1):
            seed = int(hashlib.md5(r["qid"].encode()).hexdigest()[:8], 16)   # stable across shards/resumes
            rec = run_item(model, tok, kp, r, args.chunk, seed=seed)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            el = time.time() - t0
            print(f"  {n}/{len(todo)} {r['group']:<16} clusters={len(rec['clusters'])} "
                  f"{el/n:.1f}s/item eta {el/n*(len(todo)-n)/60:.1f} min", flush=True)


# ------------------------------------------------------------------ analysis
def rows_of(r, scales):
    return [i for i, s in enumerate(r["row_scale"]) if s in scales]


def vote_pick(r, rows, field, weights, g):
    w = np.array(r["row_kl"]) if weights == "kl" else np.ones(len(r["row_scale"]))
    votes = np.zeros(len(r["clusters"]))
    tot = 0.0
    for i in rows:
        tot += w[i]
        ci = r["tok2c"].get(str(r[field][i]))
        if ci is not None:
            votes[ci] += w[i]
    dc = r["draft_cluster"]
    b = int(np.argmax(votes))
    return b if (b != dc and votes[b] - votes[dc] > g * max(tot, 1e-9)) else dc


def soft_pick(r, rows, g):
    S = []
    for cl in r["clusters"]:
        v = np.array(cl["row_seq"])[rows]
        S.append(np.log(np.mean(np.exp(v - v.max()))) + v.max())
    S = np.array(S)
    dc = r["draft_cluster"]
    b = int(np.argmax(S))
    return b if (b != dc and S[b] - S[dc] > g) else dc


def sc_correct(r, g):
    cnt = Counter(r["samples_norm"])
    dn = r["clusters"][r["draft_cluster"]]["norm"]
    top, nt = cnt.most_common(1)[0]
    if top != dn and nt - cnt.get(dn, 0) > g:
        i = r["samples_norm"].index(top)
        return bool(r["samples_correct"][i])
    return bool(r["clusters"][r["draft_cluster"]]["correct"])


def runnerup_correct(r, g):
    if r["conf"] < g:
        ci = r["tok2c"].get(str(r["top4"][1] if r["top4"][0] == r["d"] else r["top4"][0]))
        if ci is not None:
            return bool(r["clusters"][ci]["correct"])
    return bool(r["clusters"][r["draft_cluster"]]["correct"])


def methods():
    fr = [0, 0.05, 0.1, 0.2, 0.3, 0.5]
    nat = [0, 0.1, 0.25, 0.5, 1, 2]
    M = []
    for sname, sc in [("mild", MILD), ("strong", STRONG), ("all", MILD + STRONG)]:
        M.append((f"hard vote, redistributed, uniform, {sname} edits",
                  lambda r, g, sc=sc: _cc(r, vote_pick(r, rows_of(r, sc), "row_redis", "uniform", g)), fr))
        M.append((f"hard vote, redistributed, KL-weighted, {sname} edits",
                  lambda r, g, sc=sc: _cc(r, vote_pick(r, rows_of(r, sc), "row_redis", "kl", g)), fr))
        M.append((f"hard vote, direct argmax, uniform, {sname} edits",
                  lambda r, g, sc=sc: _cc(r, vote_pick(r, rows_of(r, sc), "row_direct", "uniform", g)), fr))
        M.append((f"soft vote: mean P(answer) over {sname} edits",
                  lambda r, g, sc=sc: _cc(r, soft_pick(r, rows_of(r, sc), g)), nat))
    M.append(("baseline: self-consistency, 20 samples T=0.7", sc_correct, [0, 1, 2, 4, 6, 10]))
    M.append(("baseline: swap to runner-up when confidence < margin", runnerup_correct,
              [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]))
    return M


def _cc(r, ci):
    return bool(r["clusters"][ci]["correct"])


def cmd_analyze(args):
    recs = read_jsonl(args.vote)
    for r in recs:
        r["_split"] = split_of(r["qid"])
    pis = prevalence(args.pairs, args.stage1, args.pi_partner)
    os.makedirs(args.out, exist_ok=True)
    L = ["# Follow-up A: consistency voting over attention edits\n",
         f"Items: {Counter((r['group'], r['_split']) for r in recs)}\n"]
    res = {}
    for pop, groups in POPULATIONS.items():
        items = [r for r in recs if r["group"] in groups]
        if len({r["group"] for r in items}) < 2:
            continue
        hal = [r for r in items if HALLUC[r["group"]]]
        L.append(f"## {pop}\n")
        L.append(f"- correct answer anywhere among edit candidates (selection ceiling): "
                 f"{np.mean([any(c['correct'] for c in r['clusters']) for r in hal]):.0%} of wrong drafts; "
                 f"mean clusters per item {np.mean([len(r['clusters']) for r in items]):.1f}")
        L.append(f"- correct answer among the 20 samples: {np.mean([any(r['samples_correct']) for r in hal]):.0%} of wrong drafts\n")
        rows = [("draft (no change)", tune_and_test(items, lambda r, g: _cc(r, r["draft_cluster"]), [0], pis[pop]))]
        for name, fn, grid in methods():
            rows.append((name, tune_and_test(items, fn, grid, pis[pop])))
        L.append(table(rows, pop, pis[pop]))
        res[pop] = {n: v for n, v in rows}
    open(os.path.join(args.out, "report.md"), "w").write("\n".join(L))
    json.dump(res, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--probe", required=True); a.add_argument("--out", required=True)
    a.add_argument("--model", default=MODEL_7B); a.add_argument("--device", default="cpu")
    a.add_argument("--threads", type=int, default=0); a.add_argument("--chunk", type=int, default=16)
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    a = sp.add_parser("analyze")
    a.add_argument("--vote", required=True); a.add_argument("--pairs", required=True)
    a.add_argument("--stage1", required=True); a.add_argument("--out", required=True)
    a.add_argument("--pi-partner", action="store_true", help="prevalence = partner-answer rate (sharp testbed)")
    args = ap.parse_args()
    {"run": cmd_run, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
