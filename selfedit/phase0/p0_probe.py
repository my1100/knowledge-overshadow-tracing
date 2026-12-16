#!/usr/bin/env python
"""
Phase 0 label-free attention-scaling probe.

probe: for every item (including null prompts)
  1. regenerate the greedy draft unpadded (this is the answer the probe explains)
  2. find the commit position (first content token of the draft, gold-free)
  3. for every word unit u of the user message and every scale s in {0.3, 3}:
       logp_{u,s} = log-softmax at the commit position with kappa=s on u's keys
  4. store, for a tracked token set, the base and per-row log-probs, plus
     full-vocab per-row statistics (top-2, argmax after contrastive
     redistribution). Gold / partner tokens are tracked for EVALUATION ONLY;
     nothing label-free in the analysis reads them.

edit: run joint multi-unit edits chosen by the analysis (label-free rule,
  random-unit control, oracle verification) through the same contrastive
  redistribution as the tracer (logp_base + alpha * gate(delta)) at the commit
  token, then continue greedily with no intervention and score the answer.

Usage:
  python p0_probe.py probe --items data/probe_set.jsonl --out data/probe.jsonl --device cuda:0
  python p0_probe.py edit  --probe data/probe.jsonl --edits out/edits.jsonl --out out/edits_res.jsonl
"""
import argparse
import json
import os
import time

import torch

from common import (MODEL_7B, KappaPatch, alias_match, answer_logp, commit_offset, first_line,
                    format_prompt, greedy_continue, is_non_answer, load_model, read_jsonl,
                    smooth_gate, word_units)

SCALES = (0.3, 3.0, 0.7, 1.43)   # strong pair (tracer default) + mild pair; rows are unit-major
TOPK = 20


def first_tokens(tok, aliases, leading_space):
    ids = set()
    for a in aliases:
        for v in {a, a[:1].upper() + a[1:], a.lower()}:
            for pre in ([" "] if leading_space else ["", " "]):
                t = tok(pre + v, add_special_tokens=False).input_ids
                if t:
                    ids.add(t[0])
    return sorted(ids)


@torch.no_grad()
def probe_item(model, tok, kp, item, chunk):
    user = item["user"]
    prompt = format_prompt(tok, user)
    pids = tok(prompt, add_special_tokens=False).input_ids
    draft = greedy_continue(model, tok, pids, 16)
    draft_text = first_line(tok.decode(draft, skip_special_tokens=True))
    c = commit_offset(tok, draft, user)
    ctx = pids + draft[:c]
    x = torch.tensor([ctx], device=model.device)

    r0 = prompt.find(user)
    spans = {k: [(a + r0, b + r0) for a, b in v] for k, v in item.get("spans", {}).items()}
    units = word_units(tok, prompt, (r0, r0 + len(user)), {})  # all roles "Q" for now
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    for u in units:
        a, b = enc[u["positions"][0]][0], enc[u["positions"][-1]][1]
        for role, ss in spans.items():
            if any(a < se and b > s0 for s0, se in ss):
                u["role"] = role
                break

    if item.get("probe_roles"):
        units = [u for u in units if u["role"] in item["probe_roles"]]

    base = answer_logp(model, x)[0]
    d = int(base.argmax())
    T = len(ctx)
    rows = []
    for u in units:
        for s in SCALES:
            k = torch.ones(T)
            k[u["positions"]] = s
            rows.append(k)
    kappa = torch.stack(rows)
    lp = answer_logp(model, x, kp, kappa, chunk=chunk)          # (R, V)

    lead = c > 0
    gold = first_tokens(tok, item.get("aliases", []), lead)
    partner = first_tokens(tok, item.get("p_aliases", []) or [], lead)
    top = torch.topk(base, TOPK).indices.tolist()
    tracked = list(dict.fromkeys(top + [d] + gold + partner))
    tr = torch.tensor(tracked)

    top2 = torch.topk(lp, 2, dim=-1)
    redis = base[None] + smooth_gate(lp - base[None])
    redis_arg = redis.argmax(-1)
    probs = base.exp()
    ent = float(-(probs * base.clamp_min(-80)).sum())

    return {
        "qid": item["qid"], "group": item["group"], "kind": item["kind"], "rel": item.get("rel"),
        "user": user, "aliases": item.get("aliases", []), "p_aliases": item.get("p_aliases", []),
        "log_pop_ratio": item.get("log_pop_ratio"), "matched": item.get("matched"),
        "label_correct": item.get("correct"),
        "draft": draft_text, "draft_ids": draft, "commit": c, "ctx_ids": ctx,
        "draft_non_answer": is_non_answer(draft_text),
        "draft_correct": alias_match(draft_text, item.get("aliases", [])) if item.get("aliases") else None,
        "draft_is_partner": alias_match(draft_text, item["p_aliases"]) if item.get("p_aliases") else None,
        "units": [{"text": u["text"], "role": u["role"], "positions": u["positions"]} for u in units],
        "scales": list(SCALES), "d": d, "entropy": ent,
        "tracked": tracked, "gold_tok": gold, "partner_tok": partner, "top": top,
        "base": [round(float(v), 4) for v in base[tr]],
        "rows": [[round(float(v), 4) for v in r] for r in lp[:, tr]],
        "row_top2_ids": top2.indices.tolist(),
        "row_top2_lp": [[round(float(v), 4) for v in r] for r in top2.values],
        "row_redis_arg": redis_arg.tolist(),
    }


def cmd_probe(args):
    items = read_jsonl(args.items)
    if args.groups:
        keep = set(args.groups.split(","))
        items = [i for i in items if i["group"] in keep]
    done = set()
    if os.path.exists(args.out):
        done = {r["qid"] for r in read_jsonl(args.out)}
    todo = [i for i in items if i["qid"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[probe] {len(items)} items, {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    if args.threads:
        torch.set_num_threads(args.threads)
    model, tok = load_model(args.model, args.device)
    t0 = time.time()
    with KappaPatch(model) as kp, open(args.out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = probe_item(model, tok, kp, it, args.chunk)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            el = time.time() - t0
            print(f"  {n}/{len(todo)} {it['group']:<16} units={len(rec['units']):>2} "
                  f"draft={rec['draft'][:40]!r}  {el/n:.1f}s/item eta {el/n*(len(todo)-n)/60:.1f} min",
                  flush=True)


@torch.no_grad()
def cmd_edit(args):
    probes = {r["qid"]: r for r in read_jsonl(args.probe)}
    edits = read_jsonl(args.edits)
    done = set()
    if os.path.exists(args.out):
        done = {(r["qid"], r["edit"]) for r in read_jsonl(args.out)}
    todo = [e for e in edits if (e["qid"], e["edit"]) not in done]
    print(f"[edit] {len(edits)} edits, {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    if args.threads:
        torch.set_num_threads(args.threads)
    model, tok = load_model(args.model, args.device)
    t0 = time.time()
    base_cache = {}
    with KappaPatch(model) as kp, open(args.out, "a") as f:
        for n, e in enumerate(todo, 1):
            p = probes[e["qid"]]
            ctx = p["ctx_ids"]
            x = torch.tensor([ctx], device=model.device)
            if e["qid"] not in base_cache:
                base_cache = {e["qid"]: answer_logp(model, x)[0]}
            base = base_cache[e["qid"]]
            k = torch.ones(1, len(ctx))
            for pos, kap in e["kappas"].items():
                k[0, int(pos)] = float(kap)
            lp = answer_logp(model, x, kp, k)[0]
            adj = base + e.get("alpha", 1.0) * smooth_gate(lp - base)
            t = int(adj.argmax())
            if t == p["d"]:
                text = p["draft"]
            else:
                kp.kappa = None
                cont = greedy_continue(model, tok, ctx + [t], 16)
                text = first_line(tok.decode(p["draft_ids"][: p["commit"]] + [t] + cont, skip_special_tokens=True))
            rec = {"qid": e["qid"], "edit": e["edit"], "new_tok": t, "changed": t != p["d"],
                   "answer": text, "correct": alias_match(text, p["aliases"]) if p["aliases"] else None}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 20 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  {n}/{len(todo)} {el/n:.2f}s/edit", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("probe", "edit"):
        a = sp.add_parser(name)
        a.add_argument("--out", required=True)
        a.add_argument("--model", default=MODEL_7B)
        a.add_argument("--device", default="cpu")
        a.add_argument("--threads", type=int, default=0)
        a.add_argument("--chunk", type=int, default=16)
        if name == "probe":
            a.add_argument("--items", required=True)
            a.add_argument("--groups", default="")
            a.add_argument("--limit", type=int, default=0)
        else:
            a.add_argument("--probe", required=True)
            a.add_argument("--edits", required=True)
    args = ap.parse_args()
    {"probe": cmd_probe, "edit": cmd_edit}[args.cmd](args)


if __name__ == "__main__":
    main()
