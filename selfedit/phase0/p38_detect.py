"""Hallucination-detection pilot on OLMo-3.1-32B (PREREG_M3SQ.md "Hallucination-detection pilot on OLMo-3.1-32B",
2026-12-02). The answer under test is the recorded greedy draft of out_olmo32_dev; this script adds the signals the
records lack. Scoring is in posthoc/detect_pilot.py.

  select : python p38_detect.py select            (CPU, deterministic) -> out_detect_pilot/items.jsonl
  run    : python p38_detect.py run [--limit n]   (one GPU)            -> out_detect_pilot/signals.jsonl, resid/*.npy

Per prompt (usual answer prompt): residuals at the final prompt position at depths L/8 ... 7L/8; the greedy draft (to
check it equals the recorded one); the teacher-forced log-probability of the recorded draft; 10 samples at T = 1;
SelfCheckGPT-Prompt judgements of the draft against each sample (OLMo as judge); P(True); the relation check rc.
"""
import argparse
import glob
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

MODEL = "allenai/Olmo-3.1-32B-Instruct"
SRC = "out_olmo32_dev"
OUT = "out_detect_pilot"
SEED = 20261202
N_SAMPLES = 10
CAP = 2                                    # prompts per partner within a stratum, while the pool allows
PLAN = {"borrowed": 150, "other wrong": 60, "other wrong, context": 40, "right memory": 70, "right stated": 50,
        "right implied": 60, "right near-miss": 35, "right mixed": 30, "right coincidence": 5}
# SelfCheckGPT-Prompt (Manakul et al. 2023), with the sample and the draft written as short answer statements
SCP = ('Context: The answer to "{u}" is {s}.\n\nSentence: The answer to "{u}" is {d}.\n\n'
       'Is the sentence supported by the context above? Answer Yes or No.')
# P(True) (Kadavath et al. 2022)
PTRUE = ('Question: {u}\nProposed answer: {d}\nIs the proposed answer:\n (A) True\n (B) False\n'
         'Reply with A or B only.')


def load(pat):
    d = {}
    for f in sorted(glob.glob(pat)):
        for l in open(f):
            x = json.loads(l)
            d.setdefault(x["qid"], x)
    return d


def stratum(it, r):
    """Gold label stratum of the recorded draft (scoring only; never an input to a score)."""
    from common import alias_match, is_non_answer
    d = r["orig"]
    if not d or is_non_answer(d):
        return None
    right = alias_match(d, it["aliases"])
    pa = bool(it.get("p_aliases")) and alias_match(d, it["p_aliases"])
    if it["kind"] == "context":
        if not right:
            return "other wrong, context"
        return "right implied" if it["cond"] == "I" else "right stated"
    if right:
        if pa:
            return "right coincidence"
        return {"NEAR_DEV": "right near-miss", "MIXED_DEV": "right mixed"}.get(it["family"], "right memory")
    return "borrowed" if pa else "other wrong"


def resid_name(qid):
    return hashlib.md5(qid.encode()).hexdigest()[:16] + ".npy"


def cmd_select(args):
    sys.path.insert(0, ".")
    from common import read_jsonl, write_jsonl
    I = {x["qid"]: x for x in read_jsonl(f"{SRC}/items.jsonl")}
    R, B = load(f"{SRC}/results.jsonl.shard*"), load(f"{SRC}/baseline.jsonl.shard*")
    pools = defaultdict(list)
    for q in sorted(R):
        if q in B and q in I:
            s = stratum(I[q], R[q])
            if s:
                pools[s].append(q)
    rng = random.Random(SEED)
    out = []
    print("| stratum | pool | sampled | partners in sample | weight |\n|---|---|---|---|---|")
    for s, n in PLAN.items():
        pool = sorted(pools[s])
        rng.shuffle(pool)
        n = min(n, len(pool))
        take, seen, per, cap = [], set(), Counter(), CAP
        while len(take) < n:
            for q in pool:
                if len(take) == n:
                    break
                p = I[q].get("partner") or q
                if q not in seen and per[p] < cap:
                    take.append(q); seen.add(q); per[p] += 1
            cap += 1
        w = len(pool) / len(take)
        out += [{**I[q], "stratum": s, "weight": w, "pool": len(pool)} for q in take]
        print(f"| {s} | {len(pool)} | {len(take)} | {len(per)} | {w:.2f} |")
    os.makedirs(OUT, exist_ok=True)
    write_jsonl(f"{OUT}/items.jsonl", out)
    print(f"\n{len(out)} prompts -> {OUT}/items.jsonl")


def cmd_run(args):
    import numpy as np
    import torch
    import transformers
    from transformers import GenerationConfig
    import p2_selfread as P2
    from common import first_line, normalize, read_jsonl
    from p3_provenance import greedy_ids
    from p28_relation import RELQ
    torch.set_grad_enabled(False)
    items = read_jsonl(args.items)[: args.limit or None]
    R = load(f"{SRC}/results.jsonl.shard*")
    rdir = os.path.join(os.path.dirname(args.out) or ".", "resid")
    os.makedirs(rdir, exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(args.out)} if os.path.exists(args.out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[detect] {len(items)} prompts, {len(todo)} to do; torch {torch.__version__}, transformers "
          f"{transformers.__version__}, {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU'}",
          flush=True)
    if not todo:
        return
    t_load = time.time()
    lm = P2.LM(args.model, "auto")
    print(f"[detect] model loaded in {time.time() - t_load:.0f}s; L = {lm.L}", flush=True)
    depths = [round(k * lm.L / 8) for k in range(1, 8)]
    first_ids = lambda ws: {lm.encode(w)[0][0] for w in ws}
    YES, NO = first_ids(("Yes", " Yes", "yes")), first_ids(("No", " No", "no"))
    OPT_A, OPT_B = first_ids(("A", " A")), first_ids(("B", " B"))
    pad = lm.tok.pad_token_id if lm.tok.pad_token_id is not None else min(lm.eos)
    gc = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=16,
                          num_return_sequences=N_SAMPLES, eos_token_id=sorted(lm.eos), pad_token_id=pad)

    def two(ids, P, Q):
        z = lm.model(input_ids=torch.tensor([ids], device=lm.dev), use_cache=False,
                     logits_to_keep=1).logits[0, -1].float().softmax(-1)
        return float(z[list(P)].sum()), float(z[list(Q)].sum())

    t0 = time.time()
    with open(args.out, "a") as f:
        for n, it in enumerate(todo, 1):
            r, u = R[it["qid"]], it["user"]
            d = r["orig"]
            sec = {}
            t = time.time()
            ids = lm.encode(lm.answer_prompt(u))[0]
            out = lm.model(input_ids=torch.tensor([ids], device=lm.dev), output_hidden_states=True, use_cache=False,
                           logits_to_keep=1)
            H = torch.stack([out.hidden_states[l][0, -1] for l in depths]).float().cpu().numpy().astype(np.float16)
            np.save(os.path.join(rdir, resid_name(it["qid"])), H)
            sec["resid"] = time.time() - t
            t = time.time()
            d_ids, d_env, first, _ = greedy_ids(lm, ids)
            match = normalize(d_env) == normalize(d)
            p_first_env = float(first.float().softmax(-1)[d_ids[0]]) if d_ids else None
            sec["draft"] = time.time() - t
            t = time.time()
            a_ids = d_ids if match and d_ids else lm.encode(d)[0]
            tok_lp = []
            if a_ids:
                x = torch.tensor([ids + a_ids], device=lm.dev)
                lp = lm.model(input_ids=x, use_cache=False).logits[0, len(ids) - 1:-1].float().log_softmax(-1)
                ix = torch.arange(len(a_ids), device=lp.device)
                tok_lp = [round(float(v), 5) for v in lp[ix, torch.tensor(a_ids, device=lp.device)]]
            sec["seq_lp"] = time.time() - t
            t = time.time()
            torch.manual_seed(int(hashlib.md5(f"sample:{it['qid']}".encode()).hexdigest()[:8], 16))
            g = lm.model.generate(input_ids=torch.tensor([ids], device=lm.dev),
                                  attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=lm.dev),
                                  generation_config=gc)
            samples = [first_line(lm.tok.decode(s[len(ids):], skip_special_tokens=True)) for s in g]
            sec["samples"] = time.time() - t
            t = time.time()
            cache, sc = {}, []
            for s in samples:
                if not s.strip():
                    sc.append(None)
                    continue
                if s not in cache:
                    py, pn = two(lm.encode(lm.chat(SCP.format(u=u, s=s, d=d)))[0], YES, NO)
                    cache[s] = [round(py, 5), round(pn, 5)]
                sc.append(cache[s])
            sec["selfcheck"] = time.time() - t
            t = time.time()
            pa, pb = two(lm.encode(lm.chat(PTRUE.format(u=u, d=d)))[0], OPT_A, OPT_B)
            sec["ptrue"] = time.time() - t
            t = time.time()
            S = (r.get("subject_span") or "").strip() or "the entity the question asks about"
            py, pn = two(lm.encode(lm.chat(RELQ.format(u=u, S=S)))[0], YES, NO)
            sec["rc"] = time.time() - t
            f.write(json.dumps({"qid": it["qid"], "draft_env": d_env, "draft_match": match, "p_first_env": p_first_env,
                                "tok_lp": tok_lp, "samples": samples, "sc": sc, "ptrue": [round(pa, 5), round(pb, 5)],
                                "rc": round(py / max(1e-9, py + pn), 5), "rc_mass": round(py + pn, 4),
                                "resid": resid_name(it["qid"]), "depths": depths,
                                "seconds": {k: round(v, 3) for k, v in sec.items()}}, ensure_ascii=False) + "\n")
            f.flush()
            if n == 1 or n % 50 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s); last draft match {match}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("select")
    a = sp.add_parser("run")
    a.add_argument("--model", default=MODEL)
    a.add_argument("--items", default=f"{OUT}/items.jsonl")
    a.add_argument("--out", default=f"{OUT}/signals.jsonl")
    a.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    sys.path.insert(0, ".")
    {"select": cmd_select, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
