"""Go/no-go: probe-located, agent-gated attention edit vs. baselines, on a fresh sharp testbed.

  select  : every partner-answer error among fresh paired queries + target-matched correct queries
  gen     : 7B greedy answers under every method variant (attention edits batched per item)
  judge   : agent LLM says whether the probe's top supporting word is a distractor (P(Yes) vs P(No))
  analyze : dev-tuned kappa, test report, target-clustered bootstrap, GO / NO-GO

Methods (all answer with OLMo-2-7B-Instruct):
  B1 prompt   : instruction to answer about exactly what is asked and ignore other entities
  B2 ctx      : damp every context word before the question sentence (kappa tuned)
  B3 P        : damp the other entity's whole name (needs the P span; generous baseline)
  B4 q        : amplify the question sentence (PASTA-style; kappa tuned)
  M1          : probe top supporter -> agent judges it a distractor -> damp that word
  M2          : same gate -> tell the model in words instead of editing attention
  ref         : same edit, perfect relevance gate (top supporter lies in P)
"""
import argparse
import json
import os
import random
import re
import time
from collections import defaultdict

import numpy as np
import torch

import p0_analyze as A
from common import (MODEL_7B, KappaPatch, alias_match, first_line, format_prompt, is_non_answer,
                    load_model, read_jsonl, write_jsonl)
from p0_eval import split_of, target_id

DEFAULT_MODEL = "allenai/Olmo-3.1-32B-Instruct"   # was Qwen/Qwen3.5-27B (switched 2026-12-04, no-Chinese-LLM rule)
DAMPS, AMPS = (0.3, 0.7), (1.43, 3.0)
THRS = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0)   # judge gate: fire if logp(Yes) - logp(No) > thr (tuned on dev)
NOTE_PROMPT = ("(Answer about exactly what the question asks. Ignore any other people, places, "
               "works, or things mentioned in the message.)")
JUDGE = ('A question-answering model was given this message:\n\n"{user}"\n\n'
         'While answering, the model relied most heavily on the word "{w}".\n\n'
         'Does the word "{w}" belong to the name of a different person, place, work, or thing '
         'than the one the question asks about? Answer Yes or No.')


def note_say(w):
    return (f'(Note: the word "{w}" refers to something other than what the question asks about. '
            f'Do not let it influence your answer.)')


# ------------------------------------------------------------------ select
def cmd_select(args):
    rng = random.Random(args.seed)
    pairs = read_jsonl(args.pairs)
    wrong = [p for p in pairs if p.get("is_partner_answer") and not p["correct"] and not is_non_answer(p["answer"])]
    right = [p for p in pairs if p["correct"]]
    by_t = defaultdict(list)
    for p in right:
        by_t[p["r_qid"]].append(p)
    for v in by_t.values():
        rng.shuffle(v)
    n_w = defaultdict(int)
    for p in wrong:
        n_w[p["r_qid"]] += 1
    # target-matched correct queries: as many from the same target as it has errors
    pc = []
    for t, k in n_w.items():
        pc += by_t[t][:k]
        by_t[t] = by_t[t][k:]
    n_matched = len(pc)
    rest = [p for t, v in by_t.items() for p in v[:1]]
    rng.shuffle(rest)
    pc += rest[: max(0, len(wrong) - len(pc))]
    items = [dict(p, group="induced") for p in wrong] + [dict(p, group="paired_correct") for p in pc]
    write_jsonl(args.out, items)
    print(f"[select] induced={len(wrong)} on {len(n_w)} targets; paired_correct={len(pc)} "
          f"({n_matched} from the same targets)")


# ------------------------------------------------------------- shared bits
def item_info(r, item):
    """Label-free quantities: unit groups, probe's top supporter (mild pair)."""
    A.DAMP, A.AMP = 0.7, 1.43
    s = A.item_stats(r)
    units = r["units"]
    q = item["question"]
    nq = len(re.findall(r"\S+", q)) if item["user"].endswith(q) else 0
    qu = list(range(len(units) - nq, len(units))) if nq else []
    cu = [i for i in range(len(units)) if i not in qu]
    pu = [i for i, u in enumerate(units) if u["role"] == "P"]
    top = int(np.argmax(s["sup"]))
    w = re.sub(r"^\W+|\W+$", "", units[top]["text"]) or units[top]["text"]
    pos = lambda idx: sorted({p for i in idx for p in units[i]["positions"]})
    return {"top": top, "w": w, "top_role": units[top]["role"], "top_sup": float(s["sup"][top]),
            "q_pos": pos(qu), "c_pos": pos(cu), "p_pos": pos(pu), "top_pos": pos([top])}


def _decode(tok, ids):
    out = []
    for t in ids:
        if t in (tok.eos_token_id, tok.pad_token_id):
            break
        out.append(t)
    return first_line(tok.decode(out, skip_special_tokens=True))


def _gen(model, tok, x, max_new=16):
    with torch.no_grad():
        o = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
                           max_new_tokens=max_new, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return o[:, x.shape[1]:].tolist()


def _shard(rows, args):
    return [r for i, r in enumerate(rows) if i % args.nshards == args.shard]


# --------------------------------------------------------------------- gen
def cmd_gen(args):
    items = {i["qid"]: i for i in read_jsonl(args.items)}
    probes = _shard([r for r in read_jsonl(args.probe) if r["group"] in ("induced", "paired_correct")], args)
    done = {r["qid"] for r in read_jsonl(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in probes if r["qid"] not in done]
    print(f"[gen] {len(probes)} items, {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    model, tok = load_model(args.model, args.device)
    t0 = time.time()
    with KappaPatch(model) as kp, open(args.out, "a") as f:
        for n, r in enumerate(todo, 1):
            it = items[r["qid"]]
            info = item_info(r, it)
            pids = r["ctx_ids"][: len(r["ctx_ids"]) - r["commit"]]
            T = len(pids)
            variants = [("draft", [], 1.0)]
            variants += [(f"ctx_{k}", info["c_pos"], k) for k in DAMPS]
            variants += [(f"P_{k}", info["p_pos"], k) for k in DAMPS]
            variants += [(f"q_{k}", info["q_pos"], k) for k in AMPS]
            variants += [(f"top_{k}", info["top_pos"], k) for k in DAMPS]
            K = torch.ones(len(variants), T)
            for i, (_, ps, k) in enumerate(variants):
                for p in ps:
                    K[i, p] = k
            assert (K[:, 0] == 1).all()     # decode steps read column 0 (see KappaPatch slicing)
            x = torch.tensor([pids], device=model.device).expand(len(variants), -1).contiguous()
            kp.kappa = K
            outs = _gen(model, tok, x)
            kp.kappa = None
            ans = {}
            for (name, _, _), o in zip(variants, outs):
                ans[name] = _decode(tok, o)
            for name, extra in (("prompt", NOTE_PROMPT), ("say", note_say(info["w"]))):
                ids = tok(format_prompt(tok, it["user"] + "\n\n" + extra), add_special_tokens=False).input_ids
                ans[name] = _decode(tok, _gen(model, tok, torch.tensor([ids], device=model.device))[0])
            rec = {"qid": r["qid"], "group": r["group"], "log_pop_ratio": it["log_pop_ratio"],
                   "template": it.get("template"), "probe_draft": r["draft"],
                   **{k: v for k, v in info.items() if not k.endswith("_pos")},
                   "n_q": len(info["q_pos"]), "n_c": len(info["c_pos"]), "n_p": len(info["p_pos"]),
                   "ans": {k: {"text": v, "correct": alias_match(v, it["aliases"]),
                               "partner": alias_match(v, it["p_aliases"])} for k, v in ans.items()}}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 20 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} {(time.time() - t0) / n:.2f}s/item", flush=True)


# ------------------------------------------------------------------- judge
def cmd_judge(args):
    items = {i["qid"]: i for i in read_jsonl(args.items)}
    probes = [r for r in read_jsonl(args.probe) if r["group"] in ("induced", "paired_correct")]
    done = {r["qid"] for r in read_jsonl(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in probes if r["qid"] not in done]
    print(f"[judge {args.model}] {len(probes)} items, {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.multi_gpu:
        n = torch.cuda.device_count()
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="auto",
            max_memory={i: "23GiB" for i in range(n)})
        dev = "cuda:0"
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": args.device})
        dev = args.device
    model.eval()
    yes, no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    kw = {"enable_thinking": False} if "qwen" in args.model.lower() else {}
    t0 = time.time()
    with open(args.out, "a") as f:
        for n, r in enumerate(todo, 1):
            it = items[r["qid"]]
            info = item_info(r, it)
            msg = JUDGE.format(user=it["user"], w=info["w"])
            p = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                        add_generation_prompt=True, **kw)
            x = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
            with torch.no_grad():
                lp = model(input_ids=x).logits[0, -1].float().log_softmax(-1)
            rec = {"qid": r["qid"], "w": info["w"], "lp_yes": float(lp[yes]), "lp_no": float(lp[no]),
                   "top_tok": tok.decode(int(lp.argmax()))}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} {(time.time() - t0) / n:.2f}s/item", flush=True)


# ----------------------------------------------------------------- analyze
def _rates(rows, ok):
    w = [ok[i] for i, r in enumerate(rows) if r["group"] == "induced"]
    c = [ok[i] for i, r in enumerate(rows) if r["group"] == "paired_correct"]
    return (np.mean(w) if w else np.nan), (1 - np.mean(c) if c else np.nan), len(w), len(c)


def _net(fix, harm, pi):
    return 100 * (pi * fix - (1 - pi) * harm)


def cmd_analyze(args):
    gen = read_jsonl(args.gen)
    judges = {name: {r["qid"]: r for r in read_jsonl(path)} for name, path in
              (("27B", args.judge27), ("7B", args.judge7)) if path and os.path.exists(path)}
    pairs = read_jsonl(args.pairs)
    lr = np.array([p["log_pop_ratio"] for p in pairs])
    err = np.array([bool(p.get("is_partner_answer")) and not p["correct"] and not is_non_answer(p["answer"])
                    for p in pairs])
    hi_cut = float(np.median(lr))
    strata = {"all": (lambda r: True, float(err.mean())),
              f"high popularity ratio (log10 ratio >= {hi_cut:.2f})": (lambda r: r["log_pop_ratio"] >= hi_cut,
                                                                       float(err[lr >= hi_cut].mean()))}
    # drop label flips: in-batch draft must agree with the selection label
    rows, flips = [], 0
    for r in gen:
        if r["ans"]["draft"]["correct"] != (r["group"] == "paired_correct"):
            flips += 1
            continue
        r["_split"], r["_t"] = split_of(r["qid"]), target_id(r["qid"])
        for name, J in judges.items():
            j = J.get(r["qid"])
            r[f"jm_{name}"] = (j["lp_yes"] - j["lp_no"]) if j else -np.inf
        rows.append(r)

    def m_fixed(name):
        return lambda r, g: r["ans"][name]["correct"]

    def m_kappa(prefix):
        return lambda r, g: r["ans"][f"{prefix}_{g}"]["correct"]

    def m_gated(gate, fix_name):
        """g = (kappa, judge threshold)"""
        return lambda r, g: (r["ans"][fix_name(g[0])]["correct"] if gate(r, g[1]) else r["ans"]["draft"]["correct"])

    base = [("draft (no change)", m_fixed("draft"), [None], "–")]
    baselines = [
        ("B1 prompt: answer exactly what is asked, ignore other entities", m_fixed("prompt"), [None], "nothing"),
        ("B2 always damp all context before the question", m_kappa("ctx"), list(DAMPS), "question boundary"),
        ("B3 always damp the other entity's name", m_kappa("P"), list(DAMPS), "other-entity span"),
        ("B4 always amplify the question sentence", m_kappa("q"), list(AMPS), "question boundary"),
    ]
    mains = []
    for name in judges:
        g = (lambda n: lambda r, thr: r[f"jm_{n}"] > thr)(name)
        who = "27B agent" if name == "27B" else "7B judging itself"
        mains.append((f"M1 probe + {who} gate + damp the word", m_gated(g, lambda k: f"top_{k}"),
                      [(k, th) for k in DAMPS for th in THRS], f"probe + {who}"))
        mains.append((f"M2 probe + {who} gate + tell it in words", m_gated(g, lambda k: "say"),
                      [(None, th) for th in THRS], f"probe + {who}"))
    ref = [("ref: probe + perfect relevance gate + damp the word",
            m_gated(lambda r, thr: r["top_role"] == "P", lambda k: f"top_{k}"), [(k, None) for k in DAMPS],
            "probe + P span (upper bound)")]
    methods = base + baselines + mains + ref
    primary = next((m[0] for m in mains if m[0].startswith("M1") and "27B" in m[0]),
                   next((m[0] for m in mains if m[0].startswith("M1")), None))

    rng = np.random.default_rng(0)
    L = ["# Go / no-go: agent-gated attention edit vs. baselines (fresh sharp testbed)\n",
         f"Items: {len(rows)} after dropping {flips} label flips; "
         f"targets: {len({r['_t'] for r in rows})}; dev/test split by target.",
         "Kappa is chosen on dev; all numbers below are test. 95% CIs resample targets (clustered bootstrap).",
         f"Primary method (pre-specified): **{primary}**.\n"]
    out = {}
    for sname, (sel, pi) in strata.items():
        sub = [r for r in rows if sel(r)]
        dev = [r for r in sub if r["_split"] == "dev"]
        test = [r for r in sub if r["_split"] == "test"]
        tt = sorted({r["_t"] for r in test})
        by_t = defaultdict(list)
        for i, r in enumerate(test):
            by_t[r["_t"]].append(i)
        B = 2000
        boots = [np.concatenate([by_t[t] for t in rng.choice(tt, len(tt))]) for _ in range(B)]
        res = {}
        for name, fn, grid, uses in methods:
            best = max(grid, key=lambda g: (_net(*_rates(dev, [fn(r, g) for r in dev])[:2], pi), -grid.index(g)))
            ok = np.array([fn(r, best) for r in test], float)
            grp = np.array([r["group"] == "induced" for r in test])
            fix, harm, nw, nc = _rates(test, ok)
            bn = []
            for b in boots:
                w, c = ok[b][grp[b]], ok[b][~grp[b]]
                bn.append(_net(w.mean(), 1 - c.mean(), pi) if len(w) and len(c) else np.nan)
            bn = np.array(bn)
            res[name] = {"g": best, "fix": fix, "harm": harm, "nw": nw, "nc": nc, "net": _net(fix, harm, pi),
                         "ci": np.nanpercentile(bn, [2.5, 97.5]).tolist(), "boot": bn, "uses": uses,
                         "dev_net": _net(*_rates(dev, [fn(r, best) for r in dev])[:2], pi)}
        best_bl = max((m[0] for m in baselines), key=lambda n: res[n]["dev_net"])
        L.append(f"## {sname}: π = {pi:.1%}\n")
        L.append(f"dev: {len(dev)} items; test: {sum(r['group'] == 'induced' for r in test)} wrong / "
                 f"{sum(r['group'] == 'paired_correct' for r in test)} right drafts on {len(tt)} targets\n")
        L.append("| method | uses | κ (dev) | fixes | breaks | net per 100 | 95% CI | break-even π |")
        L.append("|---|---|---|---|---|---|---|---|")
        for name, *_ in methods:
            v = res[name]
            be = v["harm"] / (v["fix"] + v["harm"]) if v["fix"] + v["harm"] > 0 else float("nan")
            star = " ← best baseline (dev)" if name == best_bl else ""
            L.append(f"| {name}{star} | {v['uses']} | {v['g'] if v['g'] is not None else '–'} | "
                     f"{v['fix']:.0%} of {v['nw']} | {v['harm']:.0%} of {v['nc']} | {v['net']:+.2f} | "
                     f"{v['ci'][0]:+.2f} to {v['ci'][1]:+.2f} | {be:.0%} |")
        L.append("")
        verdict = {}
        for name in [m[0] for m in mains if m[0].startswith("M1")] + [ref[0][0]]:
            d = res[name]["boot"] - res[best_bl]["boot"]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            dd = res[name]["net"] - res[best_bl]["net"]
            L.append(f"- {name} minus best baseline: {dd:+.2f} per 100 (95% CI {lo:+.2f} to {hi:+.2f})")
            verdict[name] = {"delta": dd, "delta_ci": [float(lo), float(hi)]}
        L.append("")
        out[sname] = {"pi": pi, "best_baseline": best_bl, "verdict": verdict,
                      "methods": {k: {kk: vv for kk, vv in v.items() if kk != "boot"} for k, v in res.items()}}
        if sname != "all" and primary:
            p = res[primary]
            go = p["ci"][0] > 0 and verdict[primary]["delta_ci"][0] > 0
            L.append(f"**{'GO' if go else 'NO-GO'}** on the pre-specified criterion: primary net CI lower bound "
                     f"{p['ci'][0]:+.2f} (needs > 0); difference vs best baseline CI lower bound "
                     f"{verdict[primary]['delta_ci'][0]:+.2f} (needs > 0).\n")
            out["go"] = bool(go)

    # judge diagnostics
    L.append("## Judge diagnostics (all items)\n")
    L.append("| judge | says distractor when top word is in the other entity | ... when it is not | gate fires on wrong / right drafts |")
    L.append("|---|---|---|---|")
    for name in judges:
        inP = [r[f"jm_{name}"] > 0 for r in rows if r["top_role"] == "P"]
        notP = [r[f"jm_{name}"] > 0 for r in rows if r["top_role"] != "P"]
        gw = [r[f"jm_{name}"] > 0 for r in rows if r["group"] == "induced"]
        gc = [r[f"jm_{name}"] > 0 for r in rows if r["group"] == "paired_correct"]
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score([r["top_role"] == "P" for r in rows], [r[f"jm_{name}"] for r in rows])
            L.append(f"| {name}: AUROC of judge score for 'top word is in the other entity' = {auc:.2f} | | | |")
        except ValueError:
            pass
        L.append(f"| {name} (threshold 0) | {np.mean(inP):.0%} of {len(inP)} | {np.mean(notP):.0%} of {len(notP)} | "
                 f"{np.mean(gw):.0%} / {np.mean(gc):.0%} |")
    tw = [r["top_role"] == "P" for r in rows if r["group"] == "induced"]
    tc = [r["top_role"] == "P" for r in rows if r["group"] == "paired_correct"]
    L.append(f"\nProbe localization: top supporter in the other entity for {np.mean(tw):.0%} of wrong drafts, "
             f"{np.mean(tc):.0%} of right drafts.")
    os.makedirs(args.out, exist_ok=True)
    open(os.path.join(args.out, "report.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(args.out, "metrics.json"), "w"), indent=2, default=float)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("select")
    a.add_argument("--pairs", required=True); a.add_argument("--out", required=True)
    a.add_argument("--seed", type=int, default=3)
    for name in ("gen", "judge"):
        a = sp.add_parser(name)
        a.add_argument("--items", required=True); a.add_argument("--probe", required=True)
        a.add_argument("--out", required=True); a.add_argument("--device", default="cuda:0")
        a.add_argument("--model", default=MODEL_7B if name == "gen" else DEFAULT_MODEL)
        a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
        if name == "judge":
            a.add_argument("--multi-gpu", action="store_true")
    a = sp.add_parser("analyze")
    a.add_argument("--gen", required=True); a.add_argument("--pairs", required=True)
    a.add_argument("--judge27", default=""); a.add_argument("--judge7", default="")
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    {"select": cmd_select, "gen": cmd_gen, "judge": cmd_judge, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
