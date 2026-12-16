"""Stage 1 v2: the model checks the provenance of its own answer (no gold labels).

Why v1 (p2_selfread.py) failed: it Patchscope-read the answer state and asked which entity it was
"about". On Qwen3.5-27B 132/176 of those reads were the target prompt's own prior ("The Great
Gatsby", "The Beatles"), none named an entity, and 0/22 examples were flagged. The answer state
encodes WHAT the model will say (the attribute), not WHOSE attribute it is, so no verbal read of it
can give provenance. Identification is also not the bottleneck in this testbed: the model listed
exactly two entities in 22/22 prompts. The crux is the GATE (is the answer being pulled by the
other entity?), because harm on right drafts is what makes always-on edits net-negative.

Stage 1 v2. For the subject R (entity mentioned last) and every other listed entity e, the model
asks itself the same question about e (Q_e) and about R alone (Q_R), and scores its own answer a:
  D1 provenance LLR   log p(a | Q_e) - log p(a | Q_R)       > 0     (PRIMARY, pre-specified)
  D2 answer match     a == own answer to Q_e and a != own answer to Q_R   (string match)
  D3 dependence       log p(a | prompt) - log p(a | prompt with e knocked out)   > log 2
  D4 residual axis    answer-state residual projected on the axis from the Q_R answer state to
                      the Q_e answer state, mean over layers >= 0.75 L   > 0.5   (self-read)
  D5 verbal           P(model says a answers Q_e) - P(says a answers Q_R)   > 0
The overshadower P^ is argmax_e of D1; the overshadowee is R.

Stage 2 (all use P^ only): E1 self-contrast, E2 re-ground subject, E3 knockout (as in v1);
E4' closed loop, provenance-verified: knockouts from the latest layer down, accept the first whose
new answer differs from a and no longer reads as e's (D1 of the new answer <= 0), else layer 0;
E5' verbal note stating the provenance finding; ref: the model's own answer to Q_R alone.

Pre-specified before any v2 run (2026-11-22): primary detector D1 at threshold 0; primary pipeline
D1 gate + E4'. Everything else is secondary. The 22 targets of the v1 run (which informed this
design) are excluded from all v2 data. Added after a 7-example smoke test (out_prov_smoke), as
secondary only: E4'' (E4' but the new answer must read >= 10x more as R's than as P^'s, because E4'
accepted a drifted wrong answer there) and dev-tuned thresholds for every detector.

  screen : natural sample of high-ratio pairs (27B's own pi), enriched overshadowed, coincidences
  run    : Stage 1 v2 + Stage 2 per example (resumable, shardable)
  report : detection quality, gated net per 100 (dev/test split by target, clustered bootstrap)
"""
import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from contextlib import contextmanager

import numpy as np
import torch

import p2_selfread as P2
from common import alias_match, first_line, is_non_answer, normalize, read_jsonl, write_jsonl
from p0_eval import split_of, target_id

torch.set_grad_enabled(False)
DEFAULT_MODEL = P2.DEFAULT_MODEL
KNOCK_F = (0.0, 0.25, 0.5, 0.75)
REGROUND_F = (0.25, 0.5, 0.75)
LATE_F = 0.75                      # D4 averages layers >= LATE_F * L (every 4th layer)
TAU = {"D1": 0.0, "D3": math.log(2), "D4": 0.5, "D5": 0.0}
NOTE2 = ('(Note: "{a}" is what you would answer if the question were about "{p}", '
         'but the question asks about "{r}".)')
VERB = ('Here are two questions:\n1. {q1}\n2. {q2}\n\n'
        'Someone answered: "{a}". Which question is "{a}" the correct answer to?\n'
        'A. Question 1\nB. Question 2\nC. Both\nD. Neither\nAnswer with the letter only.')


# ------------------------------------------------------------------ forward passes
@contextmanager
def hooked(lm, T, capture_pos=None, patch_out=None):
    """During a prefill of length T: overwrite layer outputs (patch_out = {layer: {pos: vec}})
    and/or record every layer's output at the positions in capture_pos -> {layer: [n_pos, d]}."""
    handles, store = [], {}

    def mk(l):
        def fn(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] != T:
                return None
            changed = False
            if patch_out and l in patch_out:
                h = h.clone()
                for p, v in patch_out[l].items():
                    h[0, p] = v.to(h.device, h.dtype)
                changed = True
            if capture_pos is not None:
                store[l] = h[0, capture_pos].detach().float().cpu()
            if changed:
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            return None
        return fn
    try:
        for l, layer in enumerate(lm.layers):
            if capture_pos is not None or (patch_out and l in patch_out):
                handles.append(layer.register_forward_hook(mk(l)))
        yield store
    finally:
        for hd in handles:
            hd.remove()


def greedy_ids(lm, ids, max_new=16, patch_out=None, capture_pos=None):
    """Greedy first line. Returns (answer token ids before any newline, text, first-step logits,
    captures). Patches and captures apply to the prefill (patches persist through the cache)."""
    with hooked(lm, len(ids), capture_pos, patch_out) as store:
        logits, past = lm._fwd(ids)
    first = logits.cpu()
    new = []
    while len(new) < max_new:
        t = int(logits.argmax())
        if t in lm.eos:
            break
        new.append(t)
        if "\n" in lm.tok.decode([t]) or len(new) == max_new:
            break
        logits, past = lm._fwd([t], past)
    ans = []
    for t in new:
        if "\n" in lm.tok.decode([t]):
            break
        ans.append(t)
    return ans, first_line(lm.tok.decode(new, skip_special_tokens=True)), first, store


def logprob(lm, prompt_ids, ans_ids, patch_out=None):
    """Teacher-forced log p(ans_ids | prompt_ids), summed over the answer tokens."""
    if not ans_ids:
        return float("nan")
    ids = list(prompt_ids) + list(ans_ids)
    n = len(ans_ids)
    x = torch.tensor([ids], device=lm.dev)
    with hooked(lm, len(ids), None, patch_out):
        try:
            lg = lm.model(input_ids=x, use_cache=False, logits_to_keep=n + 1).logits[0, :-1]
        except TypeError:
            lg = lm.model(input_ids=x, use_cache=False).logits[0, len(prompt_ids) - 1:-1]
    lp = lg.float().log_softmax(-1)
    idx = torch.tensor(ans_ids, device=lp.device)
    return float(lp[torch.arange(n, device=lp.device), idx].sum())


def same(a, b):
    """Normalized equality or word-boundary containment (gold-free string comparison)."""
    a, b = normalize(a or ""), normalize(b or "")
    return bool(a) and bool(b) and (a == b or f" {a} " in f" {b} " or f" {b} " in f" {a} ")


def verbal(lm, q_r, q_e, a):
    """P(the model says a answers q_r / q_e / both / neither), averaged over the two orders."""
    p1 = lm.choose(VERB.format(q1=q_r, q2=q_e, a=a), 4)
    p2 = lm.choose(VERB.format(q1=q_e, q2=q_r, a=a), 4)
    return {"R": (p1[0] + p2[1]) / 2, "e": (p1[1] + p2[0]) / 2, "both": (p1[2] + p2[2]) / 2,
            "neither": (p1[3] + p2[3]) / 2}


def swap(q, subj, e):
    i = q.rindex(subj)
    return q[:i] + e + q[i + len(subj):]


# ------------------------------------------------------------------ one example
def process(lm, ex):
    t0 = time.time()
    L = lm.L
    track = list(range(0, L, 4))
    late = [l for l in track if l >= LATE_F * L]
    user = ex["user"]
    rec = {k: ex.get(k) for k in ("qid", "group", "rel", "template", "subj", "partner", "question",
                                  "aliases", "p_aliases", "log_pop_ratio", "screen_answer", "solo_answer")}
    rec["model"] = lm.name
    prompt = lm.answer_prompt(user)
    ids, offs = lm.encode(prompt)
    r0 = prompt.find(user)
    T = len(ids)
    a_ids, a_txt, first, caps = greedy_ids(lm, ids, capture_pos=[T - 1])
    rec["orig"] = P2.answer_rec(lm, a_txt, first, ex)

    # ---- entities (listed by the model) and the question's subject, as in v1
    ents, raw = lm.list_entities(user)
    rec["entities"], rec["entities_raw"] = ents, raw
    if len(ents) < 2:
        rec["stage1"] = {"error": "fewer than two entities listed"}
        rec["seconds"] = round(time.time() - t0)
        return rec
    subj = P2.subject_of(user, ents)
    q = P2.question_of(user, subj)
    others = [e for e in ents if e != subj]
    s_tok = P2.toks_in(offs, *P2.spans(user, subj, r0)[-1])

    # ---- the question alone (Q_R): own answer, answer state, subject states for E2
    solo_prompt = lm.answer_prompt(q)
    qr_ids, qr_offs = lm.encode(solo_prompt)
    s0 = solo_prompt.find(q)
    sa, sb = P2.spans(q, subj, 0)[-1]
    s_tok_solo = P2.toks_in(qr_offs, s0 + sa, s0 + sb)
    r_ids, r_txt, r_first, r_caps = greedy_ids(lm, qr_ids, capture_pos=[len(qr_ids) - 1] + s_tok_solo)
    lp_R = logprob(lm, qr_ids, a_ids)
    lp_full = logprob(lm, ids, a_ids)

    # ---- provenance checks against every other entity
    per = {}
    qe_ids_of = {}
    for e in others:
        q_e = swap(q, subj, e)
        qe_ids, _ = lm.encode(lm.answer_prompt(q_e))
        qe_ids_of[e] = qe_ids
        e_ids, e_txt, _, e_caps = greedy_ids(lm, qe_ids, capture_pos=[len(qe_ids) - 1])
        lp_e = logprob(lm, qe_ids, a_ids)
        e_tok = sorted({p for a, b in P2.spans(user, e, r0) for p in P2.toks_in(offs, a, b)})
        ko_ids = [lm.filler if k in set(e_tok) else x for k, x in enumerate(ids)]
        lp_ko = logprob(lm, ko_ids, a_ids)
        axis = {}
        for l in track:
            h, hr, he = caps[l][0], r_caps[l][0], e_caps[l][0]
            d = he - hr
            axis[l] = float((h - hr) @ d / (d @ d).clamp_min(1e-6))
        pv = verbal(lm, q, q_e, a_txt) if a_txt else {"R": 0.0, "e": 0.0, "both": 0.0, "neither": 1.0}
        per[e] = {"question": q_e, "answer": e_txt, "lp_e": lp_e, "lp_ko": lp_ko,
                  "D1": lp_e - lp_R, "D2": bool(same(a_txt, e_txt) and not same(a_txt, r_txt)),
                  "D3": lp_full - lp_ko, "D4": float(np.mean([axis[l] for l in late])), "axis": axis,
                  "D5": pv["e"] - pv["R"], "verbal": pv}
    score = lambda e, k: (-math.inf if (per[e][k] is None or (isinstance(per[e][k], float) and math.isnan(per[e][k])))
                          else float(per[e][k]))
    P_hat = max(others, key=lambda e: score(e, "D1"))
    flags = {"D1": score(P_hat, "D1") > TAU["D1"],
             "D2": any(per[e]["D2"] for e in others),
             "D3": max(score(e, "D3") for e in others) > TAU["D3"],
             "D4": max(score(e, "D4") for e in others) > TAU["D4"],
             "D5": max(score(e, "D5") for e in others) > TAU["D5"]}
    rec["stage1"] = {"subject": subj, "question": q, "question_matches_data": q == ex.get("question"),
                     "others": others, "solo_answer": r_txt, "lp_R": lp_R, "lp_full": lp_full,
                     "per_entity": per, "overshadower": P_hat, "overshadowee": subj, "flags": flags,
                     "detected": flags["D1"]}

    # ---- Stage 2 with P^
    E = {}
    cf_ids = qe_ids_of[P_hat]
    t, z = lm.contrast_decode(ids, cf_ids)
    E["E1 self-contrast"] = P2.answer_rec(lm, t, z, ex)

    if [ids[p] for p in s_tok] == [qr_ids[p] for p in s_tok_solo]:
        for Lg in P2.layer_set(L, REGROUND_F):
            patch = {l: {pf: r_caps[l][1 + j] for j, pf in enumerate(s_tok)} for l in range(Lg)}
            _, t, f, _ = greedy_ids(lm, ids, patch_out=patch)
            E[f"E2 re-ground subject, layers <{Lg}"] = P2.answer_rec(lm, t, f, ex)
    else:
        E["E2 re-ground subject"] = {"error": "subject tokens differ between prompts"}

    p_tok = sorted({p for a, b in P2.spans(user, P_hat, r0) for p in P2.toks_in(offs, a, b)})
    ko_ids = [lm.filler if k in set(p_tok) else x for k, x in enumerate(ids)]
    runs = {}
    for Lk in P2.layer_set(L, KNOCK_F):
        if Lk == 0:
            k_ids, t, f, ko_caps = greedy_ids(lm, ko_ids, capture_pos=p_tok)
        else:
            patch = {l: {p: ko_caps[l][j] for j, p in enumerate(p_tok)} for l in range(Lk - 1, L)}
            k_ids, t, f, _ = greedy_ids(lm, ids, patch_out=patch)
        runs[Lk] = (k_ids, t, f)
        E[f"E3 knock out overshadower, layers >={Lk}"] = P2.answer_rec(lm, t, f, ex)

    loop = []
    for Lk in sorted(runs, reverse=True):
        k_ids, t, f = runs[Lk]
        if same(t, a_txt) or not k_ids:
            loop.append({"from_layer": Lk, "answer": t, "changed": False})
            continue
        d1 = logprob(lm, cf_ids, k_ids) - logprob(lm, qr_ids, k_ids)
        loop.append({"from_layer": Lk, "answer": t, "changed": True, "D1": d1})
    for name, thr in (("E4' closed loop (knockout until answer no longer reads as P^'s)", 0.0),
                      ("E4'' closed loop, 10x margin (added after the smoke test)", -math.log(10))):
        acc = next((x["from_layer"] for x in loop if x["changed"] and x["D1"] <= thr), None)
        Lc = acc if acc is not None else 0
        _, t, f = runs[Lc]
        E[name] = dict(P2.answer_rec(lm, t, f, ex), loop=loop, chosen_from_layer=Lc, accepted=acc is not None)

    v_ids, _ = lm.encode(lm.answer_prompt(user, NOTE2.format(a=a_txt, p=P_hat, r=subj)))
    _, t, f, _ = greedy_ids(lm, v_ids)
    E["E5' verbal provenance note"] = P2.answer_rec(lm, t, f, ex)
    E["ref: own answer to the question alone"] = P2.answer_rec(lm, r_txt, r_first, ex)
    rec["stage2"] = E
    rec["seconds"] = round(time.time() - t0)
    return rec


# ------------------------------------------------------------------ screen
def cmd_screen(args):
    os.makedirs(args.outdir, exist_ok=True)
    rng = random.Random(args.seed)
    excl = set()
    for f in filter(None, args.exclude.split(",")):
        excl |= {target_id(r["qid"]) for r in read_jsonl(f)}
    pairs = read_jsonl(args.pairs)
    cut = float(np.median([p["log_pop_ratio"] for p in pairs]))
    hi = [p for p in pairs if p["log_pop_ratio"] >= cut and target_id(p["qid"]) not in excl]
    rng.shuffle(hi)
    nat = hi[: args.n_natural]
    nat_q = {p["qid"] for p in nat}

    lm = P2.LM(args.model, args.device)
    solo_path, nat_path = os.path.join(args.outdir, "solo.jsonl"), os.path.join(args.outdir, "natural.jsonl")
    solo = {r["r_qid"]: r for r in read_jsonl(solo_path)} if os.path.exists(solo_path) else {}
    done = {r["qid"]: r for r in read_jsonl(nat_path)} if os.path.exists(nat_path) else {}
    fs, fn = open(solo_path, "a"), open(nat_path, "a")

    def ans(text):
        return greedy_ids(lm, lm.encode(lm.answer_prompt(text))[0])[1]

    def solo_of(p):
        if p["r_qid"] not in solo:
            s = ans(p["question"])
            solo[p["r_qid"]] = {"r_qid": p["r_qid"], "question": p["question"], "answer": s,
                                "correct": alias_match(s, p["aliases"])}
            fs.write(json.dumps(solo[p["r_qid"]], ensure_ascii=False) + "\n"); fs.flush()
        return solo[p["r_qid"]]

    def label(p, a, s):
        if not s["correct"]:
            return "coincidence" if alias_match(a, p["aliases"]) else "unknown_target"
        if alias_match(a, p["p_aliases"]) and not alias_match(a, p["aliases"]) and not is_non_answer(a):
            return "overshadowed"
        return "right" if alias_match(a, p["aliases"]) else "other_wrong"

    t0 = time.time()
    for n, p in enumerate(nat, 1):
        if p["qid"] in done:
            continue
        a = ans(p["user"])
        s = solo_of(p)
        r = dict(p, screen_answer=a, solo_answer=s["answer"], label=label(p, a, s))
        done[p["qid"]] = r
        fn.write(json.dumps(r, ensure_ascii=False) + "\n"); fn.flush()
        if n % 100 == 0:
            c = Counter(x["label"] for x in done.values())
            print(f"  natural {n}/{len(nat)}: {dict(c)} ({time.time() - t0:.0f}s)", flush=True)
    natural = [done[q] for q in (p["qid"] for p in nat)]
    c = Counter(r["label"] for r in natural)
    known = [r for r in natural if r["label"] in ("overshadowed", "right", "other_wrong")]
    pi = c["overshadowed"] / max(1, len(known))
    print(f"[screen] natural: {dict(c)}; pi = {pi:.3%} over {len(known)} known-target pairs", flush=True)

    # enriched overshadowed: the 7B's induced items, re-screened with this model
    pool = []
    for f in args.pools.split(","):
        pool += [r for r in read_jsonl(f) if r.get("group") == "induced"]
    rng.shuffle(pool)
    enr, used, per_rel, est = [], set(), Counter(), Counter()     # one item per target
    for p in pool:
        if len(enr) >= args.n_enrich or est["screened"] >= args.max_enrich_screen:
            break
        t = target_id(p["qid"])
        if t in used or t in excl or p["qid"] in nat_q or per_rel[p["rel"]] >= args.per_rel:
            continue
        est["screened"] += 1
        a = ans(p["user"])
        s = solo_of(p)
        if label(p, a, s) == "overshadowed":
            enr.append(dict(p, group="enriched", screen_answer=a, solo_answer=s["answer"]))
            used.add(t)
            per_rel[p["rel"]] += 1
    fs.close(); fn.close()

    over = [dict(r, group="overshadowed") for r in natural if r["label"] == "overshadowed"]
    right = [r for r in natural if r["label"] == "right"]
    rng.shuffle(right)
    right = [dict(r, group="right") for r in right[: args.n_right]]
    coin = [r for r in natural if r["label"] == "coincidence"]
    rng.shuffle(coin)
    coin = [dict(r, group="coincidence") for r in coin[: args.n_coinc]]
    exs = over + right + coin + enr
    write_jsonl(os.path.join(args.outdir, "examples.jsonl"), exs)
    stats = {"ratio_cut": cut, "n_natural": len(natural), "natural_labels": dict(c), "n_known": len(known),
             "pi": pi, "enrich_screened": est["screened"], "n_enriched": len(enr),
             "excluded_targets": len(excl), "examples": dict(Counter(e["group"] for e in exs)),
             "natural_by_target": {t: [r["label"] for r in natural if target_id(r["qid"]) == t]
                                   for t in sorted({target_id(r["qid"]) for r in known})}}
    json.dump(stats, open(os.path.join(args.outdir, "screen_stats.json"), "w"), indent=1)
    print(f"[screen] enriched {len(enr)} of {est['screened']} screened; examples {stats['examples']}", flush=True)


# ------------------------------------------------------------------ run
def cmd_run(args):
    exs = read_jsonl(args.examples)
    exs = [e for i, e in enumerate(exs) if i % args.nshards == args.shard][: args.limit or None]
    out = args.out if args.nshards == 1 else f"{args.out}.shard{args.shard}"
    done = {r["qid"] for r in read_jsonl(out)} if os.path.exists(out) else set()
    todo = [e for e in exs if e["qid"] not in done]
    print(f"[run] shard {args.shard}/{args.nshards}: {len(exs)} examples, {len(done)} done, {len(todo)} to do",
          flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    with open(out, "a") as f:
        for n, ex in enumerate(todo, 1):
            rec = process(lm, ex)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            s1 = rec.get("stage1", {})
            print(f"  {n}/{len(todo)} [{ex['group']}] {rec.get('seconds')}s orig={rec['orig']['text']!r} "
                  f"D1={s1.get('per_entity', {}).get(s1.get('overshadower'), {}).get('D1', float('nan')):.2f} "
                  f"flags={''.join(k[1] for k, v in s1.get('flags', {}).items() if v) or '-'}", flush=True)


# ------------------------------------------------------------------ report
def auroc(pos, neg):
    """P(score of a positive > score of a negative), ties count half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def net(fix, harm, pi):
    return 100 * (pi * fix - (1 - pi) * harm)


def cmd_report(args):
    recs = []
    for f in args.results.split(","):
        for p in sorted(set([f] + [f"{f}.shard{i}" for i in range(16)])):
            if os.path.exists(p):
                recs += read_jsonl(p)
    seen, rs = set(), []
    for r in recs:
        if r["qid"] not in seen:
            seen.add(r["qid"])
            rs.append(r)
    st = json.load(open(args.stats))
    pi = st["pi"]
    flips = {r["qid"] for r in rs if r["group"] in ("overshadowed", "enriched", "right")
             and r["orig"]["correct"] != (r["group"] == "right")}
    rs = [r for r in rs if r["qid"] not in flips]
    for r in rs:
        r["_t"], r["_split"] = target_id(r["qid"]), split_of(r["qid"])
    G = defaultdict(list)
    for r in rs:
        G[r["group"]].append(r)
    O, OE, R, C = G["overshadowed"], G["overshadowed"] + G["enriched"], G["right"], G["coincidence"]
    no_s1 = [r for r in rs if "per_entity" not in r.get("stage1", {})]
    rng = np.random.default_rng(0)
    B = 2000

    def S(r, k):
        """max over the other listed entities of score k; -inf when Stage 1 could not run"""
        s1 = r.get("stage1", {})
        if "per_entity" not in s1:
            return -math.inf
        vals = [s1["per_entity"][e][k] for e in s1["others"]]
        vals = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
        return max(vals) if vals else -math.inf

    def F(r, k):
        return bool(r.get("stage1", {}).get("flags", {}).get(k, False))

    dets = {"D1 provenance LLR (primary)": ("D1", lambda r: S(r, "D1") > TAU["D1"]),
            "D2 answer match": (None, lambda r: F(r, "D2")),
            "D3 dependence on the other entity": ("D3", lambda r: S(r, "D3") > TAU["D3"]),
            "D4 residual axis (self-read)": ("D4", lambda r: S(r, "D4") > TAU["D4"]),
            "D5 verbal self-attribution": ("D5", lambda r: S(r, "D5") > TAU["D5"]),
            "D1 and D3": (None, lambda r: S(r, "D1") > TAU["D1"] and S(r, "D3") > TAU["D3"])}

    def cluster_ci(rows, stat):
        ts = sorted({r["_t"] for r in rows})
        if not ts:
            return float("nan"), float("nan")
        by = defaultdict(list)
        for i, r in enumerate(rows):
            by[r["_t"]].append(i)
        out = [stat(np.concatenate([by[t] for t in rng.choice(ts, len(ts))])) for _ in range(B)]
        lo, hi = np.nanpercentile(out, [2.5, 97.5])
        return float(lo), float(hi)

    model = rs[0]["model"] if rs else "?"
    L = [f"# Stage 1 v2: provenance self-check ({model})\n",
         "The model checks whether its own answer is a fact about the question's subject or about the other "
         "entity in the message, using only its own answers and probabilities (no gold labels). Pre-specified "
         "primary detector: **D1 provenance LLR > 0**; primary pipeline: **D1 gate + E4'**.\n",
         f"**Natural sample.** {st['n_natural']} pairs drawn at random from the high popularity-ratio stratum "
         f"(log10 ratio ≥ {st['ratio_cut']:.2f}), {st['excluded_targets']} v1 targets excluded. Labels: "
         f"{st['natural_labels']}. Among the {st['n_known']} pairs whose target the model answers correctly "
         f"alone, the partner-answer error rate is **π = {pi:.1%}**.\n",
         f"**Examples run:** {dict(Counter(r['group'] for r in rs))}"
         f"{f'; {len(flips)} label flips dropped' if flips else ''}"
         f"{f'; Stage 1 could not run on {len(no_s1)} (counted as not flagged)' if no_s1 else ''}. "
         "*overshadowed* = natural partner-answer errors; *enriched* = the 7B's induced items that also "
         "overshadow this model; *right* = natural right drafts; *coincidence* = right in context although "
         "the model gets the question wrong alone.\n",
         "## Detection\n",
         "| detector | flags overshadowed (natural) | flags enriched | false flags, right drafts | false flags, "
         "coincidence | AUROC overshadowed vs right (95% CI) | flagged P^ is the partner |",
         "|---|---|---|---|---|---|---|"]
    fr = lambda xs, f: f"{sum(map(f, xs))}/{len(xs)}" if xs else "–"
    rows_auc = OE + R
    ispos = np.array([i < len(OE) for i in range(len(rows_auc))])
    for name, (k, f) in dets.items():
        if k and rows_auc:
            s = np.array([S(r, k) for r in rows_auc])
            a = auroc(s[ispos], s[~ispos])
            lo, hi = cluster_ci(rows_auc, lambda idx: auroc(s[idx][ispos[idx]], s[idx][~ispos[idx]]))
            au = f"{a:.2f} ({lo:.2f}–{hi:.2f})"
        else:
            au = "–"
        fl = [r for r in OE if f(r)]
        L.append(f"| {name} | {fr(O, f)} | {fr(G['enriched'], f)} | {fr(R, f)} | {fr(C, f)} | {au} | "
                 f"{fr(fl, lambda r: same(r['stage1']['overshadower'], r['partner']))} |")
    L.append("\nThresholds are fixed in advance (D1 > 0, D3 > log 2, D4 > 0.5, D5 > 0). AUROC pools natural and "
             "enriched overshadowed against right drafts; CIs resample targets.\n")

    # ---- end to end
    edits = []
    for r in rs:
        for k in r.get("stage2", {}):
            if k not in edits and "error" not in r["stage2"][k]:
                edits.append(k)

    def ok(r, edit, gate):
        e = r.get("stage2", {}).get(edit)
        if e is None or "error" in e or not gate(r):
            return bool(r["orig"]["correct"])
        return bool(e["correct"])

    def evaluate(rows_o, rows_r, edit, gate, boot=True):
        nanr = (float("nan"),) * 6
        if not rows_o or not rows_r:
            return nanr
        v = np.array([ok(r, edit, gate) for r in rows_o + rows_r], float)
        isO = np.array([i < len(rows_o) for i in range(len(v))])
        fix, harm = v[isO].mean(), 1 - v[~isO].mean()
        be = harm / (fix + harm) if fix + harm > 0 else float("nan")
        lo = hi = float("nan")
        if boot:
            def stat(idx):
                w, c = v[idx][isO[idx]], v[idx][~isO[idx]]
                return net(w.mean(), 1 - c.mean(), pi) if len(w) and len(c) else float("nan")
            lo, hi = cluster_ci(rows_o + rows_r, stat)
        return fix, harm, net(fix, harm, pi), lo, hi, be

    gates = {"none (always edit)": lambda r: True, "D1 (primary)": dets["D1 provenance LLR (primary)"][1],
             "D2": dets["D2 answer match"][1], "D4": dets["D4 residual axis (self-read)"][1],
             "D5": dets["D5 verbal self-attribution"][1]}
    for title, rows_o in (("natural overshadowed", O), ("natural + enriched overshadowed", OE)):
        L.append(f"## End to end: fixes on {title} (n = {len(rows_o)}), harm on right drafts (n = {len(R)})\n")
        L.append(f"Net per 100 queries at π = {pi:.1%}. 95% CIs resample targets.\n")
        L.append("| gate | edit | fixes | breaks | net per 100 (95% CI) | break-even π |")
        L.append("|---|---|---|---|---|---|")
        for gname, g in gates.items():
            for k in edits:
                if gname not in ("none (always edit)", "D1 (primary)") and not k.startswith("E4'"):
                    continue
                fix, harm, nt, lo, hi, be = evaluate(rows_o, R, k, g)
                star = " **(primary)**" if gname.startswith("D1") and k.startswith("E4' closed") else ""
                L.append(f"| {gname} | {k}{star} | {fix:.0%} | {harm:.1%} | {nt:+.2f} ({lo:+.2f} to {hi:+.2f}) | "
                         f"{be:.1%} |")
        L.append("")

    # ---- dev-tuned thresholds, reported on test
    L.append("## Thresholds tuned on dev, reported on test (secondary)\n")
    grids = {"D1": [-4, -2, -1, 0, 1, 2, 4], "D3": [0.1, 0.3, 0.69, 1, 2, 4],
             "D4": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "D5": [-0.5, -0.25, 0, 0.25, 0.5]}
    dev_o, dev_r = [r for r in OE if r["_split"] == "dev"], [r for r in R if r["_split"] == "dev"]
    tst_o, tst_r = [r for r in OE if r["_split"] == "test"], [r for r in R if r["_split"] == "test"]
    k4s = [k for k in edits if k.startswith("E4")]
    if k4s and dev_o and dev_r and tst_o and tst_r:
        L.append(f"dev: {len(dev_o)} overshadowed (natural + enriched), {len(dev_r)} right; "
                 f"test: {len(tst_o)} overshadowed, {len(tst_r)} right.\n")
        L.append("| detector | edit | threshold (dev) | fixes | breaks | net per 100 (95% CI) |")
        L.append("|---|---|---|---|---|---|")
        for k, grid in grids.items():
            for k4 in k4s:
                gate_t = lambda t, k=k: (lambda r: S(r, k) > t)
                dnet = {t: np.nan_to_num(evaluate(dev_o, dev_r, k4, gate_t(t), boot=False)[2], nan=-1e9)
                        for t in grid}
                best = max(grid, key=lambda t: (dnet[t], -abs(t - TAU[k])))
                fix, harm, nt, lo, hi, be = evaluate(tst_o, tst_r, k4, gate_t(best))
                L.append(f"| {k} | {k4.split(' (')[0].split(',')[0]} | > {best} | {fix:.0%} | {harm:.1%} | "
                         f"{nt:+.2f} ({lo:+.2f} to {hi:+.2f}) |")
        L.append("")
    else:
        L.append("Not enough examples on both splits.\n")

    # ---- where the primary detector is wrong
    L.append("## Examples where the primary detector is wrong\n")
    L.append("| group | subject | other entity | answer | own answer alone | own answer about other | D1 | D4 |")
    L.append("|---|---|---|---|---|---|---|---|")
    f1 = dets["D1 provenance LLR (primary)"][1]
    for r in [r for r in OE if not f1(r)] + [r for r in R + C if f1(r)]:
        s1 = r.get("stage1", {})
        if "per_entity" not in s1:
            L.append(f"| {r['group']} | {P2._esc(r['subj'])} | – | {P2._esc(r['orig']['text'])} | "
                     f"(Stage 1 did not run: {P2._esc(s1.get('error', '?'))}) | | | |")
            continue
        e = s1["overshadower"]
        pe = s1["per_entity"][e]
        L.append(f"| {r['group']} | {P2._esc(r['subj'])} | {P2._esc(e)} | {P2._esc(r['orig']['text'])} | "
                 f"{P2._esc(s1['solo_answer'])} | {P2._esc(pe['answer'])} | {pe['D1']:.2f} | {pe['D4']:.2f} |")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print(f"[report] wrote {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("screen")
    a.add_argument("--pairs", default="data_gng/pairs.jsonl")
    a.add_argument("--pools", default="data_gng/items.jsonl,data_sharp/probe_set.jsonl")
    a.add_argument("--exclude", default="out_selfread/examples.jsonl")
    a.add_argument("--outdir", required=True)
    a.add_argument("--model", default=DEFAULT_MODEL); a.add_argument("--device", default="auto")
    a.add_argument("--n-natural", type=int, default=1500); a.add_argument("--n-right", type=int, default=200)
    a.add_argument("--n-coinc", type=int, default=30); a.add_argument("--n-enrich", type=int, default=40)
    a.add_argument("--max-enrich-screen", type=int, default=400); a.add_argument("--per-rel", type=int, default=6)
    a.add_argument("--seed", type=int, default=0)
    a = sp.add_parser("run")
    a.add_argument("--examples", required=True); a.add_argument("--out", required=True)
    a.add_argument("--model", default=DEFAULT_MODEL); a.add_argument("--device", default="auto")
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    a = sp.add_parser("report")
    a.add_argument("--results", required=True); a.add_argument("--stats", required=True)
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    {"screen": cmd_screen, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
