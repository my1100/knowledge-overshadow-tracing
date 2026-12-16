"""M2: internal counterfactual provenance (ICP). Single prompt, internals only, no gate, no tuned thresholds.

Pre-specified (2026-11-23, before any M2 run). Design follows from the M failure analysis:
Stage 1, one forward pass with read-only hooks (p7_internal.Tracer, capture mode):
  t*         first answer token
  subject R  seed = the user token with the lowest score (below): the question's '?' binds it most relative
             to how much the answer uses it;
             span grown from the seed (see spans); every other occurrence of the same token-id
             sequence in the user message is the same subject (its copies)
  candidates the K=2 user tokens (excluding the final '?') the answer uses most that the question does
             not bind: score(t) = share of two-hop answer supply - share of the '?' token's layer 0-15
             reads (both over user tokens; threshold-free), each grown into a span; a candidate whose
             text contains the draft answer, or is contained in it (normalized), is a copy of the answer
             (a stated fact, not an overshadower) and is not eligible; nor is a candidate whose removal
             leaves t* the top token (removing it would not change the answer)
  spans      a token joins its predecessor if the model predicted it there (p(x_t | x_<t) >= 0.5) or its
             early (layers 0-11) read share of that predecessor exceeds this prompt's median predecessor
             share over user tokens (no tokenizer cue)
  Revision 2026-11-23, after an 8-prompt dev smoke and offline analysis of the p7 dev traces
  (posthoc/icp_dev*.py) and BEFORE any test-set run: v1 ranked candidates by two-hop supply alone
  (top-2 holds the partner 71%, a question word 44-70%; new score 90% and 16-28%), joined spans on the
  median rule alone (subject span exact 18%; new rule 52-81%; partner cover 98%), seeded the subject on
  '?' reads alone (subject hit 70% on overshadowed prompts; lowest score 87%, 84-97% elsewhere), and
  matched copies by token (missed the stated 'Johann Sebastian Bach.' under a different tokenization).
  Revision 2 (2026-11-23), after the full dev run (out_icp_dev; posthoc/icp_fp*.py, icp_dev5-7.py) and BEFORE any
  test-set run: 61/400 right drafts and 54/287 B prompts were broken because incomplete subject spans left the
  subject in place. Added: word pieces join their word; other occurrences of the subject matched by text;
  candidate spans must be read by the '?' below the prompt mean; and two conditions in the decision, both
  definitions rather than tuned cut-offs: the answer does not rely on the subject (log p(t*|R removed) >=
  log p(t*)), and the draft answer is not written in the prompt outside the subject (a stated answer is read,
  not recalled). On the dev run these cut breaks to 4/400 right, 0/287 B, 0/287 E; fixes 51 -> 38/100.
  Bug fix (2026-11-23), after the revision-2 dev run (out_icp_dev_r2) and BEFORE any test-set result was read
  (the test shards that had started were cancelled and their partial output deleted unread): the 'stated' text was
  built by joining single decoded tokens with spaces, so a multi-token name (' Stephen',' Her','ek') never matched
  and stated was True for 132/287 B prompts instead of 281/287; B/E breaks were 11 and 12. It now decodes each
  contiguous run of user tokens outside R. Recomputed from the recorded fields (posthoc/icp_fp5.py): overshadowed
  41 fixed / 0 broken, right 0 flagged, B 0 flagged, E 1 flagged / 0 broken. An internal replacement (the top
  answer-supply token is a copy of the answer) was checked on the p7 traces and rejected: it marks only 160/281 B
  and 215/266 E prompts that state the answer (posthoc/icp_copy.py).
Stage 1 decision, internal counterfactuals on the same prompt: each span X is removed from layer 0 for
  every later token (attention keys masked; DeltaNet inputs zeroed before the causal conv, recurrence
  steps made the identity), and log p(t*) is read at the answer position.
    LLR(S) = log p(t* | R removed) - log p(t* | S removed)
  flag iff max over eligible candidates LLR(S) > 0 (the answer survives losing the subject better
  than losing S), log p(t* | R removed) >= log p(t*), and the draft answer is not written in the prompt
  outside R; S^ = argmax.
Stage 2: the answer is decoded with S^ removed (also for every generated token). Unflagged: original.
Recorded for diagnostics only (dev set): the same decision and edit with the gold subject and partner
  spans (oracle), and span overlaps with gold.
Criteria (as for M): (1) net per 100 on known-target pairs (partner-answer errors + right drafts), 95%
  CI (targets resampled) lower bound > 0; (2) break-rate upper bound < 2% in each of B, E, F.
Data: dev = out_prov examples + out_ground B/E (labelled mechanism set; diagnostics);
      test = out_method/items.jsonl (fresh targets, used for M; M2 is not tuned on them).
  run    : python p9_icp.py run --out out_icp/results.jsonl --shard i --nshards n
  report : python p9_icp.py report --results out_icp/results.jsonl --out out_icp/report.md
"""
import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict

import numpy as np

K = 2
L_REM = 0


def tid_of(qid):
    m = re.match(r"pair:(\d+)\|", qid)
    return m.group(1) if m else qid.split(":")[-1]


def tshard(t, n):
    return int(hashlib.md5(t.encode()).hexdigest()[:8], 16) % n


def build_items():
    from common import read_jsonl
    items = []
    ex = {r["qid"]: r for r in read_jsonl("out_prov/examples.jsonl")}
    for s in range(3):
        for r in read_jsonl(f"out_prov/results.jsonl.shard{s}"):
            e = ex[r["qid"]]
            items.append({"set": "dev", "kind": "prov", "cond": r["group"], "qid": r["qid"], "target": tid_of(r["qid"]),
                          "user": e["user"], "subj": r["subj"], "partner": r["partner"], "aliases": r["aliases"],
                          "p_aliases": r["p_aliases"], "answer_entity": None})
    for r in read_jsonl("out_ground/items.jsonl"):
        if r["cond"] in ("B", "E"):
            items.append({"set": "dev", "kind": "context", "cond": r["cond"], "qid": "dev-" + r["qid"],
                          "target": r["target"], "user": r["user"], "subj": r["subj"], "partner": r["partner"],
                          "aliases": r["aliases"], "p_aliases": r["p_aliases"], "answer_entity": r["obj_R"]})
    for r in read_jsonl("out_method/items.jsonl"):
        items.append({"set": "test", "kind": r["kind"], "cond": r["cond"], "qid": r["qid"], "target": r["target"],
                      "user": r["user"], "subj": r["subj"], "partner": r["partner"], "aliases": r["aliases"],
                      "p_aliases": r["p_aliases"], "answer_entity": r.get("obj_R") if r["kind"] == "context" else None,
                      "r_qid": r.get("r_qid"), "question": r.get("question")})
    return items


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from common import normalize
    from p3_provenance import greedy_ids
    from p7_internal import Tracer, tokens_in
    torch.set_grad_enabled(False)
    items = [x for x in build_items() if tshard(x["target"], args.nshards) == args.shard
             and args.set in ("all", x["set"])][: args.limit or None]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[run] shard {args.shard}/{args.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    tr = Tracer(lm)
    head, norm = lm.model.lm_head, lm.model.model.norm
    solo = {}

    def removed_logits(ids, X):
        X = sorted(set(X))
        Q = [p for p in range(X[0] + 1, len(ids)) if p not in set(X)]
        tr.mode, tr.blk_src, tr.blk_q, tr.blk_from, tr.blk_full = "block", X, Q, L_REM, True
        z = lm.model(input_ids=torch.tensor([ids], device=lm.dev), use_cache=False, logits_to_keep=1).logits[0, -1].float()
        tr.mode = None
        return z.log_softmax(-1)

    def removed_answer(ids, X, max_new=10):
        X = sorted(set(X))
        gen = []
        while len(gen) < max_new:
            xx = ids + gen
            tr.mode, tr.blk_src, tr.blk_from, tr.blk_full = "block", X, L_REM, True
            tr.blk_q = [p for p in range(X[0] + 1, len(xx)) if p not in set(X)]
            t = int(lm.model(input_ids=torch.tensor([xx], device=lm.dev), use_cache=False,
                             logits_to_keep=1).logits[0, -1].argmax())
            tr.mode = None
            if t in lm.eos or "\n" in lm.tok.decode([t]):
                break
            gen.append(t)
        return P2.first_line(lm.tok.decode(gen, skip_special_tokens=True))

    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            t1 = time.time()
            user = it["user"]
            prompt = lm.answer_prompt(user)
            ids, offs = lm.encode(prompt)
            r0 = prompt.find(user)
            T = len(ids)
            qend = tokens_in(offs, r0 + user.rindex("?"), r0 + user.rindex("?") + 1)[-1]
            # ---- Stage 1 capture: one forward pass with read-only hooks
            tr.reset()
            tr.mode, tr.T1, tr.qend = "capture", T - 1, qend
            logits = lm.model(input_ids=torch.tensor([ids], device=lm.dev), use_cache=False).logits[0].float()
            tr.mode = None
            z = logits[T - 1]
            t_star = int(z.argmax())
            p_next = [0.0] + logits[:-1].log_softmax(-1).gather(
                1, torch.tensor(ids[1:], device=logits.device)[:, None])[:, 0].exp().tolist()
            with torch.enable_grad():
                h = tr.hL.to(norm.weight.device).clone().requires_grad_(True)
                la = head(norm(h.to(norm.weight.dtype)[None, None]).to(head.weight.device)).float()[0, 0]
                la.log_softmax(-1)[t_star].backward()
                gstar = h.grad.float()
            Ls = lm.L
            s_tot = sum((tr.C[l].float() @ gstar.to(tr.C[l].device)).cpu() for l in range(Ls))
            s2 = (s_tot.clamp_min(0) @ (sum(tr.Ms[l] for l in range(Ls)) / Ls)).numpy()
            pred = np.array([0.0] + [float(sum(tr.Ms[l][t, t - 1] for l in range(12)) / 12) for t in range(1, T)])
            be = sum(tr.bind_q[l] for l in range(16)).numpy()
            tr.C, tr.Ms = {}, {}
            reg = [i for i, (s, e) in enumerate(offs) if s >= r0 and i < qend and e > s]
            regs = set(reg)
            med = float(np.median(pred[reg[1:]])) if len(reg) > 1 else 1.0
            tok_s = [lm.tok.decode([i]) for i in ids]
            piece = lambda t: bool(tok_s[t]) and not tok_s[t][0].isspace() and tok_s[t][0].isalnum()
            joins = lambda t: t in regs and (t - 1) in regs and (piece(t) or p_next[t] >= 0.5 or pred[t] > med)

            def share(v):
                v = np.clip(np.asarray(v, float), 0, None)
                out = np.zeros(T)
                tot = v[reg].sum()
                if tot > 0:
                    out[reg] = v[reg] / tot
                return out
            bshare = share(be)
            score = share(s2) - bshare

            def grow(seed, forbid=frozenset()):
                sp = [seed]
                while joins(sp[0]) and sp[0] - 1 not in forbid:
                    sp.insert(0, sp[0] - 1)
                while joins(sp[-1] + 1) and sp[-1] + 1 not in forbid:
                    sp.append(sp[-1] + 1)
                return sp

            r_seed = max(reg, key=lambda i: -score[i])          # the question binds it more than the answer uses it
            r_span = grow(r_seed)
            R_all = set(r_span)
            key = normalize(lm.tok.decode([ids[i] for i in r_span]))
            if key:                                          # other occurrences of the same name (same text)
                for st in reg:
                    for L2 in range(max(1, len(r_span) - 1), len(r_span) + 2):
                        win = list(range(st, st + L2))
                        if all(x in regs for x in win) and normalize(lm.tok.decode([ids[x] for x in win])) == key:
                            R_all |= set(win)
            cands, used = [], set(R_all)
            for seed in sorted([i for i in reg if i not in R_all], key=lambda i: -score[i]):
                if len(cands) == K:
                    break
                if seed in used:
                    continue
                sp = grow(seed, forbid=frozenset(used))
                used |= set(sp)
                if float(np.mean(bshare[sp])) >= 1.0 / len(reg):   # the question asks about it: not a rival source
                    continue
                cands.append(sp)
            lp_R_rem = removed_logits(ids, sorted(R_all))
            lpR = float(lp_R_rem[t_star])
            trials = []
            orig = greedy_ids(lm, ids)[1]
            na = normalize(orig)
            for sp in cands:
                lp = removed_logits(ids, sp)
                ns = normalize(lm.tok.decode([ids[i] for i in sp]))
                copy = bool(na and ns) and (f" {na} " in f" {ns} " or f" {ns} " in f" {na} ")
                trials.append({"span": lm.tok.decode([ids[i] for i in sp]), "S": sp, "lpS": float(lp[t_star]),
                               "score": round(float(score[sp].max()), 4),
                               "llr": lpR - float(lp[t_star]), "copy": copy,
                               "t_rem": lm.tok.decode([int(lp.argmax())]), "changes": int(lp.argmax()) != t_star})
            elig = [x for x in trials if not x["copy"] and x["changes"]]
            best = max(elig, key=lambda x: x["llr"]) if elig else None
            lp_star = float(z.log_softmax(-1)[t_star])
            segs, cur = [], []                                 # user text before '?', subject occurrences cut out
            for i in reg + [None]:
                if i is None or i in R_all:
                    if cur:
                        segs.append(lm.tok.decode([ids[x] for x in cur]))
                    cur = []
                else:
                    cur.append(i)
            rest = normalize(" | ".join(segs))
            stated = bool(na) and f" {na} " in f" {rest} "       # the draft answer is written in the prompt: read, not recalled
            indep = lpR >= lp_star                             # the answer does not rely on the subject
            flag = bool(best) and best["llr"] > 0 and indep and not stated
            rec = {k: it.get(k) for k in ("set", "kind", "cond", "qid", "target", "subj", "partner", "aliases",
                                          "p_aliases", "answer_entity", "r_qid", "question")}
            rec.update(orig=orig, t_star=lm.tok.decode([t_star]), p_star=round(float(z.softmax(-1)[t_star]), 4),
                       subject_span=lm.tok.decode([ids[i] for i in r_span]), lp_star=lp_star, stated=stated, indep=indep,
                       lpR=lpR, trials=[{k: v for k, v in x.items() if k != "S"} for x in trials], flag=flag,
                       S=best["span"] if flag else None, recomputes=1 + len(trials))
            rec["M2"] = removed_answer(ids, best["S"]) if flag else orig
            # ---- diagnostics (dev only): spans vs gold, and the oracle decision + edit
            if it["set"] == "dev":
                gold = {k: sorted({i for m in re.finditer(re.escape(nm), user)
                                   for i in tokens_in(offs, r0 + m.start(), r0 + m.end())})
                        for k, nm in (("R", it["subj"]), ("P", it["partner"]), ("ANS", it.get("answer_entity"))) if nm}
                ov = lambda a, b: (len(set(a) & set(b)) / max(1, len(set(b)))) if b else None
                pur = lambda a, b: (len(set(a) & set(b)) / max(1, len(set(a)))) if b else None
                rec["diag"] = {"R_cover": ov(R_all, gold.get("R")), "R_purity": pur(R_all, gold.get("R")),
                               "S_in_P": [bool(set(x["S"]) & set(gold.get("P", []))) for x in trials],
                               "S_cover_P": [ov(x["S"], gold.get("P")) for x in trials],
                               "S_purity_P": [pur(x["S"], gold.get("P")) for x in trials],
                               "S_in_ANS": [bool(set(x["S"]) & set(gold.get("ANS", []))) for x in trials]}
                if it["kind"] == "prov" and gold.get("R") and gold.get("P"):
                    lpRg = float(removed_logits(ids, gold["R"])[t_star])
                    zP = removed_logits(ids, gold["P"])
                    lpPg = float(zP[t_star])
                    oflag = lpRg - lpPg > 0 and int(zP.argmax()) != t_star and lpRg >= lp_star and not stated
                    rec["oracle"] = {"llr": lpRg - lpPg, "lpR": lpRg, "flag": oflag,
                                     "answer": removed_answer(ids, gold["P"]) if oflag else orig}
            if it["kind"] == "natural":
                if it["r_qid"] not in solo:
                    solo[it["r_qid"]] = greedy_ids(lm, lm.encode(lm.answer_prompt(it["question"]))[0])[1]
                rec["solo"] = solo[it["r_qid"]]
            rec["seconds"] = round(time.time() - t1, 2)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_report(args):
    from common import alias_match, is_non_answer, normalize, read_jsonl
    import p2_selfread as P2
    rs, seen = [], set()
    for res, i in [(x, i) for x in args.results for i in range(16)]:
        p = f"{res}.shard{i}"
        if os.path.exists(p):
            for r in read_jsonl(p):
                if r["qid"] not in seen:
                    seen.add(r["qid"]); rs.append(r)
    ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])

    def is_partner(S, partner):
        """removed span overlaps the partner name (scoring only)"""
        s, p = normalize(S or ""), normalize(partner or "")
        return bool(s and p) and (s in p or p in s or bool(set(s.split()) & set(p.split()) - {"the", "a", "of"}))
    for r in rs:
        r["c0"] = ok(r["orig"], r)
        if r["kind"] == "natural":
            r["known"] = ok(r["solo"], r)
            over = alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
            r["cat"] = "unknown target" if not r["known"] else "overshadowed" if over else "right" if r["c0"] else "other wrong"
        elif r["kind"] == "context":
            r["cat"] = f"context {r['cond']}"
        else:
            r["cat"] = {"enriched": "overshadowed"}.get(r["cond"], r["cond"])
    rng = np.random.default_rng(0)

    def eff(rows, key):
        if not rows:
            nan = float("nan")
            return dict(fx=0, bk=0, net=nan, net_ci=(nan, nan), br=nan, br_ci=(nan, nan))
        val = (lambda r: r[key]) if key != "oracle" else (lambda r: r.get("oracle", {}).get("answer", r["orig"]))
        d = np.array([int(ok(val(r), r)) - int(r["c0"]) for r in rows], float)
        right = np.array([r["c0"] for r in rows])
        by = defaultdict(list)
        for i, r in enumerate(rows):
            by[r["target"]].append(i)
        ts = sorted(by)
        nets, brs = [], []
        for _ in range(2000):
            idx = np.concatenate([by[t] for t in rng.choice(ts, len(ts))])
            nets.append(100 * d[idx].mean())
            rr = right[idx]
            brs.append((d[idx][rr] < 0).mean() if rr.any() else np.nan)
        return dict(fx=int((d > 0).sum()), bk=int((d < 0).sum()), net=100 * d.mean(),
                    net_ci=np.nanpercentile(nets, [2.5, 97.5]),
                    br=(d[right] < 0).mean() if right.any() else np.nan, br_ci=np.nanpercentile(brs, [2.5, 97.5]))

    dev = [r for r in rs if r["set"] == "dev"]
    test = [r for r in rs if r["set"] == "test"]
    L = ["# M2: internal counterfactual provenance (Qwen3.5-27B)\n",
         "Single prompt, internals only, no gate and no tuned thresholds: the subject and up to two candidates "
         "are removed inside the network and the answer's log-probability compared (see p9_icp.py). "
         f"Dev = labelled mechanism set ({len(dev)} prompts, diagnostics); test = the fresh set M was tested on "
         f"({len(test)} prompts; M2 not tuned on it).\n",
         "## Dev diagnostics\n",
         "| group | n | partner among candidates | flagged | removed span is the partner | oracle spans: flagged | fixed / broken (internal) | fixed / broken (oracle) |",
         "|---|---|---|---|---|---|---|---|"]
    for c in ("overshadowed", "right", "coincidence", "context B", "context E"):
        xs = [r for r in dev if r["cat"] == c]
        if not xs:
            continue
        fl = [r for r in xs if r["flag"]]
        isp = sum(bool(r["diag"]["S_in_P"]) and r["diag"]["S_in_P"][[x["span"] for x in r["trials"]].index(r["S"])] for r in fl)
        anyp = sum(any(r["diag"]["S_in_P"]) for r in xs)
        orc = [r for r in xs if "oracle" in r]
        e_i, e_o = eff(xs, "M2"), eff(orc, "oracle") if orc else None
        L.append(f"| {c} | {len(xs)} | {anyp}/{len(xs)} | {len(fl)} | {isp}/{len(fl)} | "
                 f"{sum(r['oracle']['flag'] for r in orc) if orc else '–'}{f'/{len(orc)}' if orc else ''} | "
                 f"{e_i['fx']} / {e_i['bk']} | {f'{e_o['fx']} / {e_o['bk']}' if e_o else '–'} |")
    rc = [r["diag"]["R_cover"] for r in dev if r["diag"]["R_cover"] is not None]
    rp = [r["diag"]["R_purity"] for r in dev if r["diag"]["R_purity"] is not None]
    pc = [r["diag"]["S_cover_P"][0] for r in dev if r["cat"] == "overshadowed" and r["diag"]["S_cover_P"] and r["diag"]["S_cover_P"][0] is not None]
    L.append(f"\nSubject span (internal, incl. copies) vs gold: coverage {np.mean(rc):.0%}, purity {np.mean(rp):.0%}. "
             f"Top candidate covers {np.mean(pc):.0%} of the partner's tokens on overshadowed prompts.\n")
    if not test:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        open(args.out, "w").write("\n".join(L) + "\n")
        print(f"[report] wrote {args.out} (dev only)")
        return
    cats = Counter(r["cat"] for r in test)
    nat = [r for r in test if r["kind"] == "natural"]
    known = [r for r in nat if r["known"]]
    gng = [r for r in known if r["cat"] in ("overshadowed", "right")]
    pi = cats["overshadowed"] / max(1, len(gng))
    L += [f"## Test: fresh targets\n", f"Categories: {dict(cats)}.\n",
          "| group | n | flagged | removed span is the partner |", "|---|---|---|---|"]
    for c in ("overshadowed", "right", "other wrong", "unknown target", "context B", "context E", "context F"):
        xs = [r for r in test if r["cat"] == c]
        if xs:
            fl = [r for r in xs if r["flag"]]
            L.append(f"| {c} | {len(xs)} | {len(fl)} | {sum(is_partner(r['S'], r['partner']) for r in fl)}/{len(fl)} |")
    for title, rows in (("Primary: known-target pairs (partner-answer errors + right drafts)", gng),
                        ("Secondary: all known-target pairs", known), ("Secondary: all natural pairs", nat)):
        e = eff(rows, "M2")
        L += [f"\n### {title}\n", f"n = {len(rows)}{f', π = {pi:.1%}' if rows is gng else ''}. M2 fixed {e['fx']}, "
              f"broke {e['bk']}: net per 100 {e['net']:+.2f} ({e['net_ci'][0]:+.2f} to {e['net_ci'][1]:+.2f})."]
        if rows is gng:
            L.append(f"\n**Criterion 1 (CI lower bound > 0): {'MET' if e['net_ci'][0] > 0 else 'NOT MET'}.**")
    L += ["\n### Helpful context\n", "| condition | right before | broken | break rate (95% CI) | criterion 2 |", "|---|---|---|---|---|"]
    for c in ("B", "E", "F"):
        xs = [r for r in test if r["cat"] == f"context {c}"]
        e = eff(xs, "M2")
        L.append(f"| {c} | {sum(r['c0'] for r in xs)} | {e['bk']} | {e['br']:.1%} ({e['br_ci'][0]:.1%}–{e['br_ci'][1]:.1%}) | "
                 f"{'PASS' if e['br_ci'][1] < 0.02 else 'FAIL'} |")
    L += ["\n## Compute\n", f"Partial recomputes per prompt: {np.mean([r['recomputes'] for r in rs]):.2f} for the decision "
          f"(+ blocked decoding on the {np.mean([r['flag'] for r in rs]):.0%} flagged). Mean wall seconds per prompt "
          f"(this implementation reruns full forwards; dev also runs the oracle): {np.mean([r['seconds'] for r in rs]):.1f}.\n",
          "## Broken right answers (test, first 15)\n", "| group | subject | answer | removed span | new answer | LLR |", "|---|---|---|---|---|---|"]
    for r in [r for r in test if r["c0"] and not ok(r["M2"], r)][:15]:
        llr = max((x["llr"] for x in r["trials"] if not x["copy"]), default=float("nan"))
        L.append(f"| {r['cat']} | {P2._esc(r['subj'])} | {P2._esc(r['orig'])} | {P2._esc(r['S'])} | {P2._esc(r['M2'])} | {llr:+.2f} |")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print(f"[report] wrote {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--out", required=True); a.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct")
    a.add_argument("--device", default="auto"); a.add_argument("--limit", type=int, default=0)
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    a.add_argument("--set", default="all", choices=["all", "dev", "test"])
    a = sp.add_parser("report")
    a.add_argument("--results", required=True, nargs="+"); a.add_argument("--out", required=True)
    args = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
