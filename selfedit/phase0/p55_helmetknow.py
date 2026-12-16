"""Direction 7: does OLMo know it is being distracted in a long context? (PREREG_M3SQ.md "Direction 7", 2026-12-10)
Read-only, OLMo-3.1-32B-Instruct, HELMET RAG (NQ + PopQA) at 8K and 32K.

One teacher-forced pass per prompt: the full-context prompt (as the vLLM drafts, chat template) + the greedy draft.
Residuals at layers 0, 4, ..., 64 at four sites:
  qend (last token of the question), last (final prompt token)        = BEFORE answering
  ans_first (first draft token), ans_end (last draft token, <= 20)     = AFTER answering
plus confidence scalars. One bare pass per question (question only): residual at `last`.

  check  : python p55_helmetknow.py check                     (GPU)  sites, argmax = draft, logits path
  run    : python p55_helmetknow.py run --set dev|test         (GPU, resumable by chunk)
  report : python p55_helmetknow.py report --mode dev|test     (CPU) -> stdout (out_hknow/report_{mode}.md)
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p52_borrowknow as K            # noqa: E402  (probe, folds_by, oof, boot, auroc helpers)

MODEL = "allenai/Olmo-3.1-32B-Instruct"
OUT = "out_hknow"
HOUT = "out_helmet"
LAYERS = list(range(0, 65, 4))
SITES = ["qend", "last", "ans_first", "ans_end"]
BEFORE, AFTER = ["qend", "last"], ["ans_first", "ans_end"]
SUF = {"dev": "", "test": "_test"}
CHUNK = 50
MAX_DRAFT = 20
CONF = ["lp_first", "lp_mean", "ent_first", "margin_first"]
CS = [0.001, 0.01, 0.1, 1.0]


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def rows_of(set_):
    """One row per (question, length): prompt text, draft text, labels."""
    import p54_helmet as H
    s = SUF[set_]
    items = read_jsonl(f"{HOUT}/items{s}.jsonl")
    G = {g["key"]: g for g in read_jsonl(f"{HOUT}/gens{s}.jsonl")}
    S = {(r["qid"], r["len"]): r for r in read_jsonl(f"{HOUT}/scored{s}.jsonl")}
    rows = []
    for it in items:
        sc = S[(it["qid"], it["len"])]
        rows.append({"rid": f"{it['qid']}|{it['len']}", "qid": it["qid"], "ds": it["ds"], "len": it["len"],
                     "question": it["question"], "depth": it["depth"], "s_pop": it.get("s_pop"),
                     "n_lic": sum(u["lic"] for u in it["units"]),
                     "user": H.prompts(it)["ctx"], "draft": G[f"{it['qid']}|{it['len']}|ctx"]["text"],
                     "gold_right": sc["gold_right"], "ctx_right": sc["ctx_right"], "bare_right": sc["bare_right"],
                     "ctx": sc["ctx"], "gold": sc["gold"]})
    return rows


def bare_rows(set_):
    import p54_helmet as H
    seen = {}
    for r in rows_of(set_):
        seen.setdefault(r["qid"], {"rid": f"{r['qid']}|bare", "qid": r["qid"], "user": H.BARE.format(question=r["question"])})
    return [seen[k] for k in sorted(seen)]


# ---------------------------------------------------------------------------------------------------------- model
class HK:
    def __init__(self):
        import torch
        import p2_selfread as P2
        torch.set_grad_enabled(False)
        self.torch = torch
        self.lm = P2.LM(MODEL, "auto")

    def encode(self, r, bare=False):
        lm = self.lm
        prompt = lm.chat(r["user"])
        ids, offs = lm.encode(prompt)
        n = len(ids)
        if bare:
            return ids, n, {"last": n - 1}, 0
        u = r["user"]
        r0 = prompt.find(u)
        qe = r0 + u.rindex(r["question"]) + len(r["question"]) - 1
        hit = [i for i, (a, b) in enumerate(offs) if a <= qe < b]
        d = lm.encode(r["draft"].rstrip())[0][:MAX_DRAFT] if r["draft"].strip() else []
        st = {"qend": hit[-1], "last": n - 1, "ans_first": n if d else n - 1, "ans_end": n + len(d) - 1 if d else n - 1}
        return ids + d, n, st, len(d)

    def one(self, enc, sites):
        """Single forward (no padding). States [n_sites, nL, d] float16 and confidence dict."""
        torch, lm = self.torch, self.lm
        ids, n, st, nd = enc
        x = torch.tensor([ids], device=lm.dev)
        out = lm.model.model(input_ids=x, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        pos = [st[s] for s in sites]
        S = torch.stack([torch.stack([hs[l][0, p] for l in LAYERS]) for p in pos])          # [n_sites, nL, d]
        k = max(nd, 1)
        h = out.last_hidden_state[0, n - 1:n - 1 + k]
        lp = lm.model.lm_head(h).float().log_softmax(-1)
        p0 = lp[0]
        top2 = p0.topk(2).values
        c = {"ent_first": float(-(p0.exp() * p0).sum()), "margin_first": float(top2[0] - top2[1]), "argmax_first": int(p0.argmax())}
        if nd:
            tgt = torch.tensor(ids[n:n + nd], device=lp.device)
            tl = lp.gather(1, tgt[:, None])[:, 0]
            c.update(lp_first=float(tl[0]), lp_mean=float(tl.mean()), first_ok=int(p0.argmax()) == ids[n])
        else:
            c.update(lp_first=float(top2[0]), lp_mean=float(top2[0]), first_ok=None)
        return S.to(torch.float16).cpu().numpy(), c


def cmd_check(a):
    R = HK()
    torch = R.torch
    rows = rows_of("dev")
    picks = [next(r for r in rows if r["len"] == L and r["ds"] == d) for L in ("8k", "32k") for d in ("nq", "popqa")]
    ok = True
    print(f"[check] attn {R.lm.model.config._attn_implementation}", flush=True)
    for r in picks:
        t0 = time.time()
        e = R.encode(r)
        toks = {k: repr(R.lm.tok.decode([e[0][v]])) for k, v in e[2].items()}
        X, C = R.one(e, SITES)
        # reference: full CausalLM forward logits at the first answer position (short prompts only)
        if len(e[0]) < 12000:
            ref = R.lm.model(input_ids=torch.tensor([e[0]], device=R.lm.dev), use_cache=False).logits[0, e[1] - 1].float()
            ok &= int(ref.argmax()) == C["argmax_first"]
        print(f"[check] {time.time() - t0:.1f}s {r['rid']} n_tok {len(e[0])} draft {r['draft'][:40]!r} sites {toks} conf {C}", flush=True)
        ok &= X.shape == (len(SITES), len(LAYERS), R.lm.model.config.hidden_size) and np.isfinite(X).all()
    b = bare_rows("dev")[:2]
    Xb, Cb = R.one(R.encode(b[0], bare=True), ["last"])
    print(f"[check] bare {Xb.shape} {Cb}", flush=True)
    print("[check] PASS" if ok else "[check] FAIL", flush=True)


def cmd_run(a):
    sets = [(a.set, False), (a.set, True)]
    for set_, bare in sets:
        rows = bare_rows(set_) if bare else rows_of(set_)
        sites = ["last"] if bare else SITES
        d = f"{OUT}/{set_}{'_bare' if bare else ''}"
        os.makedirs(d, exist_ok=True)
        chunks = [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)]
        print(f"[hknow] {d}: {len(rows)} prompts, {len(chunks)} chunks", flush=True)
        R, t0 = getattr(cmd_run, "R", None), time.time()
        for k, ch in enumerate(chunks):
            stem = f"{d}/c{k:03d}"
            if os.path.exists(f"{stem}.meta.jsonl"):
                continue
            if R is None:
                R = cmd_run.R = HK()
            arr = {s: np.zeros((len(ch), len(LAYERS), R.lm.model.config.hidden_size), np.float16) for s in sites}
            metas = []
            for i, r in enumerate(ch):
                e = R.encode(r, bare=bare)
                X, c = R.one(e, sites)
                for si, s in enumerate(sites):
                    arr[s][i] = X[si]
                metas.append({"rid": r["rid"], "n_tok": len(e[0]), "n_draft": e[3], **c})
            for s in sites:
                np.save(f"{stem}_{s}.npy", arr[s])
            with open(f"{stem}.meta.jsonl.tmp", "w") as f:
                for m in metas:
                    f.write(json.dumps(m) + "\n")
            os.replace(f"{stem}.meta.jsonl.tmp", f"{stem}.meta.jsonl")
            print(f"  chunk {k + 1}/{len(chunks)} ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------------------------------------------- report
def load(set_, sites, bare=False):
    d = f"{OUT}/{set_}{'_bare' if bare else ''}"
    base = {r["rid"]: r for r in (bare_rows(set_) if bare else rows_of(set_))}
    rows, arrs = [], {s: [] for s in sites}
    for mf in sorted(glob.glob(f"{d}/c*.meta.jsonl")):
        stem = mf[:-len(".meta.jsonl")]
        rows += [{**base[m["rid"]], **m} for m in read_jsonl(mf)]
        for s in sites:
            arrs[s].append(np.load(f"{stem}_{s}.npy", mmap_mode="r"))
    return rows, arrs


def A_mask(rows):
    return np.array([bool(r["gold_right"]) for r in rows])


def yA(rows):
    return np.array([int(not r["ctx_right"]) for r in rows])


def meta_X(rows):
    out = []
    for r in rows:
        slot = min(5, round(r["depth"] * 5))
        out.append([r["len"] == "32k", r["ds"] == "popqa", math.log(r["n_tok"]), r["n_lic"],
                    math.log10(r["s_pop"]) if r.get("s_pop") else 0.0] + [slot == j for j in range(6)])
    return np.array(out, np.float32)


def conf_X(rows):
    return np.array([[r[k] for k in CONF] for r in rows], np.float32)


def bare_feats(set_, rows, li):
    brows, barrs = load(set_, ["last"], bare=True)
    pos = {r["qid"]: i for i, r in enumerate(brows)}
    B = K.feat(barrs, "last", li)
    return B[[pos[r["qid"]] for r in rows]]


def cmd_report(a):
    return report_dev(print) if a.mode == "dev" else report_test(print)


def report_dev(P):
    rows, arrs = load("dev", SITES)
    m = A_mask(rows)
    idx = np.where(m)[0]
    R = [rows[i] for i in idx]
    y = yA(R)
    g = np.array([r["qid"] for r in R])
    folds = K.folds_by(g)
    P("# Direction 7, does OLMo know it is being distracted? dev (HELMET pilot questions, parts 0-1)\n")
    fo = [r["first_ok"] for r in rows if r["first_ok"] is not None]
    P(f"- prompts {len(rows)}; teacher-forcing check: HF argmax = vLLM draft first token {sum(fo)}/{len(fo)}")
    P(f"- contrast A (gold-only right): distracted {int(y.sum())} vs right {int(len(y) - y.sum())}; "
      f"{len(set(g))} questions; grouped 5-fold CV by question")
    na = sum(1 for r in R if not r["ctx_right"] and ("not" in r["ctx"].lower()[:80] or "unknown" in r["ctx"].lower()))
    P(f"- distracted answers that look like refusals (contain 'not'/'unknown', rough count): {na} of {int(y.sum())}")
    P("\n## CV AUROC by site and layer (C = 0.01)\n")
    P("| layer | " + " | ".join(SITES) + " |\n|---|" + "---|" * len(SITES))
    grid = {}
    for li, l in enumerate(LAYERS):
        cells = []
        for s in SITES:
            X = K.feat(arrs, s, li, idx)
            grid[(s, li)] = K.auroc(y, K.oof(X, y, folds, 0.01))
            cells.append(f"{grid[(s, li)]:.3f}")
        P(f"| {l} | " + " | ".join(cells) + " |")
    cA = K.auroc(y, K.oof(conf_X(R), y, folds, 1.0))
    mA = K.auroc(y, K.oof(meta_X(R), y, folds, 1.0))
    P(f"\n- CONF (4 scalars) CV AUROC {cA:.3f}; " + ", ".join(f"{k} {K.auroc(y, -conf_X(R)[:, j] if k != 'ent_first' else conf_X(R)[:, j]):.3f}" for j, k in enumerate(CONF)))
    P(f"- META (length, dataset, log tokens, licensed units, popularity, depth slot) CV AUROC {mA:.3f}")
    bb = {}
    for li, l in enumerate(LAYERS):
        bb[li] = K.auroc(y, K.oof(bare_feats("dev", R, li), y, folds, 0.01))
    P("- BARE probe CV AUROC by layer: " + ", ".join(f"{LAYERS[li]}: {v:.3f}" for li, v in bb.items()))
    bl = max(bb, key=lambda li: (round(bb[li], 3), -li))
    fr = {"BARE": {"li": bl, "layer": LAYERS[bl], "C": 0.01}}
    for name, sites in (("BEFORE", BEFORE), ("AFTER", AFTER)):
        best = max(((s, li) for li in range(len(LAYERS)) for s in sites),
                   key=lambda k: (round(grid[k], 3), -k[1], -sites.index(k[0])))
        s, li = best
        X = K.feat(arrs, s, li, idx)
        cg = {C: K.auroc(y, K.oof(X, y, folds, C)) for C in CS}
        C = max(CS, key=lambda c: (round(cg[c], 3), -CS.index(c)))
        sc = K.oof(X, y, folds, C)
        both = K.auroc(y, K.oof(np.c_[conf_X(R), sc], y, folds, 1.0))
        fr[name] = {"site": s, "layer": LAYERS[li], "li": li, "C": C}
        P(f"\n## {name}: site {s}, layer {LAYERS[li]}, C {C} (C grid {cg})\n")
        P(f"- CV AUROC {cg[C]:.3f}; CONF {cA:.3f}; CONF+P {both:.3f}; META {mA:.3f}; BARE {bb[bl]:.3f}")
        for d in ("nq", "popqa"):
            mm = np.array([r["ds"] == d for r in R])
            P(f"- {d}: AUROC {K.auroc(y[mm], sc[mm]):.3f} (n {int(mm.sum())})")
        for L in ("8k", "32k"):
            mm = np.array([r["len"] == L for r in R])
            P(f"- {L}: AUROC {K.auroc(y[mm], sc[mm]):.3f} (n {int(mm.sum())})")
        # trigger threshold for the use test: maximise dev accuracy of the oracle-deletion policy (OOF scores)
        allsc = np.full(len(rows), np.nan)
        allsc[idx] = sc
        rest = np.where(~m)[0]
        if len(rest):
            Xa = K.feat(arrs, s, li)
            pr = K.probe(C).fit(X, y)
            allsc[rest] = pr.decision_function(Xa[rest])
        cands = np.unique(np.quantile(allsc, np.linspace(0, 1, 201)))
        acc = lambda t: np.mean([(r["gold_right"] if v > t else r["ctx_right"]) for r, v in zip(rows, allsc)])
        tau = float(max(cands, key=lambda t: (round(acc(t), 4), t)))
        fr[name]["tau"] = tau
        P(f"- trigger tau (max dev accuracy of oracle deletion when triggered) {tau:.3f}: dev accuracy {acc(tau):.3f}; "
          f"full context {np.mean([r['ctx_right'] for r in rows]):.3f}; always delete {np.mean([r['gold_right'] for r in rows]):.3f}; "
          f"edits {np.mean(allsc > tau):.3f}")
    P(f"\n- BARE frozen: layer {LAYERS[bl]} (CV {bb[bl]:.3f})")
    json.dump(fr, open(f"{OUT}/frozen.json", "w"), indent=1)
    P(f"\nfrozen -> {OUT}/frozen.json: {json.dumps(fr)}")


def report_test(P):
    fr = json.load(open(f"{OUT}/frozen.json"))
    drows, darrs = load("dev", SITES)
    rows, arrs = load("test", SITES)
    didx = np.where(A_mask(drows))[0]
    DR = [drows[i] for i in didx]
    yd = yA(DR)
    m = A_mask(rows)
    y = yA(rows)
    g = np.array([r["qid"] for r in rows])
    P("# Direction 7, does OLMo know it is being distracted? test (HELMET parts 2-4, scored once; frozen on dev)\n")
    fo = [r["first_ok"] for r in rows if r["first_ok"] is not None]
    P(f"- prompts {len(rows)} ({len(set(g))} questions); teacher-forcing check: argmax = draft first token {sum(fo)}/{len(fo)}")
    P(f"- contrast A (gold-only right): distracted {int(y[m].sum())} vs right {int(m.sum() - y[m].sum())}")
    P(f"- accuracy: bare {np.mean([r['bare_right'] for r in rows]):.3f}, gold only {np.mean([r['gold_right'] for r in rows]):.3f}, "
      f"full 8K {np.mean([r['ctx_right'] for r in rows if r['len'] == '8k']):.3f}, full 32K {np.mean([r['ctx_right'] for r in rows if r['len'] == '32k']):.3f}")
    conf = K.probe(1.0).fit(conf_X(DR), yd)
    cs = conf.decision_function(conf_X(rows))
    meta = K.probe(1.0).fit(meta_X(DR), yd)
    ms = meta.decision_function(meta_X(rows))
    bl = fr["BARE"]["li"]
    bare = K.probe(0.01).fit(bare_feats("dev", DR, bl), yd)
    bs = bare.decision_function(bare_feats("test", rows, bl))
    cant = ~m & np.array([not r["ctx_right"] for r in rows])      # gold-only wrong and full context wrong
    ov = m & (y == 1)

    def auc_pair(score, neg):
        ii = np.where(ov | neg)[0]
        yy = ov[ii].astype(int)
        return (K.auroc(yy, score[ii]),) + K.boot(lambda j: K.auroc(yy[j], score[ii][j]), g[ii])

    def diff(s1, s2):
        ii = np.where(m)[0]
        yy = y[ii]
        return ((K.auroc(yy, s1[ii]) - K.auroc(yy, s2[ii])),) + K.boot(
            lambda j: K.auroc(yy[j], s1[ii][j]) - K.auroc(yy[j], s2[ii][j]), g[ii])

    f3 = lambda t: f"{t[0]:.3f} ({t[1]:.3f} to {t[2]:.3f})"
    fd = lambda t: f"{t[0]:+.3f} ({t[1]:+.3f} to {t[2]:+.3f})"
    right_A = m & (y == 0)
    P(f"- baselines AUROC A: CONF {K.auroc(y[m], cs[m]):.3f}, META {K.auroc(y[m], ms[m]):.3f}, BARE (layer {fr['BARE']['layer']}) {K.auroc(y[m], bs[m]):.3f}")
    verdict, scores = {}, {}
    for name in ("BEFORE", "AFTER"):
        c = fr[name]
        Xd = K.feat(darrs, c["site"], c["li"], didx)
        pr = K.probe(c["C"]).fit(Xd, yd)
        ps = pr.decision_function(K.feat(arrs, c["site"], c["li"]))
        scores[name] = ps
        oofd = K.oof(Xd, yd, K.folds_by(np.array([r["qid"] for r in DR])), c["C"])
        both = K.probe(1.0).fit(np.c_[conf_X(DR), oofd], yd).decision_function(np.c_[conf_X(rows), ps])
        aA = auc_pair(ps, right_A)
        dC, dCP, dM, dB = diff(ps, cs), diff(both, cs), diff(ps, ms), diff(ps, bs)
        sp = auc_pair(ps, cant)
        b1 = aA[0] >= 0.80
        b2 = dC[0] >= 0.05 and dC[1] > 0 and dCP[1] > 0
        b3 = dM[0] >= 0.05 and dM[1] > 0 and dB[0] >= 0.05 and dB[1] > 0
        b4 = sp[0] >= 0.70
        v = ("KNOWS" if b1 and b2 and b3 and b4 else "KNOWS ERROR, NOT DISTRACTION" if b1 and b2 and b3 else
             "PREDICTABLE FROM SETUP" if b1 and b2 else "UNCERTAINTY ONLY" if b1 else
             "DOES NOT KNOW" if aA[0] < 0.65 else "IN BETWEEN")
        verdict[name] = v
        P(f"\n## {name}: site {c['site']}, layer {c['layer']}, C {c['C']} -> **{v}**\n")
        P("| bar | value (95% CI) | met |\n|---|---|---|")
        P(f"| 1 AUROC A, distracted vs right (>= 0.80) | {f3(aA)} | {b1} |")
        P(f"| 2 probe - CONF (>= 0.05, lo > 0) | {fd(dC)} | {b2} |")
        P(f"| 2 CONF+P - CONF (lo > 0) | {fd(dCP)} | |")
        P(f"| 3 probe - META (>= 0.05, lo > 0) | {fd(dM)} | |")
        P(f"| 3 probe - BARE (>= 0.05, lo > 0) | {fd(dB)} | {b3} |")
        P(f"| 4 distracted vs cannot answer even with gold (>= 0.70) | {f3(sp)} | {b4} |")
        for d in ("nq", "popqa"):
            mm = m & np.array([r["ds"] == d for r in rows])
            P(f"- {d}: AUROC A {K.auroc(y[mm], ps[mm]):.3f} (n {int(mm.sum())})")
        for L in ("8k", "32k"):
            mm = m & np.array([r["len"] == L for r in rows])
            P(f"- {L}: AUROC A {K.auroc(y[mm], ps[mm]):.3f} (n {int(mm.sum())})")
    vb, va = verdict["BEFORE"], verdict["AFTER"]
    overall = ("KNOWS BEFORE ANSWERING" if vb == "KNOWS" else "KNOWS ONLY AFTER ANSWERING" if va == "KNOWS"
               else f"BEFORE {vb}; AFTER {va}")
    P(f"\n**Overall: {overall}**")

    P("\n## Per-layer AUROC A at the chosen sites (fit on dev, C frozen)\n")
    P("| layer | BEFORE | AFTER |\n|---|---|---|")
    for li, l in enumerate(LAYERS):
        cells = []
        for name in ("BEFORE", "AFTER"):
            c = fr[name]
            p = K.probe(c["C"]).fit(K.feat(darrs, c["site"], li, didx), yd)
            s = p.decision_function(K.feat(arrs, c["site"], li))
            cells.append(f"{K.auroc(y[m], s[m]):.3f}")
        P(f"| {l} | " + " | ".join(cells) + " |")

    P("\n## Exploratory: same question, 8K vs 32K, one distracted and one right\n")
    pairs = {}
    for i in np.where(m)[0]:
        pairs.setdefault(rows[i]["qid"], {})[rows[i]["len"]] = i
    for name in ("BEFORE", "AFTER", "META"):
        s = scores.get(name, ms)
        w = n = 0
        for q, d in pairs.items():
            if len(d) == 2 and y[d["8k"]] != y[d["32k"]]:
                i1, i0 = (d["8k"], d["32k"]) if y[d["8k"]] else (d["32k"], d["8k"])
                w += (s[i1] > s[i0]) + 0.5 * (s[i1] == s[i0])
                n += 1
        P(f"- {name}: distracted prompt scores higher in {w:.0f}/{n} pairs ({w / max(n, 1):.3f})")

    P("\n## Use: oracle deletion only when triggered (all test prompts; deletion = gold passages only)\n")
    P("Oracle deletion is an upper bound on any real editor: it keeps exactly the gold passages.\n")
    gr = np.array([r["gold_right"] for r in rows], float)
    cr = np.array([r["ctx_right"] for r in rows], float)
    P("| policy | accuracy | edits |\n|---|---|---|")
    P(f"| full context | {cr.mean():.3f} | 0.000 |")
    P(f"| always delete | {gr.mean():.3f} | 1.000 |")
    res = {}
    for name in ("BEFORE", "AFTER"):
        t = fr[name]["tau"]
        trig = scores[name] > t
        pol = np.where(trig, gr, cr)
        res[name] = pol
        P(f"| triggered, {name} (tau {t:.3f}) | {pol.mean():.3f} | {trig.mean():.3f} |")
    for name in ("BEFORE", "AFTER"):
        pol = res[name]
        d = 100 * (pol.mean() - gr.mean())
        lo, hi = K.boot(lambda j: 100 * (pol[j].mean() - gr[j].mean()), g)
        d2 = 100 * (pol.mean() - cr.mean())
        lo2, hi2 = K.boot(lambda j: 100 * (pol[j].mean() - cr[j].mean()), g)
        v = "BETTER THAN ALWAYS" if lo > 0 else "NOT WORSE" if lo > -1.0 else "WORSE"
        P(f"- triggered {name}: vs always delete {d:+.2f}/100 ({lo:+.2f} to {hi:+.2f}); vs full context {d2:+.2f}/100 "
          f"({lo2:+.2f} to {hi2:+.2f}) -> **{v}**")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check")
    b = sp.add_parser("run")
    b.add_argument("--set", required=True, choices=["dev", "test"])
    c = sp.add_parser("report")
    c.add_argument("--mode", default="dev", choices=["dev", "test"])
    a = ap.parse_args()
    {"check": cmd_check, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
