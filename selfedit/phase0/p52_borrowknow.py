"""Direction 5: does the model know it is borrowing? (PREREG_M3SQ.md, 2026-12-09). Read-only, OLMo-3.1-32B-Instruct.

One forward pass per prompt: the answer prompt (as the drafts) + the greedy vLLM draft, teacher-forced, so the states
are those the model computes while writing the draft. Residuals at layers 0, 4, ..., 64 at four sites:
  qmark (question "?"), last (final prompt token)            = BEFORE answering
  ans_first (first draft token), ans_end (last draft token)  = AFTER answering
plus confidence scalars from the same pass. One bare pass per target (question alone): residual at `last`.

  check  : python p52_borrowknow.py check                         (GPU)  sites, batched = single, argmax = draft
  run    : python p52_borrowknow.py run --set dev|test|h3|bare    (GPU, resumable by chunk)
  report : python p52_borrowknow.py report --mode dev|test|h3      (CPU)  -> stdout (out_borrow/report_{mode}.md)
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

MODEL = "allenai/Olmo-3.1-32B-Instruct"
OUT = "out_borrow"
LAYERS = list(range(0, 65, 4))
SITES = ["qmark", "last", "ans_first", "ans_end"]
BEFORE, AFTER = ["qmark", "last"], ["ans_first", "ans_end"]
CHUNK = 400
BATCH = 16
FILES = {"dev": ("out_eqset/selected.jsonl", "dev"), "test": ("out_eqset/selected.jsonl", "test"),
         "h3": ("out_eqset_h3/selected.jsonl", "hard_test")}
UNL = ("dist", "inq", "neg", "mism")
CONF = ["lp_first", "lp_mean", "ent_first", "margin_first"]
CS = [0.001, 0.01, 0.1, 1.0]


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def items_of(set_):
    f, sp = FILES[set_]
    return [x for x in read_jsonl(f) if x["split"] == sp]


def bare_items():
    seen = {}
    for s in FILES:
        for x in items_of(s):
            seen.setdefault(x["target"], {"qid": "bare:" + x["target"], "target": x["target"], "question": x["question"]})
    return [seen[k] for k in sorted(seen)]


# ---------------------------------------------------------------------------------------------------------- model
class BK:
    def __init__(self):
        import torch
        import p2_selfread as P2
        torch.set_grad_enabled(False)
        self.torch = torch
        self.lm = P2.LM(MODEL, "auto")
        self.pad = self.lm.tok.pad_token_id if self.lm.tok.pad_token_id is not None else min(self.lm.eos)
        self.screen = {}
        for f in ("out_eqset/screen.jsonl", "out_eqset_h3/screen.jsonl"):
            for x in read_jsonl(f):
                self.screen[x["id"]] = x["ans"]

    def encode(self, it):
        """ids of prompt + draft, prompt length, site positions."""
        lm = self.lm
        if it["qid"].startswith("bare:"):
            ids, _ = lm.encode(lm.answer_prompt(it["question"]))
            return ids, len(ids), {"last": len(ids) - 1}, 0, {}
        u = it["user"]
        prompt = lm.answer_prompt(u)
        ids, offs = lm.encode(prompt)
        r0 = prompt.find(u)
        qm = r0 + u.rindex("?")
        hit = [i for i, (a, b) in enumerate(offs) if a <= qm < b]
        d = lm.encode(it["draft"])[0] if it["draft"] else []
        n = len(ids)
        st = {"qmark": hit[-1], "last": n - 1,
              "ans_first": n if d else n - 1, "ans_end": n + len(d) - 1 if d else n - 1}
        ex = {}                                 # exploratory (amendment 1): first tokens of the model's own bare answers
        for k, txt in (("t_bare", it.get("bare")), ("t_part", self.screen.get(it.get("partner_id")))):
            if txt:
                ex[k] = lm.encode(txt)[0][0]
        return ids + d, n, st, len(d), ex

    def batch(self, encs, sites):
        """Right-padded batched forward. Returns states [B, n_sites, nL, d] float16 and per-row confidence dicts."""
        torch, lm = self.torch, self.lm
        seqs = [e[0] for e in encs]
        T = max(len(s) for s in seqs)
        x = torch.full((len(seqs), T), self.pad, dtype=torch.long, device=lm.dev)
        for b, s in enumerate(seqs):
            x[b, :len(s)] = torch.tensor(s, device=lm.dev)
        out = lm.model(input_ids=x, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        H = torch.stack([hs[l] for l in LAYERS], 2)                                   # [B, T, nL, d]
        S = torch.stack([H[b, [e[2][s] for s in sites]] for b, e in enumerate(encs)])  # [B, n_sites, nL, d]
        confs = []
        for b, (ids, n, st, nd, ex) in enumerate(encs):
            lp = out.logits[b, n - 1:n - 1 + max(nd, 1)].float().log_softmax(-1)      # predicts draft tokens
            p0 = lp[0]
            top2 = p0.topk(2).values
            c = {"ent_first": float(-(p0.exp() * p0).sum()), "margin_first": float(top2[0] - top2[1]),
                 "argmax_first": int(p0.argmax())}
            if nd:
                tgt = torch.tensor(ids[n:n + nd], device=lp.device)
                tl = lp.gather(1, tgt[:, None])[:, 0]
                c.update(lp_first=float(tl[0]), lp_mean=float(tl.mean()), first_ok=int(p0.argmax()) == ids[n])
            else:
                c.update(lp_first=float(top2[0]), lp_mean=float(top2[0]), first_ok=None)
            c["lp_bare_tok"] = float(p0[ex["t_bare"]]) if "t_bare" in ex else None
            c["lp_part_tok"] = float(p0[ex["t_part"]]) if "t_part" in ex else None
            confs.append(c)
        return S.to(torch.float16).cpu().numpy(), confs


# ---------------------------------------------------------------------------------------------------------- check
def cmd_check(a):
    R = BK()
    torch = R.torch
    its = items_of("dev")
    picks = [next(x for x in its if x["family"] == f and x["cat"] == c)
             for f, c in (("dist", "overshadowed"), ("inq", "right"), ("neg", "overshadowed"), ("mixed", "mixed right"))]
    ok = True
    encs = [R.encode(x) for x in picks]
    for x, e in zip(picks, encs):
        toks = {k: repr(R.lm.tok.decode([e[0][v]])) for k, v in e[2].items()}
        print(f"[check] {x['qid']} draft {x['draft']!r}: sites {toks}", flush=True)
    X, C = R.batch(encs, SITES)
    for j in range(len(encs)):
        hs = R.lm.model.model(input_ids=torch.tensor([encs[j][0]], device=R.lm.dev), output_hidden_states=True,
                              use_cache=False).hidden_states
        worst = 0.0
        for si, s in enumerate(SITES):
            for li, l in enumerate(LAYERS):
                ref = hs[l][0, encs[j][2][s]].float().cpu().numpy()
                rel = np.linalg.norm(X[j, si, li].astype(np.float32) - ref) / max(np.linalg.norm(ref), 1e-6)
                worst = max(worst, rel)
        ok &= worst < 0.05
        print(f"[check] row {j}: max rel diff batched vs single {worst:.4f}; conf {C[j]}", flush=True)
    b = bare_items()[:4]
    Xb, Cb = R.batch([R.encode(x) for x in b], ["last"])
    print(f"[check] bare shapes {Xb.shape}; conf {Cb[0]}", flush=True)
    print("[check] PASS" if ok else "[check] FAIL", flush=True)


# ---------------------------------------------------------------------------------------------------------- run
def cmd_run(a):
    items = bare_items() if a.set == "bare" else items_of(a.set)
    sites = ["last"] if a.set == "bare" else SITES
    d = f"{OUT}/{a.set}"
    os.makedirs(d, exist_ok=True)
    chunks = [items[i:i + CHUNK] for i in range(0, len(items), CHUNK)]
    print(f"[borrow] {a.set}: {len(items)} prompts, {len(chunks)} chunks", flush=True)
    R, t0 = None, time.time()
    for k, ch in enumerate(chunks):
        stem = f"{d}/c{k:03d}"
        if os.path.exists(f"{stem}.meta.jsonl"):
            continue
        R = R or BK()
        encs = [R.encode(it) for it in ch]
        arr = {s: np.zeros((len(ch), len(LAYERS), R.lm.model.config.hidden_size), np.float16) for s in sites}
        confs = [None] * len(ch)
        order = sorted(range(len(ch)), key=lambda i: len(encs[i][0]))
        for b0 in range(0, len(ch), BATCH):
            idx = order[b0:b0 + BATCH]
            X, C = R.batch([encs[i] for i in idx], sites)
            for j, i in enumerate(idx):
                for si, s in enumerate(sites):
                    arr[s][i] = X[j, si]
                confs[i] = C[j]
        for s in sites:
            np.save(f"{stem}_{s}.npy", arr[s])
        with open(f"{stem}.meta.jsonl.tmp", "w") as f:
            for it, e, c in zip(ch, encs, confs):
                f.write(json.dumps({"qid": it["qid"], "n_tok": len(e[0]), "n_draft": e[3], **c}) + "\n")
        os.replace(f"{stem}.meta.jsonl.tmp", f"{stem}.meta.jsonl")
        print(f"  chunk {k + 1}/{len(chunks)} ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------------------------------------------- report
def load(set_, sites):
    d = f"{OUT}/{set_}"
    its = {x["qid"]: x for x in (bare_items() if set_ == "bare" else items_of(set_))}
    rows, arrs = [], {s: [] for s in sites}
    for mf in sorted(glob.glob(f"{d}/c*.meta.jsonl")):
        stem = mf[:-len(".meta.jsonl")]
        rows += [{**its[m["qid"]], **m} for m in read_jsonl(mf)]
        for s in sites:
            arrs[s].append(np.load(f"{stem}_{s}.npy", mmap_mode="r"))
    return rows, arrs


def feat(arrs, site, li, idx=None):
    X = np.concatenate([a[:, li] for a in arrs[site]], 0)
    return (X if idx is None else X[idx]).astype(np.float32)


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def probe(C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def folds_by(groups, k=5):
    ug = np.unique(groups)
    h = np.array([int(hashlib.md5(str(g).encode()).hexdigest(), 16) % k for g in ug])
    fo = {g: f for g, f in zip(ug, h)}
    f = np.array([fo[g] for g in groups])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]


def oof(X, y, folds, C):
    s = np.full(len(y), np.nan)
    for tr, te in folds:
        s[te] = probe(C).fit(X[tr], y[tr]).decision_function(X[te])
    return s


def boot(fn, groups, n=1000, seed=0):
    """fn(idx) -> value; cluster bootstrap over groups -> (lo, hi)."""
    groups = np.asarray(groups)
    ug = np.unique(groups)
    by = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        ii = np.concatenate([by[g] for g in rng.choice(ug, len(ug))])
        x = fn(ii)
        if x == x:
            v.append(x)
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def conf_X(rows):
    return np.array([[r[k] for k in CONF] for r in rows], np.float32)


def A_mask(rows):
    return np.array([r["family"] in UNL and r["cat"] in ("overshadowed", "right") for r in rows])


def yA(rows):
    return np.array([r["cat"] == "overshadowed" for r in rows], int)


def cmd_report(a):
    P = print
    frz = f"{OUT}/frozen.json"
    if a.mode == "dev":
        return report_dev(P, frz)
    return report_eval(P, frz, a.mode)


def bare_lookup():
    rows, arrs = load("bare", ["last"])
    pos = {r["target"]: i for i, r in enumerate(rows)}
    return rows, arrs, pos


def report_dev(P, frz):
    rows, arrs = load("dev", SITES)
    m = A_mask(rows)
    idx = np.where(m)[0]
    R = [rows[i] for i in idx]
    y, g = yA(R), np.array([r["target"] for r in R])
    folds = folds_by(g)
    P("# Direction 5, does the model know it is borrowing? dev (EQ dev split; OLMo-3.1-32B-Instruct)\n")
    P(f"- contrast A: overshadowed {int(y.sum())} vs right {int(len(y) - y.sum())} (dist, inq, neg, mism); "
      f"{len(np.unique(g))} targets; grouped 5-fold CV by target")
    fo = [r["first_ok"] for r in rows if r["first_ok"] is not None]
    P(f"- teacher-forcing check: HF argmax = vLLM draft's first token on {sum(fo)}/{len(fo)} prompts; "
      f"empty drafts {sum(r['n_draft'] == 0 for r in rows)}")
    P("\n## CV AUROC by site and layer (C = 0.01)\n\n| layer | " + " | ".join(SITES) + " |\n|" + "---|" * (len(SITES) + 1))
    grid = {}
    for li, l in enumerate(LAYERS):
        vals = []
        for s in SITES:
            v = auroc(y, oof(feat(arrs, s, li, idx), y, folds, 0.01))
            grid[(s, li)] = v
            vals.append(f"{v:.3f}")
        P(f"| {l} | " + " | ".join(vals) + " |")
        sys.stdout.flush()
    Cx = conf_X(R)
    conf_oof = oof(Cx, y, folds, 1.0)
    P(f"\n- CONF (4 scalars) CV AUROC {auroc(y, conf_oof):.3f}; single scalars: " +
      ", ".join(f"{k} {auroc(y, -Cx[:, j] if k != 'ent_first' else Cx[:, j]):.3f}" for j, k in enumerate(CONF)))
    P(f"- bare_conf (screen) AUROC {auroc(y, -np.array([r['bare_conf'] for r in R])):.3f}")
    # bare probe
    brows, barrs, bpos = bare_lookup()
    bi = np.array([bpos[r["target"]] for r in R])
    bgrid = {li: auroc(y, oof(feat(barrs, "last", li)[bi], y, folds, 0.01)) for li in range(len(LAYERS))}
    P("- BARE probe CV AUROC by layer: " + ", ".join(f"{LAYERS[li]}: {v:.3f}" for li, v in bgrid.items()))
    fr = {}
    for name, sites in (("BEFORE", BEFORE), ("AFTER", AFTER)):
        best = max(((grid[(s, li)], -li, -SITES.index(s), s, li) for s in sites for li in range(len(LAYERS))))
        s, li = best[3], best[4]
        X = feat(arrs, s, li, idx)
        cv = {C: auroc(y, oof(X, y, folds, C)) for C in CS}
        Cb = max(CS, key=lambda c: (round(cv[c], 4), -abs(np.log10(c) + 2)))
        po = oof(X, y, folds, Cb)
        both = oof(np.c_[Cx, po], y, folds, 1.0)
        # held-out family and relation
        lofo = {}
        for f in UNL:
            te = np.array([r["family"] == f for r in R])
            sc = probe(Cb).fit(X[~te], y[~te]).decision_function(X[te])
            lofo[f] = auroc(y[te], sc)
        rels = sorted({r["rel"] for r in R})
        loro = []
        for rel in rels:
            te = np.array([r["rel"] == rel for r in R])
            if 0 < y[te].sum() < te.sum():
                loro.append(auroc(y[te], probe(Cb).fit(X[~te], y[~te]).decision_function(X[te])))
        tau = float(np.quantile(po[y == 1], 0.05))
        fr[name] = {"site": s, "layer": LAYERS[li], "li": li, "C": Cb, "tau": tau}
        P(f"\n## {name}: site {s}, layer {LAYERS[li]}, C {Cb} (C grid {cv})\n")
        P(f"- CV AUROC {auroc(y, po):.3f}; CONF {auroc(y, conf_oof):.3f}; CONF+P {auroc(y, both):.3f}")
        P(f"- leave one family out: " + ", ".join(f"{f} {v:.3f}" for f, v in lofo.items()))
        P(f"- leave one relation out ({len(loro)} relations): mean {np.mean(loro):.3f}, min {np.min(loro):.3f}")
        P(f"- tau (5th percentile of OOF scores on dev overshadowed): {tau:.3f}")
    bli = max(bgrid, key=lambda k: (round(bgrid[k], 4), -k))
    fr["BARE"] = {"li": bli, "layer": LAYERS[bli], "C": 0.01}
    P(f"\n- BARE frozen: layer {LAYERS[bli]} (CV {bgrid[bli]:.3f}), C 0.01")
    # exploratory behaviour (no GPU): agreement of 8 sampled full answers with the draft
    sys.path.insert(0, "posthoc")
    import guard_eval as GE
    smp = {}
    for f in glob.glob("out_guard/records.jsonl.shard*"):
        for l in open(f):
            r = json.loads(l)
            fl = (r.get("samples") or {}).get("full")
            if fl:
                smp[r["qid"]] = sum(GE.eq(z, r["draft"]) for z in fl) / len(fl)
    ag = np.array([smp.get(r["qid"], np.nan) for r in R])
    ok = ~np.isnan(ag)
    P(f"- exploratory: sample agreement with the draft (8 samples) AUROC {auroc(y[ok], -ag[ok]):.3f} on {ok.sum()} prompts")
    json.dump(fr, open(frz, "w"), indent=1)
    P(f"\nfrozen -> {frz}: {json.dumps(fr)}")


def report_eval(P, frz, mode):
    fr = json.load(open(frz))
    drows, darrs = load("dev", SITES)
    rows, arrs = load(mode, SITES)
    brows, barrs, bpos = bare_lookup()
    dm = A_mask(drows)
    didx = np.where(dm)[0]
    DR = [drows[i] for i in didx]
    yd = yA(DR)
    g = np.array([r["target"] for r in rows])
    P(f"# Direction 5, does the model know it is borrowing? {mode} (scored once; probes frozen on dev)\n")
    fo = [r["first_ok"] for r in rows if r["first_ok"] is not None]
    P(f"- prompts {len(rows)}; teacher-forcing check: argmax = draft first token {sum(fo)}/{len(fo)}")
    m = A_mask(rows)
    y = yA(rows)
    P(f"- contrast A: overshadowed {int(y[m].sum())} vs right {int(m.sum() - y[m].sum())}")
    # frozen fits
    conf = probe(1.0).fit(conf_X(DR), yd)
    cs = conf.decision_function(conf_X(rows))
    bl = fr["BARE"]["li"]
    bare = probe(0.01).fit(feat(barrs, "last", bl)[[bpos[r["target"]] for r in DR]], yd)
    bs = bare.decision_function(feat(barrs, "last", bl)[[bpos[r["target"]] for r in rows]])
    cat = np.array([r["cat"] for r in rows])
    fam = np.array([r["family"] for r in rows])
    ov = m & (y == 1)

    def auc_pair(score, neg):
        ii = np.where(ov | neg)[0]
        yy = ov[ii].astype(int)
        est = auroc(yy, score[ii])
        lo, hi = boot(lambda j: auroc(yy[j], score[ii][j]), g[ii])
        return est, lo, hi

    def diff_A(s1, s2):
        ii = np.where(m)[0]
        yy = y[ii]
        est = auroc(yy, s1[ii]) - auroc(yy, s2[ii])
        lo, hi = boot(lambda j: auroc(yy[j], s1[ii][j]) - auroc(yy[j], s2[ii][j]), g[ii])
        return est, lo, hi

    f3 = lambda t: f"{t[0]:.3f} ({t[1]:.3f} to {t[2]:.3f})"
    right_A = m & (y == 0)
    ctl = {"right (A)": right_A, "other wrong": np.isin(fam, UNL) & (cat == "other wrong"),
           "implied right": (fam == "implied") & (cat == "right"), "stated right": (fam == "stated") & (cat == "right")}
    verdict, scores = {}, {}
    for name in ("BEFORE", "AFTER"):
        c = fr[name]
        Xd = feat(darrs, c["site"], c["li"], didx)
        pr = probe(c["C"]).fit(Xd, yd)
        ps = pr.decision_function(feat(arrs, c["site"], c["li"]))
        scores[name] = ps
        both = probe(1.0).fit(np.c_[conf_X(DR), oof(Xd, yd, folds_by(np.array([r["target"] for r in DR])), c["C"])], yd)
        bth = both.decision_function(np.c_[conf_X(rows), ps])
        aA = auc_pair(ps, right_A)
        dC, dCP, dB = diff_A(ps, cs), diff_A(bth, cs), diff_A(ps, bs)
        sp = {k: auc_pair(ps, v) for k, v in ctl.items() if k != "right (A)"}
        b1 = aA[0] >= 0.80
        b2 = dC[0] >= 0.05 and dC[1] > 0 and dCP[1] > 0
        b3 = dB[0] >= 0.05 and dB[1] > 0
        b4 = sp["other wrong"][0] >= 0.70 and sp["implied right"][0] >= 0.80 and sp["stated right"][0] >= 0.80
        v = ("KNOWS" if b1 and b2 and b3 and b4 else "KNOWS ERROR, NOT BORROWING" if b1 and b2 and b3 else
             "UNCERTAINTY ONLY" if b1 else "DOES NOT KNOW" if aA[0] < 0.65 else "IN BETWEEN")
        verdict[name] = v
        P(f"\n## {name}: site {c['site']}, layer {c['layer']}, C {c['C']} -> **{v}**\n")
        P("| bar | value (95% CI) | met |\n|---|---|---|")
        P(f"| 1 AUROC A (>= 0.80) | {f3(aA)} | {b1} |")
        P(f"| 2 probe - CONF (>= 0.05, lo > 0) | {dC[0]:+.3f} ({dC[1]:+.3f} to {dC[2]:+.3f}) | {b2} |")
        P(f"| 2 CONF+P - CONF (lo > 0) | {dCP[0]:+.3f} ({dCP[1]:+.3f} to {dCP[2]:+.3f}) | |")
        P(f"| 3 probe - BARE (>= 0.05, lo > 0) | {dB[0]:+.3f} ({dB[1]:+.3f} to {dB[2]:+.3f}) | {b3} |")
        for k, t in sp.items():
            P(f"| 4 overshadowed vs {k} (>= {0.70 if k == 'other wrong' else 0.80}) | {f3(t)} | |")
        P(f"| 4 all | | {b4} |")
        mx = fam == "mixed"
        mo = cat[mx] == "mixed overshadowed"
        mr = cat[mx] == "mixed right"
        mi = np.where(mx)[0][mo | mr]
        P(f"\n- mixed (never trained): overshadowed vs right AUROC {auroc((cat[mi] == 'mixed overshadowed').astype(int), ps[mi]):.3f}")
        P(f"- per family A AUROC: " + ", ".join(
            f"{f} {auroc(y[m & (fam == f)], ps[m & (fam == f)]):.3f}" for f in UNL))
    P(f"\n- CONF AUROC A {auroc(y[m], cs[m]):.3f}; BARE (layer {fr['BARE']['layer']}) {auroc(y[m], bs[m]):.3f}")
    o = ("KNOWS BEFORE ANSWERING" if verdict["BEFORE"] == "KNOWS" else
         "KNOWS ONLY AFTER ANSWERING" if verdict["AFTER"] == "KNOWS" else f"BEFORE {verdict['BEFORE']}; AFTER {verdict['AFTER']}")
    P(f"\n**Overall: {o}**")
    # per-layer curves (frozen site, probes fit on dev per layer)
    P("\n## Per-layer AUROC A at the chosen sites (fit on dev, C frozen)\n\n| layer | BEFORE | AFTER |\n|---|---|---|")
    for li, l in enumerate(LAYERS):
        vals = []
        for name in ("BEFORE", "AFTER"):
            c = fr[name]
            p = probe(c["C"]).fit(feat(darrs, c["site"], li, didx), yd).decision_function(feat(arrs, c["site"], li))
            vals.append(f"{auroc(y[m], p[m]):.3f}")
        P(f"| {l} | " + " | ".join(vals) + " |")
        sys.stdout.flush()
    # use: triggered deletion
    sys.path.insert(0, "posthoc")
    import guard_eval as GE
    import ideas4_eval as I4
    import licmask_eval as E
    items_f, split = FILES[mode]
    pg = {}
    pgd = "out_pgate" if mode != "h3" else "out_pgate_h3"
    for f in glob.glob(f"{pgd}/records.jsonl.shard*"):
        for l in open(f):
            x = json.loads(l)
            pg[x["qid"]] = x
    gd = "out_guard" if mode != "h3" else "out_guard_h3"
    gr = [r for r in GE.load(items_f, gd, split) if r["qid"] in pg]
    qi = {r["qid"]: i for i, r in enumerate(rows)}
    gr = [r for r in gr if r["qid"] in qi]
    A = {"draft": lambda r: r["draft"], "P-del": lambda r: pg[r["qid"]]["dec"]["p_del"]}
    for name in ("BEFORE", "AFTER"):
        t, ps = fr[name]["tau"], scores[name]
        A[f"T-del ({name})"] = (lambda t, ps: lambda r: pg[r["qid"]]["dec"]["p_del"] if ps[qi[r["qid"]]] > t else r["draft"])(t, ps)
    M = {k: E.metrics(gr, f) for k, f in A.items()}
    P(f"\n## Use: triggered deletion (P-del only when the borrow score > tau; {len(gr)} prompts)\n")
    P("| row | " + " | ".join(A) + " |\n|" + "---|" * (len(A) + 1))
    for k in M["draft"]:
        P(f"| {k} | " + " | ".join(GE.pct(M[x][k]) for x in A) + " |")
    for name in ("BEFORE", "AFTER"):
        k = f"T-del ({name})"
        r_ = E.rate
        useful = (r_(M[k]["overshadowed fixed (dist+inq)"]) >= 0.95 and r_(M[k]["mixed right broken"]) <= 0.03
                  and M[k]["edited (any prompt)"][0] < M["P-del"]["edited (any prompt)"][0])
        est, lo, hi = I4.boot_diff(gr, A[k], A["P-del"])
        P(f"- {k}: useful trigger **{useful}**; net vs P-del per 100 {est:+.2f} ({lo:+.2f} to {hi:+.2f}); "
          f"verdict {E.verdict1(M[k])}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check")
    b = sp.add_parser("run")
    b.add_argument("--set", required=True, choices=["dev", "test", "h3", "bare"])
    c = sp.add_parser("report")
    c.add_argument("--mode", default="dev", choices=["dev", "test", "h3"])
    a = ap.parse_args()
    {"check": cmd_check, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
