#!/usr/bin/env python
"""
Phase 0 analysis: calibration, detection, localization, recovery, headroom.

Per prompt unit u (a word) and tracked token v:
    delta_{u,s}(v) = logp(v | kappa=s on u) - logp(v)
    D_u(v)         = (delta_{u,3}(v) - delta_{u,0.3}(v)) / 2     attention-dependence
For the draft d and its runner-up k2 (both read off the model's own
distribution; no gold):
    sup_u = D_u(d) - D_u(k2)      > 0: attending more to u raises the draft's
                                  log-odds (draft-supporter, "overshadower" if
                                  the draft is wrong); < 0: draft-suppressor.
Item-level, label-free:
    conf, margin, entropy                       confidence baselines
    S_frag  = largest drop of the draft's margin under any single-unit edit
    S_comp  = max over the top-10 alternatives k of
              max_u [D_u(d)-D_u(k)] + max_u [D_u(k)-D_u(d)]   (tug of war)
    n_sig   = units whose |sup_u| beats the null (empirical p, BH q=0.1)
Gold and partner tokens are used ONLY to score outcomes.

Two passes:
  python p0_analyze.py --probe data/probe.jsonl --pairs data/pairs_ans.jsonl --out out
      -> writes out/edits.jsonl (rule / random control / oracle verification)
  python p0_probe.py edit --probe data/probe.jsonl --edits out/edits.jsonl --out out/edits_res.jsonl
  python p0_analyze.py ... (again) -> adds edit outcomes to out/report.md
"""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import read_jsonl, write_jsonl

Q_FDR = 0.10
DAMP, AMP = 0.3, 3.0   # selected scale pair; set from --pair in main()
PAIRS = {"strong": (0.3, 3.0), "mild": (0.7, 1.43)}
HALLUC = {"induced": True, "natural_wrong": True, "paired_correct": False, "natural_correct": False}
CONF_FEATS = ["conf", "margin", "entropy"]
PROBE_FEATS = ["S_frag", "S_comp", "n_sig", "max_sup", "min_sup"]


# ------------------------------------------------------------ per item stats
def pair_rows(r):
    """row indices (into r['rows']) of the selected (damp, amp) scale pair, per unit"""
    S = len(r["scales"])
    lo, hi = r["scales"].index(DAMP), r["scales"].index(AMP)
    U = len(r["units"])
    return np.array([[u * S + lo, u * S + hi] for u in range(U)])


def item_stats(r):
    tr = r["tracked"]
    idx = {t: i for i, t in enumerate(tr)}
    base = np.array(r["base"])
    pr = pair_rows(r)
    rows = np.array(r["rows"])[pr.ravel()]
    U = len(r["units"])
    delta = (rows - base).reshape(U, 2, -1)
    D = (delta[:, 1] - delta[:, 0]) / 2
    d = r["d"]
    di = idx[d]
    alts = [idx[t] for t in r["top"] if t != d][:10]
    k2 = alts[0]
    sup = D[:, di] - D[:, k2]
    tugs = [(D[:, di] - D[:, k]).max() + (D[:, k] - D[:, di]).max() for k in alts]
    kstar = tr[alts[int(np.argmax(tugs))]]
    t2i = np.array(r["row_top2_ids"])[pr.ravel()]
    t2l = np.array(r["row_top2_lp"])[pr.ravel()]
    best_other = np.where(t2i[:, 0] != d, t2l[:, 0], t2l[:, 1])
    m_rows = rows[:, di] - best_other
    m_base = base[di] - base[k2]
    osr = (delta[:, 0, di] < 0) & (delta[:, 1, di] > 0)   # tracer's classify_token, w.r.t. draft
    ose = (delta[:, 0, di] > 0) & (delta[:, 1, di] < 0)
    return {
        "sup": sup, "D_d": D[:, di], "kstar": kstar, "k2": tr[k2],
        "conf": float(np.exp(base[di])), "margin": float(m_base), "entropy": r["entropy"],
        "S_frag": float(m_base - m_rows.min()), "S_comp": float(max(tugs)),
        "flip": bool((t2i[:, 0] != d).any()),
        "n_signrule": int(osr.sum() + ose.sum()), "U": U,
        "roles": [u["role"] for u in r["units"]],
    }


def bh(p, q):
    p = np.asarray(p)
    n = len(p)
    if n == 0:
        return np.zeros(0, bool)
    o = np.argsort(p)
    thr = q * np.arange(1, n + 1) / n
    ok = p[o] <= thr
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
    sig = np.zeros(n, bool)
    sig[o[:k]] = True
    return sig


def emp_p(x, null_abs):
    """two-sided empirical p of |x| against the sorted null |sup| sample"""
    n = len(null_abs)
    ge = n - np.searchsorted(null_abs, np.abs(x), side="left")
    return (1 + ge) / (1 + n)


class Calibrator:
    """Empirical null of |sup| from filler units, in draft-confidence tertiles
    (pooled when there are too few null units for three bins)."""

    def __init__(self, fill, min_per_bin=60):
        sup = [np.abs(r["_s"]["sup"]) for r in fill]
        conf = np.array([r["_s"]["conf"] for r in fill])
        allv = np.concatenate(sup) if sup else np.zeros(1)
        self.n = len(allv)
        if self.n >= 3 * min_per_bin and len(fill) >= 9:
            self.edges = list(np.quantile(conf, [1 / 3, 2 / 3]))
        else:
            self.edges = []
        self.bins = []
        for b in range(len(self.edges) + 1):
            vals = [s for s, c in zip(sup, conf) if self._bin(c) == b]
            self.bins.append(np.sort(np.concatenate(vals)) if vals else np.sort(allv))

    def _bin(self, c):
        return int(np.searchsorted(self.edges, c, side="right"))

    def p(self, sup, conf):
        return emp_p(sup, self.bins[self._bin(conf)])


# ----------------------------------------------------------------- helpers
def auroc(y, s, n_boot=1000, seed=0):
    y, s = np.asarray(y), np.asarray(s)
    if len(set(y)) < 2:
        return float("nan"), (float("nan"), float("nan"))
    a = roc_auc_score(y, s)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            bs.append(roc_auc_score(y[i], s[i]))
    return float(a), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def oof_probs(X, y, reps=20):
    """out-of-fold logistic predictions, averaged over repeated 5-fold CV"""
    P = np.zeros(len(y))
    n_splits = min(5, int(min(np.bincount(y))))
    if n_splits < 2:
        return np.full(len(y), np.nan)
    for rep in range(reps):
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=rep).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
            m.fit(X[tr], y[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
        P += p / reps
    return P


def delta_auc_ci(y, a, b, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            out.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    return float(np.mean(out)), (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))


def _h(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--pairs", required=True, help="answered paired queries, for natural prevalence")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pi-partner", action="store_true", help="prevalence = partner-answer rate")
    ap.add_argument("--pair", choices=list(PAIRS), default="strong",
                    help="kappa pair used for every statistic and edit")
    args = ap.parse_args()
    global DAMP, AMP
    DAMP, AMP = PAIRS[args.pair]
    os.makedirs(args.out, exist_ok=True)
    recs = read_jsonl(args.probe)
    L = []

    # ---- calibration: filler null (irrelevant words inside real prompts),
    # stratified by draft confidence; garbage prompts only for the sign-rule stat
    garbage = [r for r in recs if r["group"] in ("null_random", "null_shuffled")]
    fill = [r for r in recs if r["group"] == "null_filler"]
    reals = [r for r in recs if r["kind"] != "null"]
    for r in recs:
        r["_s"] = item_stats(r)
    cal = Calibrator(fill)
    half = Calibrator(fill[0::2])
    fp_units = [bh(half.p(r["_s"]["sup"], r["_s"]["conf"]), Q_FDR).sum() for r in fill[1::2]]
    sign_frac_g = np.mean([r["_s"]["n_signrule"] / r["_s"]["U"] for r in garbage]) if garbage else float("nan")
    sign_frac_f = np.mean([r["_s"]["n_signrule"] / r["_s"]["U"] for r in fill]) if fill else float("nan")
    sign_frac_real = np.mean([r["_s"]["n_signrule"] / r["_s"]["U"] for r in reals])
    for r in reals:
        s = r["_s"]
        s["sig"] = bh(cal.p(s["sup"], s["conf"]), Q_FDR)
        s["n_sig"] = int(s["sig"].sum())
        s["max_sup"] = float(s["sup"].max())
        s["min_sup"] = float(s["sup"].min())
    L.append(f"# Phase 0 report: label-free attention-scaling probe (PopQA), kappa pair {args.pair} = ({DAMP}, {AMP})\n")
    L.append("## 1. Noise floor and calibration\n")
    L.append(f"- tracer sign rule (classify_token, w.r.t. the draft) labels as overshadower/overshadowee: "
             f"{sign_frac_g:.0%} of units in garbage prompts, {sign_frac_f:.0%} of irrelevant filler words, "
             f"{sign_frac_real:.0%} of units in real prompts")
    L.append(f"- filler null: {len(fill)} prompts, {cal.n} filler units; |sup| 95th pct by confidence tertile "
             f"(edges {', '.join(f'{e:.2f}' for e in cal.edges)}): "
             + ", ".join(f"{np.percentile(b, 95):.3f}" for b in cal.bins) + " nats")
    L.append(f"- calibrated rule (empirical filler null + BH q={Q_FDR}), split-half check: "
             f"{np.mean(fp_units):.2f} significant filler units per held-out null prompt "
             f"({np.mean(np.array(fp_units) > 0):.0%} of null prompts with any)")
    real_sig = np.mean([r["_s"]["n_sig"] for r in reals]) if reals else float("nan")
    L.append(f"- real prompts: {real_sig:.2f} significant units per prompt on average "
             f"(of {np.mean([r['_s']['U'] for r in reals]):.1f} units)\n")

    # ---- valid labeled items (regenerated unpadded draft must agree with the group)
    items = []
    dropped = Counter()
    for r in reals:
        g = r["group"]
        if g not in HALLUC:
            continue
        if r["draft_non_answer"] or r["draft_correct"] is None:
            dropped[g + ":non_answer"] += 1
            continue
        if bool(r["draft_correct"]) == HALLUC[g]:
            dropped[g + ":label_flip"] += 1
            continue
        items.append(r)
    L.append(f"Valid items: {Counter(r['group'] for r in items)}; dropped: {dict(dropped)}\n")

    # ---- 2. detection
    L.append("## 2. Detection: does the probe separate wrong from right drafts?\n")
    L.append("AUROC (higher score = predicted wrong; direction fixed in advance), 95% bootstrap CI.\n")
    direction = {"conf": -1, "margin": -1, "entropy": 1, "S_frag": 1, "S_comp": 1, "n_sig": 1,
                 "max_sup": 1, "min_sup": -1, "flip": 1, "n_signrule": 1}
    det = {}
    for setname, groups in [("paired (induced vs paired_correct)", ("induced", "paired_correct")),
                            ("natural solo (wrong vs correct)", ("natural_wrong", "natural_correct"))]:
        sub = [r for r in items if r["group"] in groups]
        y = np.array([int(HALLUC[r["group"]]) for r in sub])
        if len(set(y)) < 2:
            L.append(f"**{setname}**: not enough items\n")
            continue
        L.append(f"**{setname}**: n={len(y)} (wrong={y.sum()})\n")
        L.append("| feature | AUROC | 95% CI |\n|---|---|---|")
        for f, sgn in direction.items():
            a, ci = auroc(y, sgn * np.array([float(r["_s"][f]) for r in sub]))
            L.append(f"| {f} | {a:.3f} | {ci[0]:.3f}–{ci[1]:.3f} |")
        Xc = np.array([[r["_s"][f] for f in CONF_FEATS] for r in sub])
        Xp = np.array([[r["_s"][f] for f in CONF_FEATS + PROBE_FEATS] for r in sub])
        pc, pp = oof_probs(Xc, y), oof_probs(Xp, y)
        Xo = np.array([[r["_s"][f] for f in PROBE_FEATS] for r in sub])
        po = oof_probs(Xo, y)
        ac, _ = auroc(y, pc)
        ap_, _ = auroc(y, pp)
        ao, _ = auroc(y, po)
        dm, dci = delta_auc_ci(y, pc, pp)
        L.append(f"\nCross-validated logistic models: confidence-only {ac:.3f}, probe-only {ao:.3f}, "
                 f"confidence+probe {ap_:.3f}; gain from adding probe = {dm:+.3f} (95% CI {dci[0]:+.3f} to {dci[1]:+.3f})\n")
        for r, a_, b_ in zip(sub, pc, pp):
            r["_gate_conf"], r["_gate_probe"] = float(a_), float(b_)
        det[setname] = {"n": int(len(y)), "auc_conf": ac, "auc_probe_only": ao, "auc_conf_probe": ap_,
                        "delta": dm, "delta_ci": dci}

    # ---- 3. localization (paired: partner span is the planted overshadower)
    L.append("## 3. Localization: does the top draft-supporter sit on the partner name?\n")
    L.append("| group | n | top unit in P | chance (P share of units) | top unit in R | mean sup: P / R / other | draft = partner's answer |")
    L.append("|---|---|---|---|---|---|---|")
    loc = {}
    for g in ("induced", "paired_correct"):
        sub = [r for r in items if r["group"] == g]
        if not sub:
            continue
        top_role = [r["_s"]["roles"][int(np.argmax(r["_s"]["sup"]))] for r in sub]
        chance = np.mean([r["_s"]["roles"].count("P") / r["_s"]["U"] for r in sub])
        by_role = defaultdict(list)
        for r in sub:
            for role, v in zip(r["_s"]["roles"], r["_s"]["sup"]):
                by_role[role if role in ("P", "R") else "other"].append(v)
        pr = np.mean([bool(r["draft_is_partner"]) for r in sub])
        inP, inR = np.mean([t == "P" for t in top_role]), np.mean([t == "R" for t in top_role])
        L.append(f"| {g} | {len(sub)} | {inP:.0%} | {chance:.0%} | {inR:.0%} | "
                 f"{np.mean(by_role['P']):+.3f} / {np.mean(by_role['R']):+.3f} / {np.mean(by_role['other']):+.3f} | {pr:.0%} |")
        loc[g] = {"top_in_P": float(inP), "chance": float(chance), "top_in_R": float(inR)}
    L.append("")

    # ---- 4. recovery
    L.append("## 4. Recovery: is the gold answer among the probe's flagged alternatives? (first token)\n")
    L.append("| group | n | gold in base top-10 | gold = base runner-up | gold = probe's top competitor (S_comp) |")
    L.append("|---|---|---|---|---|")
    for g in ("induced", "natural_wrong"):
        sub = [r for r in items if r["group"] == g]
        if not sub:
            continue
        g10 = np.mean([bool(set(r["gold_tok"]) & set([t for t in r["top"] if t != r["d"]][:10])) for r in sub])
        gr = np.mean([r["_s"]["k2"] in r["gold_tok"] for r in sub])
        gk = np.mean([r["_s"]["kstar"] in r["gold_tok"] for r in sub])
        L.append(f"| {g} | {len(sub)} | {g10:.0%} | {gr:.0%} | {gk:.0%} |")
    L.append("")

    # ---- 5. headroom: oracle + label-free rule (edits run by p0_probe.py edit)
    edits = []
    for r in items:
        s = r["_s"]
        q = r["qid"]
        units = r["units"]
        # oracle: first single-unit row whose redistributed argmax is a gold first token
        if HALLUC[r["group"]]:
            ra = r["row_redis_arg"]
            hit = next(((u, si) for u, rr in enumerate(pair_rows(r)) for si, row in enumerate(rr)
                        if ra[row] in r["gold_tok"]), None)
            if hit:
                u, si = hit
                edits.append({"qid": q, "edit": "oracle", "kappas": {p: [DAMP, AMP][si] for p in units[u]["positions"]}})
        # label-free rule: damp the strongest significant supporter, amplify the strongest significant suppressor
        kap = {}
        n_d = n_a = 0
        if s["sig"].any():
            sup = np.where(s["sig"], s["sup"], 0.0)
            if sup.max() > 0:
                kap.update({p: DAMP for p in units[int(np.argmax(sup))]["positions"]}); n_d = 1
            if sup.min() < 0:
                kap.update({p: AMP for p in units[int(np.argmin(sup))]["positions"]}); n_a = 1
        if kap:
            edits.append({"qid": q, "edit": "rule", "kappas": kap})
            rng = np.random.default_rng(_h(q))
            chosen = ({int(np.argmax(sup))} if n_d else set()) | ({int(np.argmin(sup))} if n_a else set())
            pool = [i for i in range(len(units)) if i not in chosen]
            pick = rng.choice(pool, size=min(len(pool), n_d + n_a), replace=False) if pool else []
            rk = {}
            for j, ui in enumerate(pick):
                rk.update({p: (DAMP if j < n_d else AMP) for p in units[int(ui)]["positions"]})
            edits.append({"qid": q, "edit": "random", "kappas": rk})
        # uncalibrated variant: always edit the top supporter / suppressor regardless of the null
        kap2 = {p: DAMP for p in units[int(np.argmax(s["sup"]))]["positions"]}
        kap2.update({p: AMP for p in units[int(np.argmin(s["sup"]))]["positions"]})
        edits.append({"qid": q, "edit": "rule_uncal", "kappas": kap2})
    write_jsonl(os.path.join(args.out, "edits.jsonl"), edits)

    pairs = read_jsonl(args.pairs)
    from common import is_non_answer
    if args.pi_partner:   # sharp testbed: the error class is "gave the partner's answer"
        pi = np.mean([bool(p.get("is_partner_answer")) and not p["correct"] for p in pairs])
    else:
        pi = np.mean([(not p["correct"]) and not is_non_answer(p["answer"]) for p in pairs])
    L.append("## 5. Headroom: edits at the commit token (contrastive redistribution, α=1, τ=0.2)\n")
    L.append(f"Natural prevalence of substantive wrong answers among paired queries: π = {pi:.1%}\n")
    res_path = os.path.join(args.out, "edits_res.jsonl")
    summary = {}
    if os.path.exists(res_path):
        res = {(e["qid"], e["edit"]): e for e in read_jsonl(res_path)}
        L.append("Outcome if the edit is applied to every item (no gate). An item with no rule edit keeps its draft.\n")
        L.append("| edit | group | n | edit run | answer changed | fixed (wrong→right) | broken (right→wrong) |")
        L.append("|---|---|---|---|---|---|---|")
        for ed in ("oracle", "rule", "random", "rule_uncal"):
            for g in ("induced", "paired_correct", "natural_wrong", "natural_correct"):
                sub = [r for r in items if r["group"] == g]
                if not sub or (ed == "oracle" and not HALLUC[g]):
                    continue
                ran = [res.get((r["qid"], ed)) for r in sub]
                n_run = sum(x is not None for x in ran)
                ch = sum(bool(x and x["changed"]) for x in ran)
                fix = sum(bool(x and x["correct"]) for x in ran) if HALLUC[g] else 0
                brk = sum(bool(x and x["changed"] and not x["correct"]) for x in ran) if not HALLUC[g] else 0
                L.append(f"| {ed} | {g} | {len(sub)} | {n_run} | {ch} | {fix} ({fix/len(sub):.0%}) | {brk} ({brk/len(sub):.0%}) |")
                summary[(ed, g)] = {"n": len(sub), "fix": fix, "broken": brk}
        # gating curves on the paired set at natural prevalence
        L.append("\n**Gated rule on paired queries, net accuracy change per 100 queries at prevalence π.** "
                 "Gate = cross-validated P(wrong); edit only above threshold.\n")
        L.append("| gate | threshold | edited (wrong / right) | fix rate | harm rate | net per 100 |")
        L.append("|---|---|---|---|---|---|")
        hal = [r for r in items if r["group"] == "induced"]
        cor = [r for r in items if r["group"] == "paired_correct"]

        def outcome(r, ed="rule"):
            x = res.get((r["qid"], ed))
            if x is None:
                return 0
            if HALLUC[r["group"]]:
                return int(bool(x["correct"]))
            return -int(bool(x["changed"] and not x["correct"]))

        if hal and cor and "_gate_probe" in hal[0]:
            fix_or = np.mean([outcome(r) for r in hal])
            L.append(f"| oracle gate (edit only wrong drafts) | – | {len(hal)} / 0 | {fix_or:.0%} | 0% | {100*pi*fix_or:+.2f} |")
            harm_all = -np.mean([outcome(r) for r in cor])
            L.append(f"| no gate | – | {len(hal)} / {len(cor)} | {fix_or:.0%} | {abs(harm_all):.0%} | {100*(pi*fix_or-(1-pi)*harm_all):+.2f} |")
            best = {}
            for gname in ("_gate_conf", "_gate_probe"):
                allv = np.array([r[gname] for r in hal + cor])
                rows_ = []
                for t in np.unique(np.quantile(allv, np.linspace(0, 0.95, 20))):
                    fr = np.mean([outcome(r) if r[gname] >= t else 0 for r in hal])
                    hr = -np.mean([outcome(r) if r[gname] >= t else 0 for r in cor])
                    eh = sum(r[gname] >= t for r in hal); ec = sum(r[gname] >= t for r in cor)
                    net = 100 * (pi * fr - (1 - pi) * hr)
                    rows_.append((net, t, eh, ec, fr, hr))
                b = max(rows_)
                best[gname] = b
                label = "confidence gate" if gname == "_gate_conf" else "confidence+probe gate"
                L.append(f"| {label} (best threshold, in-sample) | {b[1]:.2f} | {b[2]} / {b[3]} | {b[4]:.0%} | {abs(b[5]):.0%} | {b[0]:+.2f} |")
            summary["gate"] = {k: list(map(float, v)) for k, v in best.items()}
    else:
        L.append(f"_Edit outcomes not run yet: {len(edits)} edits written to {args.out}/edits.jsonl._\n")

    # ---- go / no-go
    L.append("\n## 6. Go / no-go\n")
    p = det.get("paired (induced vs paired_correct)")
    if p:
        L.append(f"- Detection, paired set: probe-only AUROC {p['auc_probe_only']:.3f}; "
                 f"confidence+probe {p['auc_conf_probe']:.3f} vs confidence-only {p['auc_conf']:.3f} "
                 f"(gain {p['delta']:+.3f}, CI {p['delta_ci'][0]:+.3f} to {p['delta_ci'][1]:+.3f})")
    if "induced" in loc:
        L.append(f"- Localization: top supporter on partner in {loc['induced']['top_in_P']:.0%} of induced items "
                 f"(chance {loc['induced']['chance']:.0%}; correct items {loc.get('paired_correct', {}).get('top_in_P', float('nan')):.0%})")
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    json.dump({"detection": det, "localization": loc, "pi": float(pi),
               "edits": {f"{k[0]}|{k[1]}": v for k, v in summary.items() if isinstance(k, tuple)},
               "gate": summary.get("gate")},
              open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    print("\n".join(L))


if __name__ == "__main__":
    main()
