"""Direction 5, amendment 2 (exploratory controls). CPU. python p53_borrowctl.py --mode test|h3"""
import argparse
import json
from collections import defaultdict

import numpy as np

import p52_borrowknow as K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["test", "h3"])
    a = ap.parse_args()
    P = print
    fr = json.load(open(f"{K.OUT}/frozen.json"))
    drows, darrs = K.load("dev", K.SITES)
    rows, arrs = K.load(a.mode, K.SITES)
    brows, barrs, bpos = K.bare_lookup()
    didx = np.where(K.A_mask(drows))[0]
    DR = [drows[i] for i in didx]
    yd = K.yA(DR)
    m = K.A_mask(rows)
    y = K.yA(rows)
    g = np.array([r["target"] for r in rows])
    fam = np.array([r["family"] for r in rows])
    P(f"# Direction 5 controls (exploratory, amendment 2), {a.mode}\n")
    bl = fr["BARE"]["li"]
    B = K.feat(barrs, "last", bl)
    scores = {}
    for name in ("BEFORE", "AFTER"):
        c = fr[name]
        pr = K.probe(c["C"]).fit(K.feat(darrs, c["site"], c["li"], didx), yd)
        scores[name] = pr.decision_function(K.feat(arrs, c["site"], c["li"]))
    bare = K.probe(0.01).fit(B[[bpos[r["target"]] for r in DR]], yd)
    scores["BARE"] = bare.decision_function(B[[bpos[r["target"]] for r in rows]])

    # (a) within-target pairs
    P("## (a) within-target pair accuracy (overshadowed scores above right, same target)\n")
    by = defaultdict(lambda: ([], []))
    for i in np.where(m)[0]:
        by[g[i]][y[i]].append(i)
    both = {t: v for t, v in by.items() if v[0] and v[1]}
    n_t = len(by)
    P(f"- targets in contrast A: {n_t}; with both labels: {len(both)}; "
      f"prompts in those: {sum(len(v[0]) + len(v[1]) for v in both.values())} of {int(m.sum())}")

    def pairacc(s, same_fam, tg):
        w = n = 0.0
        for t in tg:
            r0, r1 = both[t]
            for i in r1:
                for j in r0:
                    if same_fam and fam[i] != fam[j]:
                        continue
                    w += 1.0 if s[i] > s[j] else 0.5 if s[i] == s[j] else 0.0
                    n += 1
        return (w / n if n else float("nan")), int(n)

    tg = sorted(both)
    rng = np.random.default_rng(0)
    P("\n| score | all pairs (95% CI) | n pairs | same family (95% CI) | n pairs |\n|---|---|---|---|---|")
    for name in ("BEFORE", "AFTER", "BARE"):
        out = []
        for sf in (False, True):
            est, n = pairacc(scores[name], sf, tg)
            bs = [pairacc(scores[name], sf, list(rng.choice(tg, len(tg))))[0] for _ in range(500)]
            bs = [x for x in bs if x == x]
            lo, hi = (np.quantile(bs, 0.025), np.quantile(bs, 0.975)) if bs else (float("nan"),) * 2
            out.append(f"{est:.3f} ({lo:.3f} to {hi:.3f}) | {n}")
        P(f"| {name} | {out[0]} | {out[1]} |")
    # AUROC A restricted to targets with both labels vs single-label targets
    inb = np.array([t in both for t in g])
    for name in ("BEFORE", "AFTER", "BARE"):
        P(f"- {name}: AUROC A on prompts of both-label targets {K.auroc(y[m & inb], scores[name][m & inb]):.3f}; "
          f"single-label targets {K.auroc(y[m & ~inb], scores[name][m & ~inb]):.3f}")

    # (b) PAIR baseline
    P("\n## (b) PAIR baseline: bare state of S + bare state of the partner's question\n")
    pk = lambda r: r.get("partner")
    dcov = np.array([pk(r) in bpos for r in DR])
    cov = np.array([pk(r) in bpos for r in rows])
    P(f"- partner has a bare pass: dev {int(dcov.sum())}/{len(DR)}; {a.mode} contrast A {int((cov & m).sum())}/{int(m.sum())}")
    if dcov.sum() > 200 and (cov & m).sum() > 200:
        DRc = [r for r, c in zip(DR, dcov) if c]
        Xd = np.c_[B[[bpos[r["target"]] for r in DRc]], B[[bpos[pk(r)] for r in DRc]]]
        ii = np.where(cov & m)[0]
        Xt = np.c_[B[[bpos[rows[i]["target"]] for i in ii]], B[[bpos[pk(rows[i])] for i in ii]]]
        ps = K.probe(0.01).fit(Xd, yd[dcov]).decision_function(Xt)
        P(f"- on covered prompts: PAIR {K.auroc(y[ii], ps):.3f}; BARE {K.auroc(y[ii], scores['BARE'][ii]):.3f}; "
          f"BEFORE {K.auroc(y[ii], scores['BEFORE'][ii]):.3f}; AFTER {K.auroc(y[ii], scores['AFTER'][ii]):.3f}")
    else:
        P("- coverage too low; not run")

    # (c) competition scalars
    P("\n## (c) competition scalars at the first answer position (AUROC A)\n")
    ok = np.array([r.get("lp_bare_tok") is not None and r.get("lp_part_tok") is not None for r in rows])
    ii = np.where(m & ok)[0]
    lb = np.array([rows[i]["lp_bare_tok"] for i in ii], float)
    lp = np.array([rows[i]["lp_part_tok"] for i in ii], float)
    P(f"- prompts {len(ii)}/{int(m.sum())}: lp_part_tok - lp_bare_tok {K.auroc(y[ii], lp - lb):.3f}; "
      f"lp_part_tok {K.auroc(y[ii], lp):.3f}; -lp_bare_tok {K.auroc(y[ii], -lb):.3f}")
    same = np.array([rows[i]["lp_bare_tok"] == rows[i]["lp_part_tok"] for i in ii])
    P(f"- same first token for both answers: {int(same.sum())}")


if __name__ == "__main__":
    main()
