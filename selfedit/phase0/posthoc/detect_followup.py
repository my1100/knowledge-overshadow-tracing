"""Follow-up to the detection pilot (exploratory, written after reading out_detect_pilot/report.md). CPU only.
Question: do the probes detect wrong/borrowed answers, or the prompt format each stratum was drawn from? The residuals
are read at the last prompt token, before any answer, and strata are confounded with source family
(e.g. inq_clause: 69 borrowed vs 5 right; every 'right stated' prompt is a dev context prompt).
Reuses detect_pilot.py's labels, scores, components, folds and probes exactly (its code up to the bootstrap is run).
  python posthoc/detect_followup.py > out_detect_pilot/followup.md     (also writes out_detect_pilot/scores.jsonl)
"""
import json
import re
from collections import Counter, defaultdict

import numpy as np

SRC = open("posthoc/detect_pilot.py").read()
CUT = "# ------------------------------------------------------------------ targets and bootstrap"
assert SRC.count(CUT) == 1
exec(compile(SRC.split(CUT)[0], "posthoc/detect_pilot.py", "exec"))   # rows, SC, W, WRONG, BORR, COMP, FOLD, auc, ...

NBF = 1000
T1 = np.array([x["borrowed"] or x["right"] for x in rows])
items = {it["qid"]: it for it in read_jsonl(f"{D}/items.jsonl")}
for x in rows:
    it = items[x["qid"]]
    x["family"] = it.get("family")
    x["relation"] = re.sub(re.escape(it["subj"]), "X", it["question"]) if it.get("subj") else it["question"]
FAM = np.array([x["family"] for x in rows])
REL = np.array([x["relation"] for x in rows])

with open(f"{D}/scores.jsonl", "w") as f:
    for i, x in enumerate(rows):
        f.write(json.dumps({"qid": x["qid"], "stratum": x["stratum"], "family": x["family"], "relation": x["relation"],
                            "w": x["w"], "right": bool(x["right"]), "borrowed": bool(x["borrowed"]),
                            "known": bool(x["known"]), "fold": int(FOLD[i]),
                            "scores": {k: (None if np.isnan(SC[k][i]) else float(SC[k][i])) for k in NAMES}}) + "\n")


# ------------------------------------------------------------------ prompt-format baselines (cross-fit, same folds)
def masked_prompt(x):
    it = items[x["qid"]]
    t = x["user"]
    for name in sorted({it.get("subj") or "", it.get("partner") or ""}, key=len, reverse=True):
        if name:
            t = t.replace(name, " ENT ")
    for a in it.get("aliases", []) + it.get("p_aliases", []):     # context sentences may name answers
        if len(a) > 3:
            t = re.sub(rf"\b{re.escape(a)}\b", " ANS ", t)
    return t


def crossfit_text(y, docs, extra=None):
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    oof = np.full(n, np.nan)
    for k in range(NFOLD):
        tr, te = ALL[FOLD != k], ALL[FOLD == k]
        v = CountVectorizer(ngram_range=(1, 2), min_df=2, binary=True).fit([docs[i] for i in tr])
        Xtr, Xte = v.transform([docs[i] for i in tr]), v.transform([docs[i] for i in te])
        if extra is not None:
            Xtr, Xte = hstack([Xtr, csr_matrix(extra[tr])]), hstack([Xte, csr_matrix(extra[te])])
        oof[te] = LogisticRegression(C=0.1, max_iter=5000).fit(Xtr, y[tr]).decision_function(Xte)
    return oof


DOC = [masked_prompt(x) for x in rows]
FAMDOC = ["fam_%s rel_%s" % (x["family"], re.sub(r"\W+", "_", x["relation"])) for x in rows]
for y, tag in ((WRONG, "generic"), (BORR, "D")):
    SC[f"format: family+relation ({tag})"] = crossfit_text(y, FAMDOC)
    SC[f"format: masked prompt words ({tag})"] = crossfit_text(y, DOC)
FORMAT = [k for k in SC if k.startswith("format")]


# ------------------------------------------------------------------ within-group (stratified) AUROC
def strat_auc(s, y, w, g):
    """Weighted AUROC over (wrong, right) pairs from the same group only. Groups lacking either class drop out."""
    num = den = 0.0
    for gv in np.unique(g):
        m = (g == gv) & ~np.isnan(s)
        wp, wn = (w[m] * y[m]).sum(), (w[m] * (1 - y[m])).sum()
        if wp == 0 or wn == 0:
            continue
        num += auc(s[m], y[m], w[m]) * wp * wn
        den += wp * wn
    return num / den if den else np.nan


KEYS = ["conf", "SE", "SC-prompt", "P(True)", "generic probe", "D-int", "D-ctx", "D-probe"] + FORMAT
MASKS = {"T1": T1, "T2": np.ones(n, bool)}


def table(w):
    out = {}
    for k in KEYS:
        for t, m in MASKS.items():
            ok = m & ~np.isnan(SC[k]) & (w > 0)
            s, y, ww = SC[k][ok], WRONG[ok], w[ok]
            out[(k, t, "pooled")] = auc(s, y, ww)
            out[(k, t, "family")] = strat_auc(s, y, ww, FAM[ok])
            out[(k, t, "relation")] = strat_auc(s, y, ww, REL[ok])
            out[(k, t, "fam x rel")] = strat_auc(s, y, ww, np.char.add(FAM[ok].astype(str), REL[ok].astype(str)))
    return out


point = table(W)
rng = np.random.default_rng(SEED + 7)
boot = []
for _ in range(NBF):
    cnt = np.bincount(rng.integers(0, NC, NC), minlength=NC)
    boot.append(table(W * cnt[COMP]))


def ci(key):
    v = np.array([b[key] for b in boot])
    v = v[~np.isnan(v)]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def cdiff(k1, k2, t, how):
    v = np.array([b[(k1, t, how)] - b[(k2, t, how)] for b in boot])
    v = v[~np.isnan(v)]
    return point[(k1, t, how)] - point[(k2, t, how)], np.percentile(v, 2.5), np.percentile(v, 97.5)


P_ = print
P_("# Detection pilot follow-up: is the probe reading the prompt format? (exploratory, post hoc)\n")
P_("Residuals come from the last prompt token, before the answer. Strata were drawn from different source families,")
P_("so a score can separate borrowed from right answers by recognising the family or question template.\n")

P_("## Strata by source family (prompt counts)\n")
fams = sorted(set(FAM))
strata = ["borrowed", "other wrong", "other wrong, context", "right memory", "right stated", "right implied",
          "right near-miss", "right mixed", "right coincidence"]
P_("| stratum | " + " | ".join(fams) + " |\n|" + "---|" * (len(fams) + 1))
for st in strata:
    c = Counter(x["family"] for x in rows if x["stratum"] == st)
    P_(f"| {st} | " + " | ".join(str(c.get(f, 0)) for f in fams) + " |")

P_(f"\n## AUROC pooled vs within group ({NBF} cluster-bootstrap resamples)\n")
P_("Within-group AUROC compares only wrong and right prompts from the same family / question template / both, so")
P_("recognising the family or template earns nothing. 'format' rows are prompt-only text classifiers (entity names and")
P_("answer strings masked), cross-fit on the same folds: what a pure format shortcut achieves.\n")
for t in ("T1", "T2"):
    P_(f"### {t}: {'borrowed vs right' if t == 'T1' else 'all wrong vs right'}\n")
    P_("| score | pooled | within family | within template | within family x template |\n|---|---|---|---|---|")
    for k in KEYS:
        cells = []
        for how in ("pooled", "family", "relation", "fam x rel"):
            lo, hi = ci((k, t, how))
            cells.append(f"{point[(k, t, how)]:.3f} ({lo:.3f}-{hi:.3f})")
        P_(f"| {k} | " + " | ".join(cells) + " |")
    P_("")

P_("## Paired differences within family x template (T1, then T2)\n")
for t in ("T1", "T2"):
    for a, b in (("D-probe", "generic probe"), ("generic probe", "SC-prompt"), ("generic probe", "P(True)"),
                 ("generic probe", "conf"), ("D-probe", "conf"), ("D-ctx", "conf"), ("D-ctx", "SC-prompt")):
        d, lo, hi = cdiff(a, b, t, "fam x rel")
        P_(f"- {t} {a} minus {b}: {d:+.3f} ({lo:+.3f}, {hi:+.3f})")
    P_("")

P_("## Per family, T1 AUROC (unweighted; families with >= 5 borrowed and >= 5 right)\n")
P_("| family | borrowed | right | " + " | ".join(KEYS[:8]) + " |\n|" + "---|" * 11)
for f in fams:
    m = T1 & (FAM == f)
    nb, nr = int((m & (BORR == 1)).sum()), int((m & (WRONG == 0)).sum())
    if nb < 5 or nr < 5:
        continue
    P_(f"| {f} | {nb} | {nr} | " + " | ".join(f"{unweighted_auc(SC[k][m], WRONG[m]):.2f}" for k in KEYS[:8]) + " |")

P_("\n## Known vs unknown target (T1 AUROC, weighted): borrowed subset vs all right\n")
KN = np.array([x["known"] for x in rows])
P_("| score | borrowed, model knows the target | borrowed, model does not |\n|---|---|---|")
for k in KEYS[:8]:
    out = []
    for kn in (True, False):
        m = ((BORR == 1) & (KN == kn)) | (WRONG == 0)
        m &= ~np.isnan(SC[k])
        out.append(f"{auc(SC[k][m], WRONG[m], W[m]):.3f}")
    P_(f"| {k} | " + " | ".join(out) + " |")

P_("\n## Complementarity at low false-flag rates (T1, thresholds set on these prompts)\n")
y, w = WRONG[T1], W[T1]
for a, b in (("D-ctx", "generic probe"), ("D-ctx", "D-probe"), ("D-ctx", "SC-prompt")):
    sa, sb = SC[a][T1], SC[b][T1]
    ta, tb = thresh(sa, y, w, 0.01), thresh(sb, y, w, 0.01)
    fa, fb = sa >= ta, sb >= tb
    u = fa | fb
    fpr = (w * u * (1 - y)).sum() / (w * (1 - y)).sum()
    rec = (w * u * y).sum() / (w * y).sum()
    ra = (w * fa * y).sum() / (w * y).sum()
    rb = (w * fb * y).sum() / (w * y).sum()
    ra2 = recall_at(sa, y, w, 0.02)
    rb2 = recall_at(sb, y, w, 0.02)
    P_(f"- {a} OR {b}, each at 1%: false flags {fpr:.1%}, recall {rec:.2f} (alone at 1%: {ra:.2f} / {rb:.2f}; "
       f"alone at 2%: {ra2:.2f} / {rb2:.2f}); borrowed caught by both {int((fa & fb & (y == 1)).sum())}, "
       f"only {a} {int((fa & ~fb & (y == 1)).sum())}, only {b} {int((fb & ~fa & (y == 1)).sum())}")

P_("\n## Highest-scored right answers (false flags) for each probe\n")
for k in ("generic probe", "D-probe"):
    P_(f"**{k}**\n")
    idx = [i for i in np.argsort(-SC[k]) if WRONG[i] == 0][:12]
    for i in idx:
        x = rows[i]
        P_(f"- [{x['stratum']}, {x['family']}] {x['user'][:160]!r} -> {x['draft']!r}")
    P_("")
