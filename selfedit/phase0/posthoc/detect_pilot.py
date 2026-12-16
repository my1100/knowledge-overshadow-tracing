"""Hallucination-detection pilot on OLMo-3.1-32B: labels, scores and metrics (PREREG_M3SQ.md "Hallucination-detection
pilot on OLMo-3.1-32B", written before any run). CPU only. Reads out_detect_pilot/{items,signals}.jsonl and resid/, and
the out_olmo32_dev records. Writes the report to stdout and a hand-audit list to out_detect_pilot/audit.md.
  python posthoc/detect_pilot.py > out_detect_pilot/report.md
"""
import glob
import hashlib
import json
import math
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "posthoc")
from common import alias_match, normalize, read_jsonl  # noqa: E402
from m4fix import rule  # noqa: E402

D, SRC = "out_detect_pilot", "out_olmo32_dev"
NB, SEED, NFOLD = 2000, 20261202, 5
FPRS = (0.02, 0.05, 0.10)
CS = (0.01, 0.1, 1.0)
BASE = ["conf", "seq-lp", "ablate", "SE", "SC-agree", "SC-prompt", "P(True)", "generic probe"]
OURS = ["D-int", "D-int-bin", "D-ctx", "D-probe"]
BINARY = {"ablate", "D-int-bin"}
ACCESS = {"conf": "logprobs", "seq-lp": "logprobs", "ablate": "black-box", "SE": "black-box", "SC-agree": "black-box",
          "SC-prompt": "black-box + logprobs", "P(True)": "logprobs", "generic probe": "white-box",
          "D-int": "white-box", "D-int-bin": "white-box", "D-ctx": "logprobs + removal flag", "D-probe": "white-box"}
P = print
trapz = getattr(np, "trapezoid", None) or np.trapz


def load(pat):
    d = {}
    for f in sorted(glob.glob(pat)):
        for l in open(f):
            x = json.loads(l)
            d.setdefault(x["qid"], x)
    return d


def same(a, b):
    a, b = normalize(a or ""), normalize(b or "")
    return bool(a) and bool(b) and (f" {a} " in f" {b} " or f" {b} " in f" {a} ")


# ------------------------------------------------------------------ rows, labels, scores
items = read_jsonl(f"{D}/items.jsonl")
S = load(f"{D}/signals.jsonl")
R, B = load(f"{SRC}/results.jsonl.shard*"), load(f"{SRC}/baseline.jsonl.shard*")
rows = []
for it in items:
    q = it["qid"]
    if q not in S:
        continue
    r, b, s = R[q], B[q], S[q]
    d = r["orig"]
    x = {"qid": q, "user": it["user"], "draft": d, "stratum": it["stratum"], "w": it["weight"], "pool": it["pool"],
         "partner": it.get("partner") or q, "target": it["target"], "aliases": it["aliases"], "match": s["draft_match"],
         "known": bool(b.get("solo_q")) and alias_match(b["solo_q"], it["aliases"]), "resid": s["resid"]}
    x["right"] = alias_match(d, it["aliases"])
    seg = re.split(r",|;|/| and | or ", d)[0]
    x["right_strict"] = bool(seg.strip()) and alias_match(seg, it["aliases"])
    x["borrowed"] = it["stratum"] == "borrowed"
    sc = {"conf": -r["p_star"], "seq-lp": -float(np.mean(s["tok_lp"])) if s["tok_lp"] else np.nan}
    solo = b.get("solo_q")
    sc["ablate"] = float(not same(d, solo)) if normalize(solo or "") else np.nan
    clusters = []
    for y in s["samples"]:
        if not normalize(y):
            continue
        for c in clusters:
            if same(y, c[0]):
                c.append(y)
                break
        else:
            clusters.append([y])
    n = sum(len(c) for c in clusters)
    sc["SE"] = -sum(len(c) / n * math.log(len(c) / n) for c in clusters) if n else np.nan
    sc["SC-agree"] = float(np.mean([0.5 if not normalize(y) else float(not same(y, d)) for y in s["samples"]]))
    sc["SC-prompt"] = float(np.mean([0.5 if v is None else v[1] / max(1e-9, v[0] + v[1]) for v in s["sc"]]))
    pa, pb = s["ptrue"]
    sc["P(True)"] = pb / max(1e-9, pa + pb)
    sc["D-int"] = r["lpR"] - r["lp_star"]
    sc["D-int-bin"] = float(bool(r.get("R_keeps_w")) and not r["stated"])
    rew = b.get("baseline") or ""
    fires = rule(r, it["user"], "AB") and bool(normalize(rew)) and not same(d, rew)
    sc["D-ctx"] = (1.0 - s["rc"]) if fires else 0.0
    x["sc"] = sc
    x["sec"] = s["seconds"]
    x["sec_m3"], x["sec_rw"] = r.get("seconds"), b.get("seconds")
    rows.append(x)
n = len(rows)
W = np.array([x["w"] for x in rows])
WRONG = np.array([not x["right"] for x in rows], float)
BORR = np.array([x["borrowed"] for x in rows], float)

# ------------------------------------------------------------------ groups: partner-target components, folds
par = {}


def find(a):
    par.setdefault(a, a)
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


for x in rows:
    pa_, pb_ = find("P:" + x["partner"]), find("T:" + x["target"])
    par[pa_] = pb_
comp_of = [find("P:" + x["partner"]) for x in rows]
cid = {c: i for i, c in enumerate(sorted(set(comp_of)))}
COMP = np.array([cid[c] for c in comp_of])
NC = len(cid)


def make_folds(idx, k, salt):
    """Greedy size-balanced assignment of the components of rows idx to k folds (deterministic)."""
    sizes = Counter(COMP[idx])
    h = lambda c: int(hashlib.md5(f"{salt}:{int(c)}".encode()).hexdigest()[:8], 16)   # stable across processes
    order = sorted(sizes, key=lambda c: (-sizes[c], h(c), c))
    load_, f = [0] * k, {}
    for c in order:
        j = min(range(k), key=lambda i: (load_[i], i))
        f[c] = j
        load_[j] += sizes[c]
    return np.array([f[c] for c in COMP[idx]])


ALL = np.arange(n)
FOLD = make_folds(ALL, NFOLD, "outer")


# ------------------------------------------------------------------ metrics
def roc(s, y, w):
    o = np.argsort(-s, kind="mergesort")
    s, y, w = s[o], y[o], w[o]
    tp, fp = np.cumsum(w * y), np.cumsum(w * (1 - y))
    last = np.r_[s[1:] != s[:-1], True]
    return np.r_[0.0, fp[last] / fp[-1]], np.r_[0.0, tp[last] / tp[-1]]


def auc(s, y, w):
    f, t = roc(s, y, w)
    return float(trapz(t, f))


def recall_at(s, y, w, a):
    f, t = roc(s, y, w)
    return float(t[f <= a + 1e-12].max())


def thresh(s, y, w, a):
    """Smallest threshold v such that flagging s >= v keeps the weighted false-flag rate <= a."""
    o = np.argsort(-s, kind="mergesort")
    ss, yy, ww = s[o], y[o], w[o]
    fp = np.cumsum(ww * (1 - yy)) / (ww * (1 - yy)).sum()
    ok = np.r_[ss[1:] != ss[:-1], True] & (fp <= a + 1e-12)
    return float(ss[ok].min()) if ok.any() else np.inf


def unweighted_auc(s, y):
    return auc(np.asarray(s, float), np.asarray(y, float), np.ones(len(y)))


# ------------------------------------------------------------------ probes (cross-fit over components)
def probe(y, X):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def fit(tr, te, j, C):
        scl = StandardScaler().fit(X[tr, j])
        m = LogisticRegression(C=C, max_iter=3000).fit(scl.transform(X[tr, j]), y[tr])
        return m.decision_function(scl.transform(X[te, j]))

    oof, chosen = np.full(n, np.nan), []
    for k in range(NFOLD):
        tr, te = ALL[FOLD != k], ALL[FOLD == k]
        inner = make_folds(tr, 3, f"inner{k}")
        best = None
        for j in range(X.shape[1]):
            for C in CS:
                o = np.full(len(tr), np.nan)
                for i in range(3):
                    o[inner == i] = fit(tr[inner != i], tr[inner == i], j, C)
                a = unweighted_auc(o, y[tr])
                if best is None or a > best[0]:
                    best = (a, j, C)
        oof[te] = fit(tr, te, best[1], best[2])
        chosen.append(best)
    return oof, chosen


X = np.stack([np.load(f"{D}/resid/{x['resid']}").astype(np.float32) for x in rows])
DEPTHS = next(iter(S.values()))["depths"]
oof_g, ch_g = probe(WRONG, X)
oof_b, ch_b = probe(BORR, X)
for i, x in enumerate(rows):
    x["sc"]["generic probe"] = float(oof_g[i])
    x["sc"]["D-probe"] = float(oof_b[i])
NAMES = BASE + OURS
SC = {k: np.array([x["sc"][k] for x in rows], float) for k in NAMES}

# ------------------------------------------------------------------ targets and bootstrap
T1 = np.array([x["borrowed"] or x["right"] for x in rows])     # borrowed vs right
T2 = np.ones(n, bool)                                            # all wrong vs right


def metrics(w):
    out = {}
    for k in NAMES:
        ok = ~np.isnan(SC[k])
        for tname, mask in (("T1", T1), ("T2", T2)):
            m = ok & mask & (w > 0)
            s, y, ww = SC[k][m], WRONG[m], w[m]
            out[(k, tname, "auc")] = auc(s, y, ww)
            for a in FPRS:
                out[(k, tname, a)] = recall_at(s, y, ww, a)
    return out


point = metrics(W)
from sklearn.metrics import roc_auc_score  # noqa: E402  (check of the weighted AUROC code)
for k in NAMES:
    for tname, mask in (("T1", T1), ("T2", T2)):
        m = mask & ~np.isnan(SC[k])
        ref = roc_auc_score(WRONG[m], SC[k][m], sample_weight=W[m])
        assert abs(ref - point[(k, tname, "auc")]) < 1e-6, (k, tname, ref, point[(k, tname, "auc")])
rng = np.random.default_rng(SEED)
boot = []
for _ in range(NB):
    cnt = np.bincount(rng.integers(0, NC, NC), minlength=NC)
    boot.append(metrics(W * cnt[COMP]))


def ci(key):
    v = np.array([bb[key] for bb in boot])
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def ci_diff(k1, k2, t="T1"):
    v = np.array([bb[(k1, t, "auc")] - bb[(k2, t, "auc")] for bb in boot])
    return point[(k1, t, "auc")] - point[(k2, t, "auc")], np.percentile(v, 2.5), np.percentile(v, 97.5)


# ------------------------------------------------------------------ report
cnt = Counter(x["stratum"] for x in rows)
match = np.mean([x["match"] for x in rows])
pools = {x["stratum"]: x["pool"] for x in rows}
n_wrong_pool = sum(v for k, v in pools.items() if not k.startswith("right"))
P("# Hallucination-detection pilot: OLMo-3.1-32B-Instruct, 500 dev prompts (exploratory)\n")
P(f"- {n} prompts scored; strata {dict(cnt)}")
P(f"- {NC} partner-target components (largest {Counter(COMP).most_common(1)[0][1]} prompts); probes cross-fit over "
  f"{NFOLD} component folds")
P(f"- HiPerGator draft equals the recorded draft on {match:.1%} of prompts")
P(f"- dev pool (2,050 answered prompts): borrowed {pools.get('borrowed')} of {n_wrong_pool} wrong answers "
  f"({pools.get('borrowed', 0) / max(1, n_wrong_pool):.0%}); this prevalence is set by the templates, not by natural use")
P(f"- pooled metrics are weighted to the dev composition; CIs: {NB} cluster-bootstrap resamples of components")
P("- recall at a false-flag rate uses thresholds set on these same prompts: optimistic for every score alike\n")

P("## Scores: borrowed vs right (T1) and all wrong vs right (T2)\n")
P("| score | access | T1 AUROC (95% CI) | T1 recall @2% / 5% / 10% false flags | T2 AUROC (95% CI) | T2 recall @5% |")
P("|---|---|---|---|---|---|")
for k in NAMES:
    lo, hi = ci((k, "T1", "auc"))
    lo2, hi2 = ci((k, "T2", "auc"))
    rec = " / ".join(f"{point[(k, 'T1', a)]:.2f}" for a in FPRS)
    tag = " (binary)" if k in BINARY else ""
    P(f"| {'**' + k + '**' if k in OURS else k}{tag} | {ACCESS[k]} | {point[(k, 'T1', 'auc')]:.3f} ({lo:.3f}-{hi:.3f}) | "
      f"{rec} | {point[(k, 'T2', 'auc')]:.3f} ({lo2:.3f}-{hi2:.3f}) | {point[(k, 'T2', 0.05)]:.2f} |")

P("\nBinary scores at their single operating point (weighted):")
right = WRONG == 0
for k in sorted(BINARY):
    ok = ~np.isnan(SC[k])
    fl = (SC[k] == 1) & ok
    fpr = (W * (fl & right)).sum() / (W * (right & ok)).sum()
    r1 = (W * (fl & (BORR == 1))).sum() / (W * ((BORR == 1) & ok)).sum()
    r2 = (W * (fl & ~right)).sum() / (W * (~right & ok)).sum()
    P(f"- {k}: false flags on right answers {fpr:.1%}; recall borrowed {r1:.1%}; recall all wrong {r2:.1%}")

P("\n## Paired T1 AUROC differences, ours minus baseline (exploratory, uncorrected)\n")
P("| ours \\ baseline | " + " | ".join(BASE) + " |\n|" + "---|" * (len(BASE) + 1))
for o in OURS:
    cells = []
    for bname in BASE:
        dlt, lo, hi = ci_diff(o, bname)
        cells.append(f"{dlt:+.3f} ({lo:+.3f}, {hi:+.3f})")
    P(f"| {o} | " + " | ".join(cells) + " |")

P("\n## Flag rates per stratum at each score's 5% false-flag threshold (unweighted counts)\n")
COLS = ["conf", "ablate", "SE", "SC-prompt", "P(True)", "generic probe", "D-int", "D-ctx", "D-probe"]
th = {k: thresh(np.nan_to_num(SC[k], nan=-np.inf), WRONG, W, 0.05) for k in COLS}
P("| stratum | n | " + " | ".join(COLS) + " |\n|" + "---|" * (len(COLS) + 2))
groups = [("borrowed, known target", lambda x: x["borrowed"] and x["known"]),
          ("borrowed, unknown target", lambda x: x["borrowed"] and not x["known"])]
groups += [(s, (lambda s_: lambda x: x["stratum"] == s_)(s)) for s in
           ("other wrong", "other wrong, context", "right memory", "right stated", "right implied", "right near-miss",
            "right mixed", "right coincidence")]
for lab, fn in groups:
    idx = [i for i, x in enumerate(rows) if fn(x)]
    cells = [f"{sum(SC[k][i] >= th[k] for i in idx if not np.isnan(SC[k][i]))}" for k in COLS]
    P(f"| {lab} | {len(idx)} | " + " | ".join(cells) + " |")
P("\nRows 'borrowed' and 'other wrong' are hits; 'right' rows are false flags. Ties at the threshold are flagged.")

P("\n## Probes\n")
P(f"- depths (layer index): {DEPTHS}")
P(f"- generic probe (wrong vs right), per outer fold (inner AUROC, depth #, C): "
  + "; ".join(f"({a:.3f}, {j}, {C})" for a, j, C in ch_g))
P(f"- D-probe (borrowed vs rest), per outer fold: " + "; ".join(f"({a:.3f}, {j}, {C})" for a, j, C in ch_b))

P("\n## Label checks\n")
dis = [x for x in rows if x["right"] != x["right_strict"]]
P(f"- strict label (first segment of the draft) disagrees with the lenient one on {len(dis)} of {n} prompts")
for x in dis[:10]:
    P(f"  - [{x['stratum']}] {x['draft']!r} vs gold {x['aliases'][:3]}")
P(f"- hand-audit list (40 wrong, 40 right, random): `{D}/audit.md`")
arng = np.random.default_rng(SEED + 1)
with open(f"{D}/audit.md", "w") as f:
    f.write("# Hand audit: is the label right? (mark each line)\n\n")
    for lab, pool in (("labelled wrong", [x for x in rows if not x["right"]]), ("labelled right", [x for x in rows if x["right"]])):
        f.write(f"## {lab}\n\n")
        for i in arng.choice(len(pool), min(40, len(pool)), replace=False):
            x = pool[i]
            f.write(f"- [ ] [{x['stratum']}] {x['user']!r} -> draft {x['draft']!r}; gold {x['aliases'][:4]}\n")
        f.write("\n")

P("\n## Cost per prompt (median seconds)\n")
med = lambda v: float(np.median([t for t in v if t is not None])) if v else float("nan")
for k in rows[0]["sec"]:
    P(f"- {k}: {med([x['sec'].get(k) for x in rows]):.2f} (HiPerGator, this run)")
P(f"- M3-SQ-W record (self-query, removal tests, whole-answer tests): {med([x['sec_m3'] for x in rows]):.2f} "
  f"(nlpgpu, 2 x A6000)")
P(f"- rewrite + bare question record: {med([x['sec_rw'] for x in rows]):.2f} (nlpgpu, 2 x A6000)")

if match < 0.98:
    P("\n## Sensitivity: prompts whose HiPerGator draft equals the recorded draft\n")
    keep = np.array([x["match"] for x in rows])
    for k in NAMES:
        ok = keep & ~np.isnan(SC[k]) & T1
        P(f"- {k}: T1 AUROC {auc(SC[k][ok], WRONG[ok], W[ok]):.3f} (n = {ok.sum()})")

P("\n## Pre-registered pilot reading\n")
bestsc = max(point[(k, "T1", "auc")] for k in ("SE", "SC-agree", "SC-prompt"))
go = []
for o in ("D-int", "D-ctx", "D-probe"):
    dlt, lo, hi = ci_diff(o, "conf")
    passed = lo > 0 and point[(o, "T1", "auc")] >= bestsc
    go.append(passed)
    P(f"- {o}: T1 AUROC {point[(o, 'T1', 'auc')]:.3f}; minus conf {dlt:+.3f} ({lo:+.3f}, {hi:+.3f}); best of SE/SC "
      f"{bestsc:.3f} -> {'meets' if passed else 'does not meet'} the gate")
P(f"\n**Pilot reading: {'GO to the full evaluation' if any(go) else 'INSPECT before further GPU work'}.** "
  f"(Exploratory; dev prompts; thresholds and probes fitted on the pilot itself.)")
