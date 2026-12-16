"""Offline, exploratory (post hoc, 2026-12-16): where the judge-gated breaks come from, and whether stored label-free
signals tell right drafts from wrong ones. Uses out_judge/records.part*.jsonl only; no model call."""
import collections, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import m0_baseline as m0, m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
J, Ou = ld("out_judge/records.part*.jsonl"), ld("out_outlier/records.part*.jsonl")
ALL = [i for i in items if i in J]
RIGHT = [i for i in ALL if items[i]["base_right"]]; WRONG = [i for i in ALL if not items[i]["base_right"]]
P = print
golds = lambda i: [items[i]["r"]["answer"]] + list(items[i]["r"].get("answer_aliases") or [])
draft = lambda i: m0.norm(items[i]["g"]["final"])
def right(i, a):
    return items[i]["base_right"] if m0.norm(a) == draft(i) else bool(m0.correct(a, golds(i))[0])
paras = lambda i: items[i]["r"]["paragraphs"]
sup = lambda i, k: bool(paras(i)[k]["is_supporting"])
ptxt = lambda i, k: paras(i)[k]["title"] + " " + paras(i)[k]["paragraph_text"]
inc = lambda a, t: bool(a) and bool(m0.norm(a)) and m0.norm(a) in m0.norm(t)
ctx = lambda i: np.array(J[i]["judge"]["context"]); iso = lambda i: np.array(J[i]["judge"]["isolated"])
def auc(f, pos=WRONG, neg=RIGHT):
    a, b = np.array([f(i) for i in pos], float), np.array([f(i) for i in neg], float)
    return float(np.mean([(x > b).mean() + 0.5 * (x == b).mean() for x in a]))
def boot(f, n=2000, seed=0):
    rng = np.random.default_rng(seed); a = np.array([f(i) for i in WRONG], float); b = np.array([f(i) for i in RIGHT], float)
    out = []
    for _ in range(n):
        x, y = rng.choice(a, len(a)), rng.choice(b, len(b))
        out.append(np.mean([(v > y).mean() + 0.5 * (v == y).mean() for v in x]))
    return np.percentile(out, [2.5, 97.5])

P(f"items {len(ALL)} (right {len(RIGHT)}, wrong {len(WRONG)})\n")
P("## 0. Noise floor: plain rerun vs stored baseline answer\n")
for nm, ii in (("right", RIGHT), ("wrong", WRONG)):
    d = [i for i in ii if not J[i]["plain"]["same_as_baseline"]]
    P(f"- {nm}: plain differs from baseline on {len(d)}; of those, plain is right on {sum(right(i, J[i]['plain']['answer']) for i in d)}")
P("- an arm's 'broken'/'fixed' on items where plain != baseline with NO edit applied:")
for arm in ("ungated (rerun)", "context judge, both gated", "gold, both gated"):
    ne = [i for i in ALL if J[i]["arms"][arm].get("no_edit")]
    P(f"  - {arm}: unedited items {len(ne)}; counted broken {sum(not right(i, J[i]['arms'][arm]['answer']) for i in ne if i in RIGHT)}, "
      f"counted fixed {sum(right(i, J[i]['arms'][arm]['answer']) for i in ne if i in WRONG)}")

P("\n## 1. Where breaks and fixes come from, by what was actually edited\n")
P("| arm | kind of edit | right items edited | broken | wrong items edited | fixed |\n|---|---|---|---|---|---|")
def kind(i, a):
    O, E_ = a["O"], a["E"]
    if not O and not E_: return None
    so = any(sup(i, k) for k in O); ne = any(not sup(i, k) for k in E_)
    if O and E_: base = "O+E"
    elif O: base = "O only"
    else: base = "E only"
    return base + (", suppresses a supporting par." if so else "") + (", amplifies a non-supporting par." if ne else "") + ("" if so or ne else ", all edits label-correct")
for arm in ("ungated (rerun)", "context judge, both gated", "gold, both gated"):
    c = collections.defaultdict(lambda: [0, 0, 0, 0])
    for i in ALL:
        a = J[i]["arms"][arm]; k = kind(i, a)
        if k is None: continue
        ok = right(i, a["answer"])
        if i in RIGHT: c[k][0] += 1; c[k][1] += (not ok)
        else: c[k][2] += 1; c[k][3] += ok
    for k in sorted(c):
        P(f"| {arm} | {k} | {c[k][0]} | {c[k][1]} | {c[k][2]} | {c[k][3]} |")

P("\n## 2. Unit level: the judge on candidate O paragraphs under other decision rules (labels only, no outcomes)\n")
P("Protect = keep an O paragraph out of suppression. Wanted: protect supporting O (right items), release non-supporting O (wrong items).\n")
P("| rule | right items: supporting O protected (of n) | wrong items: non-supporting O released (of n) | wrong items: supporting O protected (of n) |\n|---|---|---|---|")
Os = [(i, k) for i in ALL for k in J[i]["O"]]
def rule(nm, prot):
    rs = [(i, k) for i, k in Os if i in RIGHT and sup(i, k)]; wn = [(i, k) for i, k in Os if i in WRONG and not sup(i, k)]
    ws = [(i, k) for i, k in Os if i in WRONG and sup(i, k)]
    P(f"| {nm} | {sum(prot(i, k) for i, k in rs)} of {len(rs)} | {sum(not prot(i, k) for i, k in wn)} of {len(wn)} | {sum(prot(i, k) for i, k in ws)} of {len(ws)} |")
rank = lambda s, k: int((s > s[k]).sum())                  # 0 = highest judge score in the prompt
for t in (0.5, 0.3, 0.2, 0.1, 0.05):
    rule(f"context s >= {t}", lambda i, k, t=t: ctx(i)[k] >= t)
for n in (2, 3, 4, 5):
    rule(f"context rank in top {n} of the prompt", lambda i, k, n=n: rank(ctx(i), k) < n)
rule("max(context, isolated) >= 0.5", lambda i, k: max(ctx(i)[k], iso(i)[k]) >= 0.5)
rule("max(context, isolated) >= 0.2", lambda i, k: max(ctx(i)[k], iso(i)[k]) >= 0.2)
rule("contains the draft answer", lambda i, k: inc(items[i]["g"]["final"], ptxt(i, k)))
P("\nJudge score of O paragraphs (context): "
  + "; ".join(f"{nm} median {np.median([ctx(i)[k] for i, k in xs]):.2f} (n {len(xs)})" for nm, xs in (
      ("right & supporting", [(i, k) for i, k in Os if i in RIGHT and sup(i, k)]),
      ("wrong & non-supporting", [(i, k) for i, k in Os if i in WRONG and not sup(i, k)]),
      ("wrong & supporting", [(i, k) for i, k in Os if i in WRONG and sup(i, k)]))))

P("\n## 3. Item level: is the draft wrong? AUC (wrong vs right; 0.5 = none), 95% bootstrap\n")
dpar = lambda i: [k for k in range(len(paras(i))) if inc(items[i]["g"]["final"], ptxt(i, k))]
rr = lambda i: np.array(Ou[i]["r"])
feats = {
    "plain draft log p (lower = wrong)": lambda i: -J[i]["plain"]["lp_draft"],
    "no paragraph judged needed contains the draft (1/0)": lambda i: float(not any(ctx(i)[k] >= 0.5 for k in dpar(i))),
    "max context score over paragraphs containing the draft (lower = wrong; none = 0)": lambda i: -max([ctx(i)[k] for k in dpar(i)] or [0.0]),
    "context score of the highest-reliance paragraph (lower = wrong)": lambda i: -ctx(i)[int(np.argmax(rr(i)))],
    "reliance-weighted context score, r > 0 (lower = wrong)": lambda i: -float((np.clip(rr(i), 0, None) * ctx(i)).sum() / max(np.clip(rr(i), 0, None).sum(), 1e-9)),
    "number of paragraphs judged needed (fewer = wrong)": lambda i: -float((ctx(i) >= 0.5).sum()),
    "max context score in the prompt (lower = wrong)": lambda i: -float(ctx(i).max()),
    "sum of context scores (lower = wrong)": lambda i: -float(ctx(i).sum()),
    "draft appears in no paragraph (1/0)": lambda i: float(not dpar(i)),
}
for k, f in feats.items():
    lo, hi = boot(f)
    P(f"- {k}: AUC {auc(f):.2f} ({lo:.2f} to {hi:.2f})")
P(f"\nDraft found in a paragraph: right {sum(bool(dpar(i)) for i in RIGHT)}/{len(RIGHT)}, wrong {sum(bool(dpar(i)) for i in WRONG)}/{len(WRONG)}")
g = lambda i: any(ctx(i)[k] >= 0.5 for k in dpar(i))
P(f"Draft found in a paragraph judged needed: right {sum(g(i) for i in RIGHT)}/{len(RIGHT)}, wrong {sum(g(i) for i in WRONG)}/{len(WRONG)}")

P("\n## 4. Item-level gates on the stored arms (edit let through only if the gate fires; else the draft stands)\n")
P("| edit | gate | edits let through: right / wrong | fixed | broken | net |\n|---|---|---|---|---|---|")
def score(arm, nm, accept):
    ans = lambda i: J[i]["arms"][arm]["answer"] if not J[i]["arms"][arm].get("no_edit") else items[i]["g"]["final"]
    ed = lambda i: not J[i]["arms"][arm].get("no_edit")
    fx = sum(ed(i) and accept(i) and right(i, ans(i)) for i in WRONG); br = sum(ed(i) and accept(i) and not right(i, ans(i)) for i in RIGHT)
    P(f"| {arm} | {nm} | {sum(ed(i) and accept(i) for i in RIGHT)} / {sum(ed(i) and accept(i) for i in WRONG)} | {fx} | {br} | {fx - br:+d} |")
for arm in ("ungated (rerun)", "context judge, both gated"):
    score(arm, "none (unedited items = stored draft)", lambda i: True)
    score(arm, "draft is in no paragraph judged needed", lambda i: not g(i))
    score(arm, "highest-reliance paragraph judged not needed", lambda i: ctx(i)[int(np.argmax(rr(i)))] < 0.5)
    score(arm, "draft log p below the median", lambda i, m=np.median([J[x]["plain"]["lp_draft"] for x in ALL]): J[i]["plain"]["lp_draft"] < m)
    score(arm, "edited answer is in a paragraph judged needed", lambda i, arm=arm: any(ctx(i)[k] >= 0.5 and inc(J[i]["arms"][arm]["answer"], ptxt(i, k)) for k in range(len(paras(i)))))
    score(arm, "edited answer in a needed paragraph and draft is not", lambda i, arm=arm: (not g(i)) and any(ctx(i)[k] >= 0.5 and inc(J[i]["arms"][arm]["answer"], ptxt(i, k)) for k in range(len(paras(i)))))
