"""Offline, exploratory (post hoc, 2026-12-16): the candidate-answer pool the stored runs already contain, the ceiling
an oracle arbiter would reach on it, what arbiter accuracy is needed, and how far stored label-free signals go as
arbiters. Reads stored records only; no model call. Dev items have been used by ~20 arms: everything here is post hoc."""
import collections, glob, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import m0_baseline as m0, m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
G, H, O, Q = ld("out_global/records.part*.jsonl"), ld("out_o2heads/records.part*.jsonl"), ld("out_outlier/records.part*.jsonl"), ld("out_qboost/records.part*.jsonl")
J, D2, E2 = ld("out_judge/records.part*.jsonl"), ld("out_judge2/dec.part*.jsonl"), ld("out_judge2/edit.part*.jsonl")
QC = ld("out_qcover/records.part*.jsonl")
ALL = [i for i in items if i in E2 and i in G and i in H and i in O and i in Q and i in J]
RIGHT = [i for i in ALL if items[i]["base_right"]]; WRONG = [i for i in ALL if not items[i]["base_right"]]
P = print
golds = lambda i: [items[i]["r"]["answer"]] + list(items[i]["r"].get("answer_aliases") or [])
draft_s = lambda i: items[i]["g"]["final"]
def right(i, a):
    if a is None: return False
    return items[i]["base_right"] if m0.norm(a) == m0.norm(draft_s(i)) else bool(m0.correct(a, golds(i))[0])
def agree(x, y):
    if x is None or y is None: return False
    nx, ny = m0.norm(x), m0.norm(y)
    if not nx or not ny: return False
    return nx == ny or bool(m0.correct(x, [y])[0]) or bool(m0.correct(y, [x])[0])
paras = lambda i: items[i]["r"]["paragraphs"]
sup = lambda i, k: bool(paras(i)[k]["is_supporting"])
ptxt = lambda i, k: paras(i)[k]["title"] + " " + paras(i)[k]["paragraph_text"]
inc = lambda a, t: bool(a) and bool(m0.norm(a)) and f" {m0.norm(a)} " in f" {m0.norm(t)} "
adec = lambda i: E2[i].get("a_dec")
REF = re.compile(r"not (specif|mention|provide|state|contain|includ|given|clear|identif|possible|enough)|cannot|can't|no (information|mention|document)|unknown|unable|insufficient|does not|do not|doesn't", re.I)
refusal = lambda a: bool(a) and bool(REF.search(a))

# ---- routes: name -> {item -> answer or None}
ROUTES = collections.OrderedDict()
ROUTES["decomposition (a_dec)"] = {i: adec(i) for i in ALL}
for nm, R in (("global", G), ("o2heads", H), ("outlier", O), ("qboost", Q)):
    for arm in next(iter(R.values()))["arms"]:
        ROUTES[f"{nm} | {arm}"] = {i: R[i]["arms"][arm]["answer"] for i in ALL}
for arm in next(iter(J.values()))["arms"]:
    if "gold" in arm: continue
    ROUTES[f"judge | {arm}"] = {i: J[i]["arms"][arm]["answer"] for i in ALL}
for arm in next(iter(E2.values()))["arms"]:
    if "gold" in arm: continue
    ROUTES[f"judge2 | {arm}"] = {i: E2[i]["arms"][arm].get("edited") for i in ALL}
FAM = lambda r: r.split(" | ")[0]
EDIT = [r for r in ROUTES if r != "decomposition (a_dec)"]
POWER = "judge2 | ungated"

P(f"items {len(ALL)} (right {len(RIGHT)}, wrong {len(WRONG)}); routes {len(ROUTES)} ({len(EDIT)} edit arms, all label-free)\n")

P("## 1. Each route as a stand-alone answerer and as a proposal generator\n")
P("'changes' = answer differs from the draft (not in agreement with it). fixable = wrong items where the route's answer is right; exposed = right items where the route's answer differs and is wrong.\n")
P("| route | answers right /254 | changes on right | exposed (right -> wrong) | changes on wrong | fixable (wrong -> right) | precision of a change |\n|---|---|---|---|---|---|---|")
def row(r):
    A = ROUTES[r]
    cr = [i for i in RIGHT if A[i] is not None and not agree(A[i], draft_s(i))]
    cw = [i for i in WRONG if A[i] is not None and not agree(A[i], draft_s(i))]
    ex = [i for i in cr if not right(i, A[i])]; fx = [i for i in WRONG if right(i, A[i])]
    tot = sum(right(i, A[i]) if A[i] is not None else False for i in ALL)
    return tot, len(cr), len(ex), len(cw), len(fx)
show = ["decomposition (a_dec)", POWER, "judge2 | hop judge, both gated", "global | o2 l0.3 attn", "global | o3 t1 attn", "o2heads | o2 l0.3 | 64 heads",
        "outlier | hard z3.5", "qboost | question x3", "judge | context judge, both gated"]
for r in show:
    if r not in ROUTES: continue
    t, a, b, c, d = row(r)
    P(f"| {r} | {t} | {a} | {b} | {c} | {d} | {d}/{b + d} = {d / max(1, b + d):.2f} |")
P(f"| draft | {len(RIGHT)} | | | | | |")

P("\n## 2. Oracle arbiter ceiling by pool (pick the right candidate whenever the pool holds one)\n")
P("| pool | wrong items with a right candidate | right items with a wrong alternative (exposure) | break-even arbiter accuracy B/(F+B) | net at accuracy 0.7 / 0.8 / 0.9 |\n|---|---|---|---|---|")
def pool(rs):
    F = [i for i in WRONG if any(right(i, ROUTES[r][i]) for r in rs)]
    B = [i for i in RIGHT if any(ROUTES[r][i] is not None and not agree(ROUTES[r][i], draft_s(i)) and not right(i, ROUTES[r][i]) for r in rs)]
    return F, B
POOLS = [("draft + decomposition", ["decomposition (a_dec)"]), ("draft + ungated power edit", [POWER]),
         ("draft + decomposition + ungated power edit", ["decomposition (a_dec)", POWER]),
         ("draft + all stored edit arms", EDIT), ("draft + decomposition + all stored edit arms", list(ROUTES))]
for nm, rs in POOLS:
    F, B = pool(rs); f, b = len(F), len(B)
    P(f"| {nm} | {f} | {b} | {b / max(1, f + b):.2f} | " + " / ".join(f"{f * p - b * (1 - p):+.1f}" for p in (0.7, 0.8, 0.9)) + " |")
P("\n(net at accuracy p = F*p - B*(1-p): one decisive pair per item, same accuracy on both kinds; a crude guide, not a prediction.)")
P("\nBy cause, wrong items with a right candidate:")
P("| cause | n | decomposition | ungated power edit | either | any stored route |\n|---|---|---|---|---|---|")
bc = collections.defaultdict(list)
for i in WRONG:
    c = items[i]["cause"]
    c = "overshadowing (confirmed or K5 stands)" if (items[i]["confirmed"] or items[i]["loose_stands"]) else c
    bc[c].append(i)
for c, ii in sorted(bc.items(), key=lambda kv: -len(kv[1])):
    f = lambda rs: sum(any(right(i, ROUTES[r][i]) for r in rs) for i in ii)
    P(f"| {c} | {len(ii)} | {f(['decomposition (a_dec)'])} | {f([POWER])} | {f(['decomposition (a_dec)', POWER])} | {f(list(ROUTES))} |")

P("\n## 3. Draft vs decomposition answer, by form of the decomposition answer\n")
P("| a_dec form | right items | of which a_dec right | wrong items | of which a_dec right |\n|---|---|---|---|---|")
def form(i):
    a = adec(i)
    if a is None: return "missing, hit 256 tokens" if D2[i].get("n_tok", 0) >= 256 else "missing, stopped early"
    if agree(a, draft_s(i)): return "agrees with draft"
    if refusal(a): return "differs: refusal / not specified"
    if len(m0.norm(a).split()) > 8: return "differs: long sentence (>8 words)"
    return "differs: short answer"
fc = collections.defaultdict(lambda: [0, 0, 0, 0])
for i in ALL:
    f = form(i); k = 0 if i in RIGHT else 2
    fc[f][k] += 1; fc[f][k + 1] += right(i, adec(i))
for f, v in sorted(fc.items()):
    P(f"| {f} | {v[0]} | {v[1]} | {v[2]} | {v[3]} |")
DIS = [i for i in ALL if form(i).startswith("differs")]
SHORT = [i for i in ALL if form(i) == "differs: short answer"]
dec_pairs = lambda ii: ([i for i in ii if i in WRONG and right(i, adec(i))], [i for i in ii if i in RIGHT and not right(i, adec(i))])
F1, B1 = dec_pairs(DIS)
P(f"\ndisagreement set {len(DIS)}: decisive pairs = {len(F1)} (draft wrong, a_dec right) + {len(B1)} (draft right, a_dec wrong); "
  f"neither right {sum(1 for i in DIS if i in WRONG and not right(i, adec(i)))}; both right {sum(1 for i in DIS if i in RIGHT and right(i, adec(i)))}")

P("\n## 4. Consensus as the arbiter: switch to a_dec only when independent edit arms reach the same answer\n")
P("votes = number of the label-free stored edit arms whose answer agrees with a_dec (a_dec differs from the draft).\n")
votes = {i: sum(agree(ROUTES[r][i], adec(i)) for r in EDIT) for i in DIS}
famv = {i: len({FAM(r) for r in EDIT if agree(ROUTES[r][i], adec(i))}) for i in DIS}
P("| rule | switches on right | broken | switches on wrong | fixed | net |\n|---|---|---|---|---|---|")
def rule(nm, ok):
    sr = [i for i in DIS if i in RIGHT and ok(i)]; sw = [i for i in DIS if i in WRONG and ok(i)]
    b = sum(not right(i, adec(i)) for i in sr); f = sum(right(i, adec(i)) for i in sw)
    P(f"| {nm} | {len(sr)} | {b} | {len(sw)} | {f} | {f - b:+d} |")
rule("always switch to a_dec when it differs", lambda i: True)
rule("... when a_dec is a short answer (no refusal, <= 8 words)", lambda i: i in SHORT)
for k in (1, 2, 3, 5, 8):
    rule(f"a_dec confirmed by >= {k} edit arms", lambda i, k=k: votes[i] >= k)
for k in (2, 3):
    rule(f"a_dec confirmed by arms from >= {k} run families", lambda i, k=k: famv[i] >= k)
rule("a_dec confirmed by the ungated power edit", lambda i: agree(ROUTES[POWER][i], adec(i)))
P("\nWithout decomposition: switch to the plurality answer of the edit arms when it differs from the draft")
P("| rule | switches on right | broken | switches on wrong | fixed | net |\n|---|---|---|---|---|---|")
def plurality(i):
    cl = []
    for r in EDIT:
        a = ROUTES[r][i]
        if a is None or refusal(a): continue
        for c in cl:
            if agree(a, c[0]): c[1] += 1; break
        else: cl.append([a, 1])
    if not cl: return None, 0, 0
    cl.sort(key=lambda c: -c[1]); nd = sum(c[1] for c in cl if agree(c[0], draft_s(i)))
    alt = [c for c in cl if not agree(c[0], draft_s(i))]
    return (alt[0][0], alt[0][1], nd) if alt else (None, 0, nd)
PL = {i: plurality(i) for i in ALL}
for k in (5, 10, 15, 20):
    sr = [i for i in RIGHT if PL[i][1] >= k and PL[i][1] > PL[i][2]]; sw = [i for i in WRONG if PL[i][1] >= k and PL[i][1] > PL[i][2]]
    b = sum(not right(i, PL[i][0]) for i in sr); f = sum(right(i, PL[i][0]) for i in sw)
    P(f"| top alternative has >= {k} arms and more arms than the draft | {len(sr)} | {b} | {len(sw)} | {f} | {f - b:+d} |")

P("\n## 5. Stored label-free signals as arbiters on the decisive draft-vs-a_dec pairs\n")
P(f"decisive pairs: {len(F1)} where a_dec is right and the draft wrong, {len(B1)} where the draft is right and a_dec wrong. "
  "An arbiter scores 'prefer a_dec'; 2AFC-style accuracy = AUC of that score (a_dec-right pairs above draft-right pairs).\n")
def auc(f, pos, neg):
    a, b = np.array([f(i) for i in pos], float), np.array([f(i) for i in neg], float)
    return float(np.mean([(x > b).mean() + 0.5 * (x == b).mean() for x in a]))
def boot(f, pos, neg, n=2000, seed=0):
    rng = np.random.default_rng(seed); a, b = np.array([f(i) for i in pos], float), np.array([f(i) for i in neg], float); out = []
    for _ in range(n):
        x, y = rng.choice(a, len(a)), rng.choice(b, len(b))
        out.append(np.mean([(v > y).mean() + 0.5 * (v == y).mean() for v in x]))
    return np.percentile(out, [2.5, 97.5])
ctx = lambda i: np.array(J[i]["judge"]["context"])
def jsup(i, a):   # best in-context judge score among paragraphs that contain the answer string
    s = [ctx(i)[k] for k in range(len(paras(i))) if inc(a, ptxt(i, k))]
    return max(s) if s else 0.0
steps = lambda i: (D2[i].get("steps") if isinstance(D2[i].get("steps"), str) else D2[i].get("text", "")) or ""
qmin = lambda i: min([u["r_all"] for u in QC[i]["units"]], default=0.0) if i in QC else 0.0
SIG = collections.OrderedDict([
    ("minus draft log p (less confident draft -> prefer a_dec)", lambda i: -Q[i]["plain"].get("lp_draft", 0.0)),
    ("minus question coverage q_min of the draft", lambda i: -qmin(i)),
    ("a_dec string occurs in a document, draft string does not", lambda i: float(any(inc(adec(i), ptxt(i, k)) for k in range(len(paras(i))))) - float(any(inc(draft_s(i), ptxt(i, k)) for k in range(len(paras(i)))))),
    ("judge score of best paragraph holding a_dec minus that of the draft", lambda i: jsup(i, adec(i)) - jsup(i, draft_s(i))),
    ("draft appears inside the model's own decomposition steps (as an intermediate)", lambda i: float(inc(draft_s(i), steps(i)))),
    ("number of edit arms agreeing with a_dec minus number agreeing with the draft", lambda i: sum(agree(ROUTES[r][i], adec(i)) for r in EDIT) - sum(agree(ROUTES[r][i], draft_s(i)) for r in EDIT)),
    ("number of edit arms agreeing with a_dec", lambda i: votes[i]),
])
P("| signal (higher = prefer a_dec) | AUC on decisive pairs | 95% interval |\n|---|---|---|")
for nm, f in SIG.items():
    lo, hi = boot(f, F1, B1)
    P(f"| {nm} | {auc(f, F1, B1):.3f} | {lo:.3f} to {hi:.3f} |")

P("\n## 6. The in-context paragraph judge as an evidence selector (for a pruned-context rerun)\n")
C = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(HERE, "out_m0_olmo", "cause.jsonl"))}
t1 = lambda i: bool(C[i]["t1"]["right"])
P(f"gold supporting paragraphs only (stored evidence-only rerun, an oracle): right on {sum(t1(i) for i in RIGHT)}/{len(RIGHT)} right items and "
  f"{sum(t1(i) for i in WRONG)}/{len(WRONG)} wrong items -> {sum(t1(i) for i in WRONG)} fixed, {sum(not t1(i) for i in RIGHT)} broken\n")
P("| keep top-k by judge score | all supporting kept: right items | wrong items | mean supporting recall | wrong items with all supporting kept AND evidence-only rerun right |\n|---|---|---|---|---|")
def keep(i, k):
    order = np.argsort(-ctx(i))[:k]; s = [j for j in range(len(paras(i))) if sup(i, j)]
    return sum(j in order for j in s), len(s)
for k in (2, 3, 4, 5, 6, 8, 10):
    full = lambda ii: sum(keep(i, k)[0] == keep(i, k)[1] for i in ii)
    rec = np.mean([keep(i, k)[0] / keep(i, k)[1] for i in ALL])
    P(f"| {k} | {full(RIGHT)}/{len(RIGHT)} | {full(WRONG)}/{len(WRONG)} | {rec:.2f} | {sum(keep(i, k)[0] == keep(i, k)[1] and t1(i) for i in WRONG)} |")
P("\n| keep paragraphs with judge >= t | mean kept | all supporting kept: right items | wrong items | wrong items with all supporting kept AND evidence-only right |\n|---|---|---|---|---|")
for t in (0.5, 0.3, 0.2, 0.1, 0.05):
    kept = lambda i: [j for j in range(len(paras(i))) if ctx(i)[j] >= t]
    fullk = lambda i: all(j in kept(i) for j in range(len(paras(i))) if sup(i, j))
    P(f"| {t} | {np.mean([len(kept(i)) for i in ALL]):.1f} | {sum(fullk(i) for i in RIGHT)}/{len(RIGHT)} | {sum(fullk(i) for i in WRONG)}/{len(WRONG)} | {sum(fullk(i) and t1(i) for i in WRONG)} |")
hops = lambda i: sum(sup(i, j) for j in range(len(paras(i))))
P("\nsupporting paragraphs per item: " + ", ".join(f"{h}: {n}" for h, n in sorted(collections.Counter(hops(i) for i in ALL).items())))
