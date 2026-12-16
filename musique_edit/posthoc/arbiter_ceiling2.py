"""Offline, exploratory (post hoc, 2026-12-16), part 2: decomposition citations as an evidence selector, reliance
concentration as a right/wrong signal, the gold-evidence answer as a third route, and the decisive pairs listed."""
import collections, glob, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import m0_baseline as m0, m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
O, Q, J, D2, E2 = ld("out_outlier/records.part*.jsonl"), ld("out_qboost/records.part*.jsonl"), ld("out_judge/records.part*.jsonl"), ld("out_judge2/dec.part*.jsonl"), ld("out_judge2/edit.part*.jsonl")
C = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(HERE, "out_m0_olmo", "cause.jsonl"))}
ALL = [i for i in items if i in E2 and i in O and i in J]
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
sup = lambda i, k: bool(paras(i)[k]["is_supporting"]); S = lambda i: {k for k in range(len(paras(i))) if sup(i, k)}
adec = lambda i: E2[i].get("a_dec")
def auc(f, pos, neg):
    a, b = np.array([f(i) for i in pos], float), np.array([f(i) for i in neg], float)
    return float(np.mean([(x > b).mean() + 0.5 * (x == b).mean() for x in a]))
REF = re.compile(r"not (specif|mention|provide|state|contain|includ|given|clear|identif|possible|enough)|cannot|can't|no (information|mention|document)|unknown|unable|insufficient|does not|do not|doesn't", re.I)

P("## A. Documents the decomposition cites, as an evidence selector\n")
cite = lambda i: {int(n) - 1 for n in re.findall(r"Documents?\s+(\d+)", D2[i].get("text", "")) if 0 < int(n) <= len(paras(i))} | \
                 {int(n) - 1 for m in re.findall(r"Documents?\s+((?:\d+(?:,\s*|\s+and\s+))+\d+)", D2[i].get("text", "")) for n in re.findall(r"\d+", m) if 0 < int(n) <= len(paras(i))}
P("| items | n | mean cited | all supporting cited | cited = supporting exactly | mean supporting recall | mean precision | no citation |\n|---|---|---|---|---|---|---|---|")
for nm, ii in (("right", RIGHT), ("wrong", WRONG), ("all", ALL), ("has a final answer", [i for i in ALL if adec(i)]), ("truncated, no final answer", [i for i in ALL if not adec(i)])):
    c = {i: cite(i) for i in ii}
    P(f"| {nm} | {len(ii)} | {np.mean([len(c[i]) for i in ii]):.1f} | {sum(S(i) <= c[i] for i in ii)} | {sum(S(i) == c[i] for i in ii)} | "
      f"{np.mean([len(S(i) & c[i]) / len(S(i)) for i in ii]):.2f} | {np.mean([len(S(i) & c[i]) / len(c[i]) for i in ii if c[i]]):.2f} | {sum(not c[i] for i in ii)} |")
t1 = lambda i: bool(C[i]["t1"]["right"]); t1a = lambda i: C[i]["t1"]["answer"]
full = [i for i in ALL if S(i) <= cite(i)]
P(f"\nitems whose citations cover every supporting paragraph: {len(full)} ({sum(i in RIGHT for i in full)} right, {sum(i in WRONG for i in full)} wrong); "
  f"on them the gold-evidence answer (oracle stand-in for 're-read only the cited documents') is right on {sum(t1(i) for i in full if i in RIGHT)} right and {sum(t1(i) for i in full if i in WRONG)} wrong items")
P(f"for comparison, in-context paragraph judge top-k covers every supporting paragraph: " + ", ".join(
    f"k={k}: {sum(S(i) <= set(np.argsort(-np.array(J[i]['judge']['context']))[:k].tolist()) for i in ALL)}" for k in (3, 4, 5, 8)))
P(f"union of citations and judge top-3 covers every supporting paragraph on {sum(S(i) <= (cite(i) | set(np.argsort(-np.array(J[i]['judge']['context']))[:3].tolist())) for i in ALL)} "
  f"items, mean size {np.mean([len(cite(i) | set(np.argsort(-np.array(J[i]['judge']['context']))[:3].tolist())) for i in ALL]):.1f}")

P("\n## B. Three answers per item: draft, decomposition, gold-evidence rerun (oracle evidence; shows what agreement between a reasoning route and a clean-context route would buy)\n")
P("| pattern | right items | wrong items | of the wrong items: evidence answer right | a_dec right |\n|---|---|---|---|---|")
def pat(i):
    a, e, d = adec(i), t1a(i), draft_s(i)
    if a is None: return "no a_dec; evidence answer " + ("= draft" if agree(e, d) else "differs from draft")
    return ("a_dec = draft" if agree(a, d) else "a_dec differs") + "; evidence answer " + ("= draft" if agree(e, d) else ("= a_dec" if agree(e, a) else "differs from both")) if not agree(a, d) else \
           "a_dec = draft; evidence answer " + ("= draft" if agree(e, d) else "differs")
pc = collections.defaultdict(lambda: [0, 0, 0, 0])
for i in ALL:
    p = pat(i); pc[p][0 if i in RIGHT else 1] += 1
    if i in WRONG: pc[p][2] += t1(i); pc[p][3] += right(i, adec(i))
for p, v in sorted(pc.items()): P(f"| {p} | {v[0]} | {v[1]} | {v[2]} | {v[3]} |")
P("\nRules using the oracle-evidence answer e (upper bounds for a pruned-context route):")
P("| rule | broken | fixed | net |\n|---|---|---|---|")
def rule(nm, pick):
    b = sum(not right(i, pick(i)) for i in RIGHT); f = sum(right(i, pick(i)) for i in WRONG); P(f"| {nm} | {b} | {f} | {f - b:+d} |")
rule("always take e", t1a)
rule("take e only when e agrees with a_dec, else draft", lambda i: t1a(i) if agree(t1a(i), adec(i)) else draft_s(i))
rule("majority of {draft, a_dec, e}; draft if no two agree", lambda i: draft_s(i) if (agree(draft_s(i), adec(i)) or agree(draft_s(i), t1a(i))) else (t1a(i) if agree(t1a(i), adec(i)) else draft_s(i)))

P("\n## C. Does a right answer rest on more paragraphs than a wrong one? (paragraph two-way reliance r and robust z of the draft, out_outlier)\n")
r = lambda i: np.array(O[i]["r"]); z = lambda i: np.array(O[i]["z"])
srt = lambda v: np.sort(v)[::-1]
FE = collections.OrderedDict([
    ("largest r", lambda i: srt(r(i))[0]), ("second largest r", lambda i: srt(r(i))[1]), ("second / largest r", lambda i: srt(r(i))[1] / max(1e-6, srt(r(i))[0])),
    ("number of paragraphs with z >= 2", lambda i: (z(i) >= 2).sum()), ("number with z >= 3.5", lambda i: (z(i) >= 3.5).sum()),
    ("participation ratio of positive r", lambda i: (lambda p: (p.sum() ** 2) / max(1e-12, (p ** 2).sum()))(np.clip(r(i), 0, None))),
    ("sum of positive r", lambda i: np.clip(r(i), 0, None).sum()),
    ("r mass on paragraphs holding the draft string / total positive r", lambda i: (lambda p, m: (p * m).sum() / max(1e-9, p.sum()))(np.clip(r(i), 0, None), np.array([float(f" {m0.norm(draft_s(i))} " in f" {m0.norm(paras(i)[k]['title'] + ' ' + paras(i)[k]['paragraph_text'])} ") for k in range(len(paras(i)))]))),
    ("number of paragraphs holding the draft string", lambda i: sum(f" {m0.norm(draft_s(i))} " in f" {m0.norm(paras(i)[k]['title'] + ' ' + paras(i)[k]['paragraph_text'])} " for k in range(len(paras(i))))),
])
P("| feature | AUC (right above wrong) | median right | median wrong |\n|---|---|---|---|")
for nm, f in FE.items():
    P(f"| {nm} | {auc(f, RIGHT, WRONG):.3f} | {np.median([f(i) for i in RIGHT]):.3f} | {np.median([f(i) for i in WRONG]):.3f} |")
P(f"\noracle check of the premise: reliance mass on supporting paragraphs / total positive r: median right {np.median([np.clip(r(i),0,None)[sorted(S(i))].sum() / max(1e-9, np.clip(r(i),0,None).sum()) for i in RIGHT]):.2f}, "
  f"wrong {np.median([np.clip(r(i),0,None)[sorted(S(i))].sum() / max(1e-9, np.clip(r(i),0,None).sum()) for i in WRONG]):.2f}; "
  f"supporting paragraphs with z >= 2: right {np.mean([(z(i)[sorted(S(i))] >= 2).mean() for i in RIGHT]):.2f}, wrong {np.mean([(z(i)[sorted(S(i))] >= 2).mean() for i in WRONG]):.2f}")

P("\n## D. Decisive draft-vs-decomposition pairs\n")
DIS = [i for i in ALL if adec(i) and not agree(adec(i), draft_s(i))]
for nm, ii in (("draft RIGHT, a_dec wrong", [i for i in DIS if i in RIGHT and not right(i, adec(i))]), ("draft wrong, a_dec RIGHT", [i for i in DIS if i in WRONG and right(i, adec(i))])):
    P(f"### {nm} ({len(ii)})\n")
    for i in ii:
        P(f"- [{items[i]['cause']}] Q: {items[i]['r']['question']} | gold: {items[i]['r']['answer']} | draft: {draft_s(i)[:70]} | a_dec: {(adec(i) or '')[:110]} | evidence-only: {t1a(i)[:50]}")
    P("")
