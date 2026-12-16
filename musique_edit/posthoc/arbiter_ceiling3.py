"""Offline, exploratory (post hoc, 2026-12-16), part 3: where a wrong draft's source paragraph ranks under the judge,
evidence-only outcome by cause, and the shape of the candidate pairs an arbiter would have to score."""
import collections, glob, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import m0_baseline as m0, m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
J, E2 = ld("out_judge/records.part*.jsonl"), ld("out_judge2/edit.part*.jsonl")
C = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(HERE, "out_m0_olmo", "cause.jsonl"))}
ALL = [i for i in items if i in E2 and i in J]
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
paras = lambda i: items[i]["r"]["paragraphs"]; n = lambda i: len(paras(i))
sup = lambda i, k: bool(paras(i)[k]["is_supporting"])
ptxt = lambda i, k: paras(i)[k]["title"] + " " + paras(i)[k]["paragraph_text"]
inc = lambda a, t: bool(a) and bool(m0.norm(a)) and f" {m0.norm(a)} " in f" {m0.norm(t)} "
ctx = lambda i: np.array(J[i]["judge"]["context"])
rank = lambda i, k: int((ctx(i) > ctx(i)[k]).sum()) + 1
t1 = lambda i: bool(C[i]["t1"]["right"])
cause = lambda i: "overshadowing (confirmed or K5 stands)" if (items[i]["confirmed"] or items[i]["loose_stands"]) else items[i]["cause"]

P("## E. Where does a wrong draft come from, and would judge-based pruning remove that paragraph?\n")
src = collections.Counter(); rk = []
for i in WRONG:
    hs = [k for k in range(n(i)) if inc(draft_s(i), ptxt(i, k))]
    if not hs: src["draft string in no paragraph (sentence, refusal, or composed)"] += 1; continue
    if any(sup(i, k) for k in hs) and not any(not sup(i, k) for k in hs): src["only in supporting paragraphs"] += 1
    elif any(sup(i, k) for k in hs): src["in both supporting and non-supporting"] += 1
    else:
        src["only in non-supporting paragraphs"] += 1; rk.append((i, min(rank(i, k) for k in hs), max(ctx(i)[k] for k in hs)))
for k, v in src.most_common(): P(f"- {k}: {v}")
P(f"\nwrong drafts found only in non-supporting paragraphs: {len(rk)}. Best judge rank of such a paragraph: " +
  ", ".join(f"top-{k}: {sum(r <= k for _, r, _ in rk)}" for k in (1, 2, 3, 5, 8, 10)) + f"; judge >= 0.5: {sum(s >= 0.5 for *_, s in rk)}, >= 0.1: {sum(s >= 0.1 for *_, s in rk)}")
P(f"of these {len(rk)}, evidence-only rerun right: {sum(t1(i) for i, *_ in rk)}; with the source paragraph outside judge top-5: {sum(r > 5 for _, r, _ in rk)}, "
  f"outside top-5 AND all supporting inside top-5: {sum(r > 5 and all(rank(i, k) <= 5 for k in range(n(i)) if sup(i, k)) for i, r, _ in rk)}")

P("\n## F. Evidence-only rerun (gold supporting paragraphs, text deletion) by cause\n")
P("| cause | n | evidence-only right |\n|---|---|---|")
bc = collections.defaultdict(list)
for i in WRONG: bc[cause(i)].append(i)
for c, ii in sorted(bc.items(), key=lambda kv: -len(kv[1])): P(f"| {c} | {len(ii)} | {sum(t1(i) for i in ii)} |")
P(f"| right items | {len(RIGHT)} | {sum(t1(i) for i in RIGHT)} |")

P("\n## G. Shape of the pairs an arbiter would score\n")
words = lambda a: len(m0.norm(a).split())
qw = lambda i: set(m0.norm(items[i]["r"]["question"]).split())
ov = lambda i, a: (lambda w: len([x for x in w if x in qw(i)]) / max(1, len(w)))(m0.norm(a).split())
for nm, get in (("decomposition answer", lambda i: E2[i].get("a_dec")), ("ungated power edit answer", lambda i: E2[i]["arms"]["ungated"].get("edited"))):
    dis = [i for i in ALL if get(i) and not agree(get(i), draft_s(i))]
    F = [i for i in dis if i in WRONG and right(i, get(i))]; B = [i for i in dis if i in RIGHT and not right(i, get(i))]
    P(f"- {nm}: differs from draft on {len(dis)}; decisive pairs {len(F)} (alternative right) + {len(B)} (draft right); "
      f"alternative longer than 8 words: {sum(words(get(i)) > 8 for i in F)} + {sum(words(get(i)) > 8 for i in B)}; "
      f"median share of the alternative's words that also occur in the question: {np.median([ov(i, get(i)) for i in F]):.2f} / {np.median([ov(i, get(i)) for i in B]):.2f}; "
      f"draft longer than 8 words: {sum(words(draft_s(i)) > 8 for i in F)} + {sum(words(draft_s(i)) > 8 for i in B)}")
P(f"- drafts longer than 8 words: right {sum(words(draft_s(i)) > 8 for i in RIGHT)}, wrong {sum(words(draft_s(i)) > 8 for i in WRONG)}")
P(f"- gold vs wrong draft pairs: {len(WRONG)}; gold answer string present in a supporting paragraph: {sum(any(inc(g, ptxt(i, k)) for g in golds(i) for k in range(n(i)) if sup(i, k)) for i in WRONG)}")
