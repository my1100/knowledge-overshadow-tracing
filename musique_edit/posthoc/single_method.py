"""Offline: (1) gold-vs-draft gap under the plain model; (2) answers along the option-2 strength path; (3) margin movement."""
import collections, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import m0_baseline as m0, m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
Gl, Cb, Fi = ld("out_global/records.part*.jsonl"), ld("out_combo/records*.jsonl"), ld("out_filter/records.part*.jsonl")
W = list(Cb)
def st(i, a):
    if m0.norm(a) == m0.norm(items[i]["g"]["final"]): return "unchanged"
    return "fixed" if m0.correct(a, [items[i]["r"]["answer"]] + list(items[i]["r"].get("answer_aliases") or []))[0] else "changed"
def grp(it):
    if it["confirmed"] or it["loose_stands"] or it["cause"] in ("overshadowing by a distractor", "other"): return "overshadowing set"
    return it["cause"]
P = print
P("## 1. Gap between gold and draft under the unedited model (teacher-forced log p(gold) - log p(draft), nats)\n")
pm = {i: Cb[i]["plain"]["margin"] for i in W}
P("| group | items | median gap | gap > -2 | gap > -5 | gap > -10 |\n|---|---|---|---|---|---|")
for g in ("overshadowing set", "stopped short", "cannot use the evidence", "all"):
    ii = [i for i in W if g == "all" or grp(items[i]) == g]
    v = np.array([pm[i] for i in ii])
    P(f"| {g} | {len(ii)} | {np.median(v):.1f} | {(v > -2).sum()} | {(v > -5).sum()} | {(v > -10).sum()} |")
P("\nNote: the gap compares whole answer strings, so a long gold string is penalised for its length.\n")
P("## 2. How far each arm moves the gap, and whether the gold overtakes the draft in probability (gap > 0 under the edit)\n")
P("| arm | median gap change | items with gap > 0 under the edit | of those, answer actually right | fixed (answer) |\n|---|---|---|---|---|")
for name, R, arm in (("option 2 λ0.1", Gl, "o2 l0.1 attn"), ("option 2 λ0.3", Gl, "o2 l0.3 attn"), ("option 2 λ1", Gl, "o2 l1 attn"),
                     ("clause outlier additive", Cb, "outlier | 64 heads | additive"), ("clause outlier power", Cb, "outlier | 64 heads | power")):
    d = [R[i]["arms"][arm]["margin"] - R[i]["plain"]["margin"] for i in W]
    pos = [i for i in W if R[i]["arms"][arm]["margin"] > 0]
    P(f"| {name} | {np.median(d):+.1f} | {len(pos)} | {sum(st(i, R[i]['arms'][arm]['answer']) == 'fixed' for i in pos)} | "
      f"{sum(st(i, R[i]['arms'][arm]['answer']) == 'fixed' for i in W)} |")
P("\n## 3. Answers along the option-2 strength path (λ 0.1 -> 0.3 -> 1; attention, all heads)\n")
path = lambda i: [st(i, Gl[i]["arms"][f"o2 l{l} attn"]["answer"]) for l in ("0.1", "0.3", "1")]
c = collections.Counter(" -> ".join(path(i)) for i in W)
for k, v in c.most_common():
    P(f"- {k}: {v}")
ans = lambda i, l: m0.norm(Gl[i]["arms"][f"o2 l{l} attn"]["answer"])
d0 = lambda i: m0.norm(items[i]["g"]["final"])
def rule(name, pick):
    n = r = 0
    for i in W:
        a = pick(i)
        if a is not None and a != d0(i):
            n += 1; r += m0.correct(a, [items[i]["r"]["answer"]] + list(items[i]["r"].get("answer_aliases") or []))[0]
    P(f"| {name} | {n} | {r} | {r / max(1, n):.0%} |")
P("\n| rule on the path | changed answers | right | precision |\n|---|---|---|---|")
first = lambda i: next((ans(i, l) for l in ("0.1", "0.3", "1") if ans(i, l) != d0(i)), None)
rule("first answer that replaces the draft", first)
rule("answer at the strongest edit (λ1)", lambda i: ans(i, "1"))
rule("first replacement, only if it persists to the next λ", lambda i: next((ans(i, a) for a, b in (("0.1", "0.3"), ("0.3", "1")) if ans(i, a) != d0(i) and ans(i, a) == ans(i, b)), None))
rule("same new answer at all three λ", lambda i: ans(i, "1") if ans(i, "0.1") == ans(i, "0.3") == ans(i, "1") else None)
rule("new at λ0.3 and λ1, draft at λ0.1", lambda i: ans(i, "1") if ans(i, "0.1") == d0(i) and ans(i, "0.3") == ans(i, "1") else None)
anyp = sum(any(s == "fixed" for s in path(i)) for i in W)
P(f"\nGold appears somewhere on the three-point path for {anyp} items; distinct new answers on the path per item: median "
  f"{int(np.median([len({ans(i, l) for l in ('0.1', '0.3', '1')} - {d0(i)}) for i in W]))}.")
