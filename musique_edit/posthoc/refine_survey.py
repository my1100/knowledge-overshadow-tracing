"""Offline survey for the refinement discussion: every stored arm on the 128 wrong items, ceilings by cause, and
gold-free signals for choosing what to amplify."""
import collections, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import m8_olmo_combo as C8, m6_olmo_target as M6, m0_baseline as m0, m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
RUNS = {"combo": ld("out_combo/records*.jsonl"), "strength": ld("out_strength/records.part*.jsonl"),
        "amprules": ld("out_amprules/records.part*.jsonl"), "global": ld("out_global/records.part*.jsonl"),
        "o2heads": ld("out_o2heads/records.part*.jsonl")}
S, C = C8.signals(), M6.stored()
W = [i for i in RUNS["combo"]]
P = print
def st(i, a):
    it = items[i]
    if m0.norm(a) == m0.norm(it["g"]["final"]):
        return "unchanged"
    return "fixed" if m0.correct(a, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0] else "changed"
inc = lambda a, t: bool(m0.norm(a)) and m0.norm(a) in m0.norm(t)
P("## 1. Every stored arm on the 128 wrong items (fixed / changed, still wrong / unchanged; right per changed answer)\n")
rows = []
for run, R in RUNS.items():
    for arm in next(iter(R.values()))["arms"]:
        c = collections.Counter(st(i, R[i]["arms"][arm]["answer"]) for i in W if i in R and arm in R[i]["arms"])
        rows.append((run, arm, c["fixed"], c["changed"], c["unchanged"]))
P("| run | arm | fixed | changed | unchanged | precision |\n|---|---|---|---|---|---|")
for run, arm, f, ch, u in sorted(rows, key=lambda x: (-x[2] / max(1, x[2] + x[3]))):
    if run == "combo" and "256" in arm:
        continue
    P(f"| {run} | {arm} | {f} | {ch} | {u} | {f / max(1, f + ch):.0%} |")
P("\n## 2. Ceiling by cause label: items fixed by at least one stored arm\n")
groups = ["confirmed overshadowing", "other overshadowing (K5 stands)", "stopped short", "cannot use the evidence", "other", "perturbation"]
def grp(it):
    if it["confirmed"]:
        return groups[0]
    if it["loose_stands"] or it["cause"] == "overshadowing by a distractor":
        return groups[1]
    return it["cause"]
anyfix = {i: any(st(i, R[i]["arms"][a]["answer"]) == "fixed" for R in RUNS.values() if i in R for a in R[i]["arms"]) for i in W}
outl = {i: st(i, RUNS["combo"][i]["arms"]["outlier | 64 heads | power"]["answer"]) == "fixed" for i in W}
o2 = {i: st(i, RUNS["global"][i]["arms"]["o2 l1 attn"]["answer"]) == "fixed" for i in W}
P("| cause | items | fixed by any arm | by clause outlier 64 power | by option 2 λ1 |\n|---|---|---|---|---|")
for g in groups:
    ii = [i for i in W if grp(items[i]) == g]
    P(f"| {g} | {len(ii)} | {sum(anyfix[i] for i in ii)} | {sum(outl[i] for i in ii)} | {sum(o2[i] for i in ii)} |")
P(f"| all | {len(W)} | {sum(anyfix.values())} | {sum(outl.values())} | {sum(o2.values())} |")
for h in ("2hop", "3hop", "4hop"):
    ii = [i for i in W if i.startswith(h)]
    P(f"- {h}: {len(ii)} items, fixed by any arm {sum(anyfix[i] for i in ii)}, outlier {sum(outl[i] for i in ii)}, option 2 {sum(o2[i] for i in ii)}")
P("\n## 3. Gold-free signals for which outlier clause to amplify (share in a supporting paragraph)\n")
O2 = RUNS["o2heads"]
rowsA = []
for i in W:
    z = C8.robust_z([u["r"] for u in S[i]["units"]]); ps = items[i]["r"]["paragraphs"]; draft = items[i]["g"]["final"]
    sub = O2[i]["subject"] if O2[i]["subject_src"] == "selfq" else ""
    ptxt = [p["title"] + " " + p["paragraph_text"] for p in ps]
    ups = sorted([int(u) for u, (d, w) in RUNS["combo"][i]["sel"]["outlier"].items() if d == "up"], key=lambda u: z[u])
    dn_docs = {S[i]["units"][int(u)]["doc"] for u, (d, w) in RUNS["combo"][i]["sel"]["outlier"].items() if d == "down"}
    for k, u in enumerate(ups):
        un = S[i]["units"][u]; t = C[i]["classes"][u]["text"]
        rowsA.append(dict(i=i, sup=ps[un["doc"]]["is_supporting"], rank=k, z=float(z[u]),
                          p_draft=inc(draft, ptxt[un["doc"]]), c_draft=inc(draft, t),
                          p_sub=bool(sub) and inc(sub, ptxt[un["doc"]]), c_sub=bool(sub) and inc(sub, t), has_sub=bool(sub),
                          sub_is_draft=bool(sub) and m0.norm(sub) == m0.norm(draft), title=inc(ps[un["doc"]]["title"], items[i]["r"]["question"]),
                          dn_doc=un["doc"] in dn_docs, gold=any(inc(g, t) for g in [items[i]["r"]["answer"]])))
def row(name, xs):
    P(f"| {name} | {len(xs)} | {np.mean([x['sup'] for x in xs]):.0%} | {np.mean([x['gold'] for x in xs]):.0%} |" if xs else f"| {name} | 0 | - | - |")
P("| amplified clauses | n | in a supporting paragraph | contain the gold answer |\n|---|---|---|---|")
row("all", rowsA)
row("paragraph contains the draft answer", [x for x in rowsA if x["p_draft"]]); row("paragraph does not", [x for x in rowsA if not x["p_draft"]])
row("clause contains the draft answer", [x for x in rowsA if x["c_draft"]])
hs = [x for x in rowsA if x["has_sub"]]
row("paragraph contains the entity the model names (self-query with documents)", [x for x in hs if x["p_sub"]]); row("paragraph does not", [x for x in hs if not x["p_sub"]])
row("... and that entity is not the draft itself", [x for x in hs if x["p_sub"] and not x["sub_is_draft"]])
row("paragraph title appears in the question", [x for x in rowsA if x["title"]])
row("paragraph named entity AND rank 1", [x for x in hs if x["p_sub"] and x["rank"] == 0])
row("paragraph named entity AND no draft in paragraph", [x for x in hs if x["p_sub"] and not x["p_draft"]])
P("\nPrompt level (current arm outcome) by whether every amplified clause passes the filter 'paragraph contains the named entity':\n")
by = collections.defaultdict(list)
for x in rowsA:
    by[x["i"]].append(x)
for name, ok in (("every amplified clause passes", lambda xs: all(x["p_sub"] for x in xs)), ("some pass", lambda xs: any(x["p_sub"] for x in xs) and not all(x["p_sub"] for x in xs)), ("none passes", lambda xs: not any(x["p_sub"] for x in xs))):
    ii = [i for i, xs in by.items() if ok(xs)]
    c = collections.Counter(st(i, RUNS["combo"][i]["arms"]["outlier | 64 heads | power"]["answer"]) for i in ii)
    P(f"- {name}: {len(ii)} prompts, fixed {c['fixed']}, changed {c['changed']}, unchanged {c['unchanged']}")
P("\n## 4. Where the answer sits relative to the draft and the named entity (all 128 wrong items)\n")
P("| cause | items | draft answer appears in a supporting paragraph | gold paragraph contains the draft | gold paragraph contains the named entity | named entity = draft |\n|---|---|---|---|---|---|")
for g in groups + ["all"]:
    ii = [i for i in W if g == "all" or grp(items[i]) == g]
    a = b = c_ = d = 0
    for i in ii:
        ps = items[i]["r"]["paragraphs"]; draft = items[i]["g"]["final"]; gold = items[i]["r"]["answer"]
        sub = O2[i]["subject"] if O2[i]["subject_src"] == "selfq" else ""
        sup = [p["title"] + " " + p["paragraph_text"] for p in ps if p["is_supporting"]]
        gp = [t for t in sup if inc(gold, t)]
        a += any(inc(draft, t) for t in sup); b += any(inc(draft, t) for t in gp); c_ += bool(sub) and any(inc(sub, t) for t in gp)
        d += bool(sub) and m0.norm(sub) == m0.norm(draft)
    P(f"| {g} | {len(ii)} | {a} | {b} | {c_} | {d} |")
P("\n## 5. Gold-free acceptance checks on the current arm's changed answers\n")
R = RUNS["combo"]; A = RUNS["amprules"]; ARM = "outlier | 64 heads | power"
def gate(name, ok):
    ii = [i for i in W if st(i, R[i]["arms"][ARM]["answer"]) != "unchanged" and ok(i)]
    f = sum(st(i, R[i]["arms"][ARM]["answer"]) == "fixed" for i in ii)
    P(f"| {name} | {len(ii)} | {f} ({f / max(1, len(ii)):.0%}) |")
n = lambda i, a, RR=R: m0.norm(RR[i]["arms"][a]["answer"])
P("| check | changed answers passing | right |\n|---|---|---|")
gate("none", lambda i: True)
gate("same answer as additive (64 heads)", lambda i: n(i, ARM) == n(i, "outlier | 64 heads | additive"))
gate("same answer as top-1 amplification", lambda i: n(i, ARM) == n(i, "top-1 amplification", A))
gate("same answer as subject x3", lambda i: n(i, ARM) == n(i, "subject x3", A))
gate("same answer as option 2 λ1", lambda i: n(i, ARM) == m0.norm(RUNS["global"][i]["arms"]["o2 l1 attn"]["answer"]))
gate("same as option 2 λ1 on 64 heads", lambda i: n(i, ARM) == m0.norm(O2[i]["arms"]["o2 l1 | 64 heads"]["answer"]))
gate("answer is not the named entity", lambda i: m0.norm(O2[i]["subject"]) != n(i, ARM))
gate("answer appears in a paragraph that contains the named entity", lambda i: O2[i]["subject_src"] == "selfq" and any(inc(O2[i]["subject"], p["title"] + " " + p["paragraph_text"]) and inc(R[i]["arms"][ARM]["answer"], p["title"] + " " + p["paragraph_text"]) for p in items[i]["r"]["paragraphs"]))
gate("answer appears in the draft's paragraph(s)", lambda i: any(inc(items[i]["g"]["final"], p["paragraph_text"]) and inc(R[i]["arms"][ARM]["answer"], p["paragraph_text"]) for p in items[i]["r"]["paragraphs"]))
