"""Offline diagnosis of clause outlier | 64 heads | power from stored records (out_combo, out_strength, stage-1 signals)."""
import collections, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import m8_olmo_combo as C8
import m6_olmo_target as M6
import m0_baseline as m0
import m3_olmo_e2e as E
from m1_olmo_cause import holds
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
R, ST = ld("out_combo/records*.jsonl"), ld("out_strength/records.part*.jsonl")
S, C = C8.signals(), M6.stored()
ARM = "outlier | 64 heads | power"
def st(it, a):
    if m0.norm(a) == m0.norm(it["g"]["final"]):
        return "unchanged"
    return "fixed" if m0.correct(a, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0] else "changed"
inc = lambda a, t: bool(m0.norm(a)) and (m0.norm(a) in m0.norm(t) or (len(m0.norm(t).split()) >= 2 and m0.norm(t) in m0.norm(a)))
def sel(i):
    out = []
    z = C8.robust_z([u["r"] for u in S[i]["units"]])
    for u, (d, w) in R[i]["sel"]["outlier"].items():
        u = int(u); un = S[i]["units"][u]; p = items[i]["r"]["paragraphs"][un["doc"]]
        out.append(dict(u=u, d=d, z=float(z[u]), r=un["r"], c=un["c"], req=un["req"], doc=un["doc"], sup=p["is_supporting"],
                        text=C[i]["classes"][u]["text"], pwrong=(not p["is_supporting"]) and holds(p, items[i]["g"]["final"]),
                        cdraft=inc(items[i]["g"]["final"], C[i]["classes"][u]["text"])))
    return out
SEL = {i: sel(i) for i in R}
out = {i: st(items[i], R[i]["arms"][ARM]["answer"]) for i in R}
P = print
P("## A. Outcome by what the rule selected\n")
P("| selection | prompts | fixed | changed, still wrong | unchanged |\n|---|---|---|---|---|")
def kind(i):
    d = {x["d"] for x in SEL[i]}
    return "none" if not d else ("both" if len(d) == 2 else ("suppress only" if "down" in d else "amplify only"))
for k in ("both", "suppress only", "amplify only", "none"):
    ii = [i for i in R if kind(i) == k]
    c = collections.Counter(out[i] for i in ii)
    P(f"| {k} | {len(ii)} | {c['fixed']} | {c['changed']} | {c['unchanged']} |")
P("\n## B. Where the new wrong answers come from (changed, still wrong)\n")
c = collections.Counter()
for i in R:
    if out[i] != "changed":
        continue
    a = R[i]["arms"][ARM]["answer"]; ps = items[i]["r"]["paragraphs"]
    amp = [x for x in SEL[i] if x["d"] == "up"]
    if any(inc(a, x["text"]) for x in amp):
        c["copied from an amplified clause" + (" in a supporting paragraph" if any(inc(a, x["text"]) and x["sup"] for x in amp) else " outside the supporting paragraphs")] += 1
    elif len(m0.norm(a).split()) > 12:
        c["long sentence / refusal"] += 1
    elif any(p["is_supporting"] and holds(p, a) for p in ps):
        c["other text in a supporting paragraph"] += 1
    elif any(holds(p, a) for p in ps):
        c["other text in a non-supporting paragraph"] += 1
    else:
        c["not found in the prompt"] += 1
for k, v in c.most_common():
    P(f"- {k}: {v}")
fx = [i for i in R if out[i] == "fixed"]
P(f"- (fixed items: gold answer inside an amplified clause {sum(any(inc(items[i]['r']['answer'], x['text']) for x in SEL[i] if x['d'] == 'up') for i in fx)} of {len(fx)}; "
  f"draft answer inside a suppressed clause {sum(any(x['cdraft'] for x in SEL[i] if x['d'] == 'down') for i in fx)} of {len(fx)})")
P("\n## C. Which selected clauses are the right ones\n")
up = [x for i in R for x in SEL[i] if x["d"] == "up"]; dn = [x for i in R for x in SEL[i] if x["d"] == "down"]
def row(name, xs, key):
    return f"| {name} | {len(xs)} | {np.mean([x[key] for x in xs]):.0%} |" if xs else f"| {name} | 0 | - |"
P("| amplified clauses | n | in a supporting paragraph |\n|---|---|---|")
P(row("all", up, "sup"))
P(row("question reads it above average", [x for x in up if x["req"]], "sup")); P(row("question does not", [x for x in up if not x["req"]], "sup"))
for lo, hi in ((3.5, 6), (6, 12), (12, 1e9)):
    P(row(f"|z| {lo}-{hi if hi < 1e8 else 'up'}", [x for x in up if lo <= abs(x["z"]) < hi], "sup"))
P(row("c < 0 (both directions lower the draft)", [x for x in up if x["c"] < 0], "sup")); P(row("c >= 0", [x for x in up if x["c"] >= 0], "sup"))
for i in R:
    dd = {x["doc"] for x in SEL[i] if x["d"] == "down"}
    for x in SEL[i]:
        x["same_doc_as_down"] = x["d"] == "up" and x["doc"] in dd
P(row("same paragraph as a suppressed clause", [x for x in up if x["same_doc_as_down"]], "sup")); P(row("different paragraph", [x for x in up if not x["same_doc_as_down"]], "sup"))
P(row("paragraph holds the draft answer", [x for x in up if x["pwrong"]], "sup"))
tops = []
for i in R:
    u = sorted([x for x in SEL[i] if x["d"] == "up"], key=lambda x: x["z"])
    for k, x in enumerate(u):
        x["rank"] = k
P(row("most negative z in its prompt (rank 1)", [x for x in up if x["rank"] == 0], "sup")); P(row("rank 2-3", [x for x in up if 1 <= x["rank"] <= 2], "sup")); P(row("rank 4+", [x for x in up if x["rank"] >= 3], "sup"))
P("\n| suppressed clauses | n | clause contains the draft answer | in a supporting paragraph | in a paragraph holding the wrong answer |\n|---|---|---|---|---|")
for name, xs in (("all", dn), ("clause contains the draft answer", [x for x in dn if x["cdraft"]]), ("does not", [x for x in dn if not x["cdraft"]])):
    P(f"| {name} | {len(xs)} | {np.mean([x['cdraft'] for x in xs]):.0%} | {np.mean([x['sup'] for x in xs]):.0%} | {np.mean([x['pwrong'] for x in xs]):.0%} |")
P("\n## D. Fix rate by properties of the prompt's selection\n")
P("| group | prompts | fixed | changed, still wrong | unchanged |\n|---|---|---|---|---|")
def grow(name, ii):
    c = collections.Counter(out[i] for i in ii)
    P(f"| {name} | {len(ii)} | {c['fixed']} ({c['fixed'] / max(1, len(ii)):.0%}) | {c['changed']} | {c['unchanged']} |")
ed = [i for i in R if SEL[i]]
grow("1-2 clauses edited", [i for i in ed if len(SEL[i]) <= 2]); grow("3-5", [i for i in ed if 3 <= len(SEL[i]) <= 5]); grow("6 or more", [i for i in ed if len(SEL[i]) >= 6])
hasup = [i for i in ed if any(x["d"] == "up" for x in SEL[i])]
grow("all amplified clauses in supporting paragraphs", [i for i in hasup if all(x["sup"] for x in SEL[i] if x["d"] == "up")])
grow("some amplified clause outside them", [i for i in hasup if not all(x["sup"] for x in SEL[i] if x["d"] == "up")])
hasdn = [i for i in ed if any(x["d"] == "down" for x in SEL[i])]
grow("a suppressed clause contains the draft answer", [i for i in hasdn if any(x["cdraft"] for x in SEL[i] if x["d"] == "down")])
grow("no suppressed clause contains it", [i for i in hasdn if not any(x["cdraft"] for x in SEL[i] if x["d"] == "down")])
grow("an amplified clause shares a paragraph with a suppressed one", [i for i in ed if any(x["same_doc_as_down"] for x in SEL[i])])
P("\n## E. Agreement between arms as an acceptance check (no gold needed)\n")
mags = [f"outlier | 64 heads | {m}" for m in C8.MAGS]
P("| check on the changed answer | prompts passing | of them right | fixes kept (of 23) |\n|---|---|---|---|")
def gate(name, ok):
    ii = [i for i in R if out[i] != "unchanged" and ok(i)]
    P(f"| {name} | {len(ii)} | {sum(out[i] == 'fixed' for i in ii)} ({sum(out[i] == 'fixed' for i in ii) / max(1, len(ii)):.0%}) | {sum(out[i] == 'fixed' for i in ii)} |")
n = lambda i, a: m0.norm(R[i]["arms"][a]["answer"])
gate("none (every changed answer)", lambda i: True)
gate("all 4 magnitudes at 64 heads give the same answer", lambda i: len({n(i, a) for a in mags}) == 1)
gate("power at 64 and 256 heads agree", lambda i: n(i, ARM) == n(i, "outlier | 256 heads | power"))
gate("power at 64, 256 and all heads agree", lambda i: len({n(i, f"outlier | {h} heads | power") for h in (64, 256, "all")}) == 1)
gate("suppress-only (64 heads) gives the same answer", lambda i: m0.norm(ST[i]["arms"]["outlier | 64 heads | exp, suppress only"]["answer"]) == n(i, ARM))
gate("answer is short (<= 6 words)", lambda i: len(n(i, ARM).split()) <= 6)
P("\n## F. Head-count trend for the outlier rule (fixed / changed still wrong, power)\n")
for h in ("all", 256, 64):
    c = collections.Counter(st(items[i], R[i]["arms"][f"outlier | {h} heads | power"]["answer"]) for i in R)
    P(f"- {h} heads: {c['fixed']} / {c['changed']}")
