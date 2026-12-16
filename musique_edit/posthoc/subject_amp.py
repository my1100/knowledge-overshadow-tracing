"""Offline: how often do the clauses the outlier rule amplifies contain the question's subject (self-query subject of m3/m4)?"""
import collections, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import m8_olmo_combo as C8
import m6_olmo_target as M6
import m0_baseline as m0
import m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
R, O2 = ld("out_combo/records*.jsonl"), ld("out_o2heads/records.part*.jsonl")
S, C = C8.signals(), M6.stored()
ARM = "outlier | 64 heads | power"
P = print
def st(it, a):
    if m0.norm(a) == m0.norm(it["g"]["final"]):
        return "unchanged"
    return "fixed" if m0.correct(a, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0] else "changed"
out = {i: st(items[i], R[i]["arms"][ARM]["answer"]) for i in R}
def has(sub, text, loose=False):
    s, t = m0.norm(sub), m0.norm(text)
    if not s:
        return False
    if s in t:
        return True
    w = [x for x in s.split() if len(x) > 2]
    return loose and bool(w) and all(x in t.split() for x in w)
src = collections.Counter(O2[i]["subject_src"] for i in R)
P(f"Subject by self-query found in {src['selfq']} of {len(R)} wrong items (fallback {src['fallback']}; excluded below).\n")
ids = [i for i in R if O2[i]["subject_src"] == "selfq"]
U = {}
for i in ids:
    z = C8.robust_z([u["r"] for u in S[i]["units"]]); sel = R[i]["sel"]["outlier"]; ps = items[i]["r"]["paragraphs"]
    golds = [items[i]["r"]["answer"]] + list(items[i]["r"].get("answer_aliases") or [])
    U[i] = [dict(u=k, z=float(z[k]), r=un["r"], sup=ps[un["doc"]]["is_supporting"], text=C[i]["classes"][k]["text"],
                 d=(sel.get(str(k)) or [None])[0], subj=has(O2[i]["subject"], C[i]["classes"][k]["text"]),
                 subjL=has(O2[i]["subject"], C[i]["classes"][k]["text"], True),
                 gold=any(has(g, C[i]["classes"][k]["text"]) for g in golds)) for k, un in enumerate(S[i]["units"])]
A = [x for i in ids for x in U[i]]
pct = lambda xs, k: f"{np.mean([x[k] for x in xs]):.0%}" if xs else "-"
P("## 1. Do the edited clauses contain the subject?\n")
P("| clauses | n | contain the subject (exact) | (all its words) | in a supporting paragraph |\n|---|---|---|---|---|")
for name, xs in (("all clauses in the prompts", A), ("amplified", [x for x in A if x["d"] == "up"]), ("suppressed", [x for x in A if x["d"] == "down"])):
    P(f"| {name} | {len(xs)} | {pct(xs, 'subj')} | {pct(xs, 'subjL')} | {pct(xs, 'sup')} |")
up = [x for x in A if x["d"] == "up"]
P("\n| amplified clauses | n | in a supporting paragraph | contain the gold answer |\n|---|---|---|---|")
for name, xs in (("contain the subject", [x for x in up if x["subj"]]), ("do not", [x for x in up if not x["subj"]])):
    P(f"| {name} | {len(xs)} | {pct(xs, 'sup')} | {pct(xs, 'gold')} |")
P("\n## 2. The subject clauses themselves (every clause that contains the subject)\n")
sc = [x for x in A if x["subj"]]
n_per = [sum(x["subj"] for x in U[i]) for i in ids]
P(f"- prompts with at least one clause containing the subject: {sum(n > 0 for n in n_per)} of {len(ids)}; clauses per prompt median {np.median(n_per):.0f}, mean {np.mean(n_per):.1f}, max {max(n_per)}")
P(f"- of {len(sc)} subject clauses: in a supporting paragraph {pct(sc, 'sup')}; contain the gold answer {pct(sc, 'gold')}")
P(f"- prompts where some subject clause is in a supporting paragraph: {sum(any(x['subj'] and x['sup'] for x in U[i]) for i in ids)}; where every one is: {sum(n > 0 and all(x['sup'] for x in U[i] if x['subj']) for i, n in zip(ids, n_per))}")
P(f"- prompts where a clause holding the gold answer also contains the subject: {sum(any(x['subj'] and x['gold'] for x in U[i]) for i in ids)} of {sum(any(x['gold'] for x in U[i]) for i in ids)} with a gold clause")
P(f"- reliance of subject clauses: z median {np.median([x['z'] for x in sc]):.2f} (all clauses {np.median([x['z'] for x in A]):.2f}); r > 0 in {np.mean([x['r'] > 0 for x in sc]):.0%} (all {np.mean([x['r'] > 0 for x in A]):.0%}); "
      f"z <= -3.5 {np.mean([x['z'] <= -3.5 for x in sc]):.0%}, z >= 3.5 {np.mean([x['z'] >= 3.5 for x in sc]):.0%} (all clauses {np.mean([x['z'] <= -3.5 for x in A]):.0%}, {np.mean([x['z'] >= 3.5 for x in A]):.0%})")
P(f"- outlier rule on subject clauses: amplified {sum(x['d'] == 'up' for x in sc)}, suppressed {sum(x['d'] == 'down' for x in sc)}, untouched {sum(x['d'] is None for x in sc)}")
gc = [x for x in A if x["gold"]]
P(f"- for comparison, {len(gc)} clauses holding the gold answer: in a supporting paragraph {pct(gc, 'sup')}; amplified {sum(x['d'] == 'up' for x in gc)}, suppressed {sum(x['d'] == 'down' for x in gc)}; z median {np.median([x['z'] for x in gc]):.2f}")
P("\n## 3. Outcome by whether an amplified clause contains the subject (prompts with any amplified clause)\n")
P("| group | prompts | fixed | changed, still wrong | unchanged |\n|---|---|---|---|---|")
hasup = [i for i in ids if any(x["d"] == "up" for x in U[i])]
for name, ii in (("some amplified clause contains the subject", [i for i in hasup if any(x["d"] == "up" and x["subj"] for x in U[i])]),
                 ("none does", [i for i in hasup if not any(x["d"] == "up" and x["subj"] for x in U[i])]),
                 ("every amplified clause contains it", [i for i in hasup if all(x["subj"] for x in U[i] if x["d"] == "up")])):
    c = collections.Counter(out[i] for i in ii)
    P(f"| {name} | {len(ii)} | {c['fixed']} ({c['fixed'] / max(1, len(ii)):.0%}) | {c['changed']} | {c['unchanged']} |")
P("\n## 4. By hops\n")
P("| hops | prompts | subject clauses in a supporting paragraph | amplified clauses containing the subject |\n|---|---|---|---|")
for h in ("2hop", "3hop", "4hop"):
    ii = [i for i in ids if i.startswith(h)]
    P(f"| {h[0]} | {len(ii)} | {pct([x for i in ii for x in U[i] if x['subj']], 'sup')} | {pct([x for i in ii for x in U[i] if x['d'] == 'up'], 'subj')} |")
P("\n## 5. Examples of subjects\n")
for i in ids[:8]:
    P(f"- {items[i]['r']['question']!r} -> subject {O2[i]['subject'].strip()!r}")
