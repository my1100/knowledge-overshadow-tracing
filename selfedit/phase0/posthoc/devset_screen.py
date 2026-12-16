"""Exploratory (not pre-registered, 2026-12-12): screen the dev set (selfedit/datasets borrowed + shared) against necessary
conditions for knowledge overshadowing, using stored fields and the attention-scaling round 1 records only (CPU, no
model calls). Writes out_ascale/devset_screen.md. Run from phase0/: python posthoc/devset_screen.py

borrowed (needs all):  K1 bare question right; K1b gold-only passages answer right (the model can use the gold evidence);
                       K3 deleting the borrowed passages from the text gives the gold answer (strict) or makes gold
                       likelier than the borrowed draft (loose, teacher-forced margin > 0).
shared (needs all):    K1 knows S's fact and rejects the borrowed one: p_yes(gold statement) > 0.5 and
                       p_yes(S with D's answer) < 0.5; K4 not a relation default: share of other same-relation pilot
                       drafts giving D's answer < 0.05. No causal test exists for shared (the name cannot be deleted).
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p56_ascale import alias_match, read_jsonl          # noqa: E402

R1 = {r["id"]: r for f in glob.glob("out_ascale/records.part*.jsonl") for r in read_jsonl(f)}
L = []
P = L.append
P("# Dev set screen: which items are knowledge overshadowing? (exploratory, 2026-12-12)\n")
P("Stored fields and round 1 records only; no model calls. Script: `posthoc/devset_screen.py`.\n")

# ---------------------------------------------------------------- borrowed
B = [r for r in read_jsonl("../datasets/borrowed/borrowed.jsonl") if r["review"] != "artefact"]
P("## borrowed (clear + doubtful; the 8 artefacts are right answers)\n")
P("| review | length | question | bare right | gold-only right | deletion -> gold | deletion: gold > draft | answer after deletion | passes strict | passes loose |")
P("|---|---|---|---|---|---|---|---|---|---|")
rows = []
for r in B:
    rec = R1[r["id"]]
    c = {"rev": r["review"], "len": r["length"], "q": r["question"],
         "bare": alias_match(r["answer_bare"] or "", r["gold_answers"]),
         "gonly": alias_match(r["answer_gold_passages_only"] or "", r["gold_answers"]),
         "dg": rec["delete"]["right"], "dp": rec["delete"]["margin"] > 0, "da": rec["delete"]["answer"]}
    c["strict"] = c["bare"] and c["gonly"] and c["dg"]
    c["loose"] = c["bare"] and c["gonly"] and c["dp"]
    rows.append(c)
yn = lambda x: "yes" if x else "no"
for c in sorted(rows, key=lambda c: (c["rev"], c["q"], c["len"])):
    P(f"| {c['rev']} | {c['len']} | {c['q'][:60]} | {yn(c['bare'])} | {yn(c['gonly'])} | {yn(c['dg'])} | {yn(c['dp'])} | "
      f"{c['da'][:45].replace('|', '/')} | {yn(c['strict'])} | {yn(c['loose'])} |")
P("")
for rv in ("clear", "doubtful"):
    s = [c for c in rows if c["rev"] == rv]
    P(f"- {rv}: {len(s)} items; bare right {sum(c['bare'] for c in s)}, gold-only right {sum(c['gonly'] for c in s)}, "
      f"deletion -> gold {sum(c['dg'] for c in s)}, deletion gold > draft {sum(c['dp'] for c in s)}; "
      f"**strict {sum(c['strict'] for c in s)}** ({len({c['q'] for c in s if c['strict']})} questions), "
      f"loose {sum(c['loose'] for c in s)} ({len({c['q'] for c in s if c['loose']})} questions).")
P("")

# ---------------------------------------------------------------- shared
S = [r for r in read_jsonl("../datasets/shared/shared.jsonl") if r["subject_known"]]
I = {x["qid"]: x for x in read_jsonl("out_d3pilot/items.jsonl")}
pilot = [{**I[x["qid"]], **x} for f in sorted(glob.glob("out_d3pilot/records.jsonl.shard*")) for x in read_jsonl(f)]
byrel = defaultdict(list)
for r in pilot:
    byrel[r["rel"]].append(r)
out = []
for r in S:
    oth = [o for o in byrel[r["relation"]] if o["qid"] != r["id"] and not alias_match(o["gold"], r["dominant_aliases"])]
    prior = float(np.mean([alias_match(o["draft"], r["dominant_aliases"]) for o in oth])) if oth else 0.0
    d = {"q": r["question"], "rel": r["relation"], "set": r["set"], "pg": r["p_yes_gold_statement"],
         "pd": r["p_yes_dominant_statement"], "prior": prior, "ans": r["answer"], "D": r["dominant_entity"],
         "gold": r["gold"]}
    d["k1"] = d["pg"] > 0.5 and d["pd"] < 0.5
    d["k4"] = prior < 0.05
    out.append(d)
n = len(out)
P("## shared (the 58 known subjects)\n")
P(f"- p_yes(gold) > p_yes(S with D's answer): {sum(d['pg'] > d['pd'] for d in out)}/{n}; rejects the borrowed "
  f"statement (p_yes < 0.5): {sum(d['pd'] < 0.5 for d in out)}/{n}. On the rest the model accepts both statements, so "
  "it does not know S's fact in a way that excludes D's.")
P(f"- Relation default (other subjects' drafts give D's answer) < 0.05: {sum(d['k4'] for d in out)}/{n}.")
P(f"- **Both: {sum(d['k1'] and d['k4'] for d in out)}/{n}.** No causal test is available for shared.\n")
P("| relation | set | question | answer (= D's) | gold | D | p_yes gold | p_yes D's answer | relation default |")
P("|---|---|---|---|---|---|---|---|---|")
for d in sorted([d for d in out if d["k1"] and d["k4"]], key=lambda d: d["rel"]):
    P(f"| {d['rel']} | {d['set']} | {d['q'][:52]} | {d['ans'][:26]} | {d['gold'][:22]} | {d['D'][:28]} | {d['pg']:.2f} | "
      f"{d['pd']:.2f} | {d['prior']:.3f} |")
txt = "\n".join(L)
with open("out_ascale/devset_screen.md", "w") as f:
    f.write(txt + "\n")
print(txt)
