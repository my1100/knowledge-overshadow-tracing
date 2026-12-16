"""Free checks on existing data, after the user's review (2026-12-08). Not pre-registered; exploratory.
(1) borrow rate per crossed cell and order (all crossed targets are known: known_bare True);
(2) licence decodability at the question's subject token (q_subj_last) vs "?" on test, probe fit on dev, layers 4..32;
(3) Direction 2 edit fidelity: P-gf vs P-del (the clean-prompt answer when the gate is right), by family."""
import sys, json, glob
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
import p47_lprobe as P47
P = print

rows, arrs = P47.load_set("crossed", ["q_subj_last", "qmark"])
P("# Direction 1 and 2: free checks (exploratory, 2026-12-08)\n")
P("## 1. Borrow rate per cell (drafts exist where the asked relation is the target's own, r; all targets known)\n")
P("| split | order | cell | n | right | borrowed (partner's attribute) | other |\n|---|---|---|---|---|---|---|")
cell = lambda r: ("licensed: same r" if r["kind"] == "aff" and r["crel"] == r["rel"] else
                  "mismatch: same r'" if r["kind"] == "aff" else
                  "negated: not same r" if r["crel"] == r["rel"] else "negated mismatch: not same r'")
T = defaultdict(Counter)
for r in rows:
    if r.get("draft") is None or r["qrel"] != r["rel"]:
        continue
    c = P47.draft_cat(r)
    T[(r["split"], r["order"], cell(r))][c] += 1
for k in sorted(T):
    n = sum(T[k].values())
    f = lambda c: f"{T[k][c]} ({100*T[k][c]/n:.1f}%)"
    P(f"| {k[0]} | {k[1]} | {k[2]} | {n} | {f('right')} | {f('borrowed')} | {n - T[k]['right'] - T[k]['borrowed']} |")

P("\n## 2. Licence at the question's subject token vs \"?\" (MATCH, context first; probe fit on dev, scored on test, C 0.01)\n")
P("| layer | q_subj_last | qmark |\n|---|---|---|")
dev = np.array([i for i, r in enumerate(rows) if r["split"] == "dev" and r["kind"] == "aff" and r["order"] == "cq"])
tst = np.array([i for i, r in enumerate(rows) if r["split"] == "test" and r["kind"] == "aff" and r["order"] == "cq"])
yd = np.array([rows[i]["lic"] for i in dev]); yt = np.array([rows[i]["lic"] for i in tst])
for L in (4, 8, 12, 16, 20, 24, 32, 48):
    li = P47.LAYERS.index(L); out = []
    for s in ("q_subj_last", "qmark"):
        m = P47.probe(0.01).fit(P47.feats(arrs, s, li, dev), yd)
        out.append(P47.auroc(yt, m.decision_function(P47.feats(arrs, s, li, tst))))
    P(f"| {L} | {out[0]:.3f} | {out[1]:.3f} |")

P("\n## 3. Direction 2 edit fidelity (test): does hiding give the clean-prompt answer?\n")
import guard_eval as GE, licmask_eval as E
R = GE.load("out_eqset/selected.jsonl", "out_guard", "test")
PR = {}
for f in glob.glob("out_pgate/records.jsonl.shard*"):
    for l in open(f):
        x = json.loads(l); PR[x["qid"]] = x
nm = GE.normalize
P("P-del's input is the prompt with the probe-unlicensed units removed, i.e. the clean prompt when the gate is right. "
  "Fidelity = P-gf answer equals P-del answer (normalised), on prompts where the gate removed something.\n")
P("| family | prompts edited | P-gf = P-del | P-del right | P-gf right |\n|---|---|---|---|---|")
by = defaultdict(list)
for r in R:
    pg = PR[r["qid"]]
    if not pg.get("p_unl"):
        continue
    a, b = pg["dec"]["p_gf"], pg["dec"]["p_del"]
    al = r["it"]["aliases"]
    by[r["fam"]].append((nm(a) == nm(b), E.ok(b, al), E.ok(a, al)))
    by["all"].append(by[r["fam"]][-1])
for k in sorted(by, key=lambda k: (k == "all", k)):
    v = np.array(by[k]); P(f"| {k} | {len(v)} | {v[:,0].mean():.3f} | {v[:,1].mean():.3f} | {v[:,2].mean():.3f} |")
mr = [r for r in R if r["cat"] == "mixed right"]
fl = [r for r in mr if not E.ok(PR[r["qid"]]["dec"]["p_del"], r["it"]["aliases"])]
P(f"\n- mixed right drafts: {len(mr)}; wrong on P-del's (clean) prompt: {len(fl)} ({100*len(fl)/len(mr):.1f}%), "
  f"the floor for any removal edit with this gate")
