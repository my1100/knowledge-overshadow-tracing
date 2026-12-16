"""dev only: what M2 removes when it flags a right draft / helpful-context prompt"""
import glob, json, sys
from collections import Counter
import numpy as np
sys.path.insert(0, ".")
from common import normalize, alias_match
rs = [json.loads(l) for f in sorted(glob.glob("out_icp_dev/results.jsonl.shard*")) for l in open(f)]
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
def kind(r):
    S, subj = normalize(r["S"] or ""), normalize(r["subj"])
    sw = set(S.split()); jw = set(subj.split())
    ans = normalize(r.get("answer_entity") or "")
    if r["diag"]["S_in_P"][[x["span"] for x in r["trials"]].index(r["S"])]: return "partner"
    if sw & jw: return "part of subject"
    if ans and sw & set(ans.split()): return "part of stated answer"
    return "other"
for g in ("right", "coincidence", "B", "E", "overshadowed", "enriched"):
    xs = [r for r in rs if r["cond"] == g]
    fl = [r for r in xs if r["flag"]]
    if not xs: continue
    br = [r for r in fl if ok(r["orig"], r) and not ok(r["M2"], r)]
    print(f"\n### {g}: n={len(xs)} flagged={len(fl)} broken={len(br)}")
    print("removed span kind (flagged):", Counter(kind(r) for r in fl))
    print("subject span covers gold (flagged):", Counter(round(r["diag"]["R_cover"] or 0, 1) for r in fl))
    print("unflagged subject cover mean %.2f, flagged %.2f" % (np.mean([r["diag"]["R_cover"] or 0 for r in xs if not r["flag"]]), np.mean([r["diag"]["R_cover"] or 0 for r in fl]) if fl else float("nan")))
    lls = [max(x["llr"] for x in r["trials"] if not x["copy"] and x["changes"]) for r in fl]
    if lls: print("flag LLR quantiles 10/50/90:", np.round(np.quantile(lls, [.1, .5, .9]), 2))
    for r in fl[:12]:
        print(f"  subj={r['subj'][:28]!r:30} R^={r['subject_span'][:30]!r:32} S={r['S'][:34]!r:36} lpR={r['lpR']:.2f} lp*={r['lp_star']:.2f} "
              f"orig={r['orig'][:18]!r} -> {r['M2'][:18]!r} [{kind(r)}]")
