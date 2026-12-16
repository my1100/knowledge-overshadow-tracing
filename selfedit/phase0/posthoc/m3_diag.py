"""Dev only: why does the independence check block overshadowed prompts? (M2 dev results)"""
import glob, json, sys
from collections import Counter
import numpy as np
sys.path.insert(0, ".")
from common import alias_match
rs = {}
for f in sorted(glob.glob("out_icp_dev/results.jsonl.shard*")):
    for l in open(f):
        r = json.loads(l); rs.setdefault(r["qid"], r)
g = lambda r: {"enriched": "overshadowed"}.get(r["cond"], r["cond"])
ov = [r for r in rs.values() if g(r) == "overshadowed"]
print("## indep-vetoed overshadowed (internal R): subject_span vs gold, lp*, lpR(internal), lpR(gold)")
for r in ov:
    if not r["flag"] and not r["stated"] and not r["indep"]:
        o = r["oracle"]
        print(f"- R^={r['subject_span']!r} gold={r['subj']!r} cover={r['diag']['R_cover']:.2f} pur={r['diag']['R_purity']:.2f} "
              f"lp*={r['lp_star']:.2f} lpR={r['lpR']:.2f} lpR_gold={o['lpR']:.2f} oracle_flag={o['flag']} "
              f"trials={[(x['span'], round(x['llr'], 2), x['changes']) for x in r['trials']]} partner={r['partner']!r}")
print("\n## lpR - lp* distributions (internal R)")
for grp in ("overshadowed", "right", "coincidence", "B", "E"):
    xs = [r for r in rs.values() if g(r) == grp]
    d = np.array([r["lpR"] - r["lp_star"] for r in xs])
    print(f"{grp}: n={len(xs)} quantiles(5,25,50,75,95)={np.percentile(d, [5, 25, 50, 75, 95]).round(2)} share>=0: {np.mean(d >= 0):.2f} "
          f"cover=1&pur=1: {np.mean([r['diag']['R_cover'] == 1 and r['diag']['R_purity'] == 1 for r in xs]):.2f}")
    if grp == "overshadowed":
        dg = np.array([r["oracle"]["lpR"] - r["lp_star"] for r in xs])
        print(f"   gold R: quantiles={np.percentile(dg, [5, 25, 50, 75, 95]).round(2)} share>=0: {np.mean(dg >= 0):.2f}")
print("\n## pre-flag (best eligible LLR>0, not stated) by group, split by indep and by sign of lpR-lp* + lpR>log .5")
for grp in ("overshadowed", "right", "coincidence", "B", "E"):
    c = Counter()
    for r in rs.values():
        if g(r) != grp: continue
        el = [x for x in r["trials"] if not x["copy"] and x["changes"]]
        b = max(el, key=lambda x: x["llr"]) if el else None
        if not b or b["llr"] <= 0 or r["stated"]: continue
        c["pre"] += 1; c["indep"] += r["indep"]
        c["lpR>log.5"] += r["lpR"] > np.log(.5)
        c["lpR>lp*-0.7"] += r["lpR"] > r["lp_star"] - 0.7
        c["llr>-(lpR-lp*)  i.e. lp*-lpS>0... "] += 0
    print(grp, dict(c))
print("\n## subject span errors on all dev")
for grp in ("overshadowed", "right", "coincidence", "B", "E"):
    xs = [r for r in rs.values() if g(r) == grp]
    c = Counter()
    for r in xs:
        d = r["diag"]
        c["exact" if d["R_cover"] == 1 and d["R_purity"] == 1 else "partial cover" if d["R_purity"] == 1 else "wrong (no overlap)" if d["R_cover"] == 0 else "impure"] += 1
    print(grp, dict(c))
ex = [r for r in rs.values() if r["diag"]["R_cover"] is not None and not (r["diag"]["R_cover"] == 1 and r["diag"]["R_purity"] == 1)]
import random; random.seed(0)
for r in random.sample(ex, 25):
    print(f"  [{g(r)}] R^={r['subject_span']!r} gold={r['subj']!r} cover={r['diag']['R_cover']:.2f} pur={r['diag']['R_purity']:.2f}")
