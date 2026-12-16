"""How strong is each edit per suppressed token? Outlier-rule clause z (stage 1) vs option 2 lambda 1 alpha (global run para means)."""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import m8_olmo_combo as C8
S = C8.signals()
zs_o, zs_e = [], []
for s in S.values():
    z = C8.robust_z([u["r"] for u in s["units"]])
    for i, (d, w) in C8.outlier_sel(s).items():
        (zs_o if d == "down" else zs_e).append(abs(z[i]))
pc = lambda x: " / ".join(f"{np.percentile(x, p):.1f}" for p in (10, 50, 90))
print(f"outlier rule |z| of selected clauses, p10/p50/p90: suppressed {pc(zs_o)} (n {len(zs_o)}); amplified {pc(zs_e)} (n {len(zs_e)})")
print("an option-2-style alpha = exp(-(z - 1)) on these clauses would give logit shifts (p10/p50/p90): -" + pc(np.array(zs_o) - 1) + " nats")
print("tested in the combo run: additive -2.3 (α 0.1), strong -4.6 (α 0.01); power = keys x 0.1 (logit x 0.1)")
G = {json.loads(l)["id"]: json.loads(l) for f in glob.glob(os.path.join(HERE, "out_global/records.part*.jsonl")) for l in open(f)}
mins = [G[i]["stats"]["o2 l1"]["min"] for i in S]
print(f"option 2 λ1: min α per prompt p50 {np.median(mins):.1e} (= logit {np.log(np.median(mins)):.0f}); mean α over region p50 "
      f"{np.median([G[i]['stats']['o2 l1']['mean'] for i in S]):.3f}; lowest paragraph mean α p50 {np.median([min(G[i]['stats']['o2 l1']['para_mean']) for i in S]):.2f}")
