"""Exploratory (after the pre-registered outcome): held-out trade-off between implied-context breaks and fixes as the
gate threshold moves. Thresholds here are swept on held-out scores, so no number below is a method result."""
import json
import numpy as np
for mdl in ("Qwen3.5-27B", "Qwen3.5-9B"):
    R = [json.loads(l) for l in open(f"out_gate/heldout_{mdl}.jsonl")]
    R = [r for r in R if r["has"]]
    print(f"\n## {mdl}\n")
    for rule, base in (("R1 M4-fixed", lambda r: r["M4f"]), ("R4 gate alone", lambda r: True)):
        for g in ("g_probe", "conf"):
            print(f"{rule} + {g}: implied break rate -> fixes (of M4-fixed's); stated B/E breaks")
            imp = [r for r in R if r["cat"] == "implied" and r["c0"]]
            st = [r for r in R if r["cat"].startswith("stated") and r["c0"]]
            ov = [r for r in R if r["cat"] == "overshadowed" and not r["c0"]]
            f4 = sum(r["M4f"] and r["y"] for r in ov)
            out = []
            for t in np.quantile([r[g] for r in R], np.linspace(0, 1, 201)):
                fire = lambda r: base(r) and r[g] >= t
                ib = sum(fire(r) and not r["y"] for r in imp) / len(imp)
                sb = sum(fire(r) and not r["y"] for r in st)
                fx = sum(fire(r) and r["y"] for r in ov)
                out.append((ib, fx, sb))
            for target in (0.01, 0.02, 0.03, 0.05, 0.10):
                best = max((o for o in out if o[0] <= target), key=lambda o: o[1], default=None)
                if best:
                    print(f"   implied breaks <= {100*target:.0f}%: {best[1]} fixes ({100*best[1]/max(1,f4):.0f}% of {f4}), stated breaks {best[2]}")
    # why: confidence of wrong rewrites on implied (unknown subject) vs right rewrites on overshadowed
    imp_wrong = [r["conf"] for r in R if r["cat"] == "implied" and r["c0"] and not r["y"]]
    ov_right = [r["conf"] for r in R if r["cat"] == "overshadowed" and r["y"] and r["M4f"]]
    print(f"\nrewrite first-token confidence, median (IQR): implied right drafts whose rewrite is wrong "
          f"{np.median(imp_wrong):.2f} ({np.percentile(imp_wrong,25):.2f}-{np.percentile(imp_wrong,75):.2f}), n={len(imp_wrong)}; "
          f"overshadowed whose rewrite is right {np.median(ov_right):.2f} ({np.percentile(ov_right,25):.2f}-{np.percentile(ov_right,75):.2f}), n={len(ov_right)}")
    ex = sorted([r for r in R if r["cat"] == "implied" and r["c0"] and not r["y"]], key=lambda r: -r["g_probe"])[:5]
    for r in ex:
        print(f"   high-probe wrong rewrite: {r['user']!r} draft {r['orig']!r} -> rewrite {r['base']!r} (conf {r['conf']:.2f})")
