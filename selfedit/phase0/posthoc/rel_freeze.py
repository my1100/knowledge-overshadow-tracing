"""Freeze M5-tuned: tau_rc refit on the whole dev set per model (same constraint), plus the per-fold values."""
import sys
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from rel_eval import MODELS, load_model, grid, feasible, nfix
for mdl, sets in MODELS.items():
    rows = load_model(sets)
    for name, xs in (("fold 0 train", [r for r in rows if r["fold"] != 0]), ("fold 1 train", [r for r in rows if r["fold"] != 1]), ("all dev", rows)):
        best = None
        for t in list(grid([r["rc"] for r in xs], 200)) + [1.01]:
            fire = lambda r, t=t: r["M4f"] and r["rc"] < t
            if feasible(xs, fire):
                n = nfix(xs, fire)
                if best is None or n > best[0]:
                    best = (n, t)
        print(f"{mdl} {name}: tau_rc = {best[1]:.4f} ({best[0]} fixes)")
