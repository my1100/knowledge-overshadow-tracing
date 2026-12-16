"""Freeze M6b + conf: tau_rc = M5's frozen value; tau_a refit on all dev (max U over natural prompts, <= 1% of right
drafts lost in each of B, E, I)."""
import sys
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer
from m4fix import stated_partial
from rel_eval import MODELS, load_model, grid
from abstain_eval import NAT, act, outcome, lost_ok, score

TRC = {"Qwen3.5-27B": 0.8933, "Qwen3.5-9B": 0.0676}
for mdl, sets in MODELS.items():
    rows = load_model(sets)
    for r in rows:
        r["sp"] = stated_partial(r, r["user"]); r["g_conf"] = r["conf"]
        r["s_draft"], r["s_base"] = score(r["orig"], r["aliases"]), score(r["base"], r["aliases"])
    nat = [r for r in rows if r["cat"] in NAT]
    best = None
    for ta in [-np.inf] + list(grid([r["conf"] for r in rows], 200)) + [np.inf]:
        fn = lambda r, ta=ta: act(r, "M6b", TRC[mdl], ta, "g_conf")
        if lost_ok(rows, fn):
            u = sum(outcome(r, fn(r)) for r in nat)
            if best is None or u > best[0]:
                best = (u, ta)
    m5 = sum(outcome(r, act(r, "M5", TRC[mdl], None, None)) for r in nat)
    print(f"{mdl}: tau_rc {TRC[mdl]}, tau_a = {best[1]:.4f} (all-dev U {100 * best[0] / len(nat):+.2f} vs M5 {100 * m5 / len(nat):+.2f} per 100)")
