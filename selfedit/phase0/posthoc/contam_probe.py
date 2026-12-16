"""Exploratory feasibility check (2026-12-01): is contamination linearly readable at the answer position of the original
prompt? Label 1 = draft is the partner's answer and wrong (known or unknown target); 0 = right drafts (memory, stated,
implied, coincidence). 2-fold cross-fit over targets; layer chosen by inner CV. Not a method result."""
import hashlib, sys
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, read_jsonl
from gate_eval import auroc, fit_lr
from rel_eval import MODELS, load_model
from license_eval import attach, X

pal = {}
for f in ("out_m3sq/items.jsonl", "out_9b_dev/items.jsonl", "out_9b_dev2/items.jsonl", "out_nearmiss_dev/items.jsonl", "out_implied_dev/items_all.jsonl"):
    for x in read_jsonl(f):
        pal[x["qid"]] = (x.get("p_aliases") or [], x.get("kind"))
for mdl, sets in MODELS.items():
    rows = attach(load_model(sets), sets)
    for r in rows:
        pa, kind = pal.get(r["qid"], ([], None))
        r["con"] = 1 if (kind != "context" and alias_match(r["orig"], pa) and not r["c0"] and not is_non_answer(r["orig"])) else (0 if r["c0"] else None)
    rows = [r for r in rows if r["con"] is not None]
    for f in (0, 1):
        tr, te = [r for r in rows if r["fold"] != f], [r for r in rows if r["fold"] == f]
        y = np.array([r["con"] for r in tr], float)
        inner = np.array([int(hashlib.md5(f"inner:{r['target']}".encode()).hexdigest()[:8], 16) % 3 for r in tr])
        best = None
        for j in range(7):
            Xt = X(tr, "ans", j); oof = np.zeros(len(tr))
            for k in range(3):
                m = fit_lr(Xt[inner != k], y[inner != k], 0.1); oof[inner == k] = m(Xt[inner == k])
            a = auroc(oof, y)
            if best is None or a > best[0]: best = (a, j)
        m = fit_lr(X(tr, "ans", best[1]), y, 0.1)
        for r, s in zip(te, m(X(te, "ans", best[1]))): r["cp"] = float(s)
        print(f"{mdl} fold {f}: layer #{best[1]}, inner AUROC {best[0]:.3f}")
    A = lambda pos, neg, k="cp": auroc([r[k] for r in pos + neg], [1] * len(pos) + [0] * len(neg))
    for r in rows: r["negp"] = -(r.get("p_star") or 0)
    con = [r for r in rows if r["con"]]; right = [r for r in rows if not r["con"]]
    kn_c = [r for r in con if r["cat"] == "overshadowed"]; mem = [r for r in right if r["cat"] == "right"]
    imp = [r for r in right if r["cat"] == "implied"]; st = [r for r in right if r["cat"].startswith("stated")]
    print(f"{mdl}: contaminated {len(con)} ({len(kn_c)} known target), right {len(right)}")
    print(f"  held-out AUROC contaminated vs all right {A(con, right):.3f} (draft confidence alone {A(con, right, 'negp'):.3f})")
    print(f"  known targets only, overshadowed vs right-from-memory {A(kn_c, mem):.3f} (confidence alone {A(kn_c, mem, 'negp'):.3f})")
    print(f"  contaminated vs implied right {A(con, imp):.3f}; vs stated right {A(con, st):.3f}")
    for fam in ("NEAR_DEV", "inq_clause", "dev2"):
        c, g = [r for r in con if r["fam"] == fam], [r for r in mem if r["fam"] == fam]
        if len(c) > 10 and len(g) > 10: print(f"  within {fam}: {A(c, g):.3f} ({len(c)} vs {len(g)})")
