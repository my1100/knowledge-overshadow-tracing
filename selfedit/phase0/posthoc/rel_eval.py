"""Relation check and gate improvements (PREREG_M3SQ.md "Relation check and gate improvements"), 2-fold cross-fit on dev.
  python posthoc/rel_eval.py > out_rel/report.md
"""
import glob
import hashlib
import json
import sys
from collections import Counter
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, normalize, read_jsonl
from m4fix import rule as m4rule
from gate_eval import auroc, fit_lr, fold_of, ok, shards, train_probe

S27 = [("out_m3sq", "out_gate/q27/dev", "out_m3sq/items.jsonl", "out_rel/q27/dev"),
       ("out_implied_dev/q27", "out_gate/q27/impdev", "out_implied_dev/items_all.jsonl", "out_rel/q27/impdev"),
       ("out_nearmiss_dev/q27", "out_gate/q27/near", "out_nearmiss_dev/items.jsonl", "out_rel/q27/near")]
S9 = [("out_9b_dev", "out_gate/q9/dev", "out_9b_dev/items.jsonl", "out_rel/q9/dev"),
      ("out_9b_dev2", "out_gate/q9/dev2", "out_9b_dev2/items.jsonl", "out_rel/q9/dev2"),
      ("out_implied_dev/q9", "out_gate/q9/impdev", "out_implied_dev/items_all.jsonl", "out_rel/q9/impdev"),
      ("out_nearmiss_dev/q9", "out_gate/q9/near", "out_nearmiss_dev/items.jsonl", "out_rel/q9/near")]
MODELS = {"Qwen3.5-27B": S27, "Qwen3.5-9B": S9}
CONDS = ("stated B", "stated E", "implied")
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def load_model(sets):
    rows = []
    for rec, gate, items, rel in sets:
        R, B, RC = shards(f"{rec}/results.jsonl"), shards(f"{rec}/baseline.jsonl"), shards(rel)
        I = {x["qid"]: x for x in read_jsonl(items)}
        for f in sorted(glob.glob(f"{gate}.shard*[0-9]")):
            Z = np.load(f + ".npz"); ZS, ZE = Z["H_subj"], Z["H_end"]
            for l in open(f):
                g = json.loads(l); q = g["qid"]
                if q not in R or q not in B or q not in RC or "h" not in g:
                    continue
                r, b, it = dict(R[q]), B[q], I[q]
                r.update(user=it["user"], base=b["baseline"], c0=ok(r["orig"], it["aliases"]), aliases=it["aliases"],
                         target=it["target"], y=ok(b["baseline"], it["aliases"]), conf=g["conf"], Hs=ZS[g["h"]], He=ZE[g["h"]],
                         rc=RC[q]["rc"])
                solo = r.get("solo") or b.get("solo_q")
                fam = it.get("family") or "?"
                if fam == "dev":
                    cat = {"enriched": "overshadowed"}.get(it["cond"], it["cond"])
                    cat = f"stated {it['cond']}" if it["kind"] == "context" else cat
                elif it["kind"] == "context":
                    cat = "implied" if it["cond"] == "I" else f"stated {it['cond']}"
                else:
                    over = alias_match(r["orig"], it["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
                    known = ok(solo, it["aliases"]) if it["kind"] == "natural" else True
                    cat = "unknown target" if not known else "overshadowed" if over else "right" if r["c0"] else "other wrong"
                if cat == "implied":
                    a = B.get(it["anchor_qid"])
                    r["need"] = (not ok(solo, it["aliases"])) and bool(a) and ok(a.get("solo_q"), I[it["anchor_qid"]]["aliases"])
                r.update(cat=cat, fam=fam, fold=fold_of(it["target"]), M4f=m4rule(r, it["user"], "AB"))
                r["dlp"] = (r.get("lpR") or 0) - (r.get("lp_star") or 0)
                rows.append(r)
    return rows


def grid(v, n=60):
    v = np.asarray([x for x in v if np.isfinite(x)])
    return np.unique(np.quantile(v, np.linspace(0, 1, n))) if len(v) else np.array([np.inf])


def feasible(tr, fire):
    for c in CONDS:
        right = [r for r in tr if r["cat"] == c and r["c0"]]
        if right and sum(fire(r) and not r["y"] for r in right) > 0.01 * len(right):
            return False
    return True


def nfix(tr, fire):
    return sum(fire(r) and r["y"] for r in tr if r["cat"] == "overshadowed")


def fit_probe_ml(tr):
    y = np.array([r["y"] for r in tr], float)
    X = np.stack([r["He"].astype(np.float32).ravel() for r in tr])
    inner = np.array([int(hashlib.md5(f"inner:{r['target']}".encode()).hexdigest()[:8], 16) % 3 for r in tr])
    best = None
    for lam in (1e-2, 1e-1, 1.0):
        oof = np.zeros(len(tr))
        for k in range(3):
            m = fit_lr(X[inner != k], y[inner != k], lam); oof[inner == k] = m(X[inner == k])
        a = auroc(oof, y)
        if best is None or a > best[0]:
            best = (a, lam, oof)
    m = fit_lr(X, y, best[1])
    return best[2], (lambda rs: m(np.stack([r["He"].astype(np.float32).ravel() for r in rs]))), best[0], best[1]


def plus_feats(rs, pk):
    return np.stack([[r[pk], lg(r["conf"]), lg(r.get("p_star") or 0.5), r["dlp"], lg(r["rc"])] for r in rs])


def main():
    allres = {}
    print("# Relation check and gate improvements (dev, 2-fold cross-fit over targets, held-out)\n")
    for mdl, sets in MODELS.items():
        rows = load_model(sets)
        info = []
        for f in (0, 1):
            tr, te = [r for r in rows if r["fold"] != f], [r for r in rows if r["fold"] == f]
            P = train_probe(tr)
            for r, s in zip(tr, P["oof"]): r["p_probe"] = float(s)
            for r, s in zip(te, P["probe"](te)): r["p_probe"] = float(s)
            oof_ml, pm, a_ml, lam_ml = fit_probe_ml(tr)
            for r, s in zip(tr, oof_ml): r["p_ml"] = float(s)
            for r, s in zip(te, pm(te)): r["p_ml"] = float(s)
            # gate+ : out-of-fold on the training fold via 3-fold inner CV, held-out from a fit on the whole training fold
            y = np.array([r["y"] for r in tr], float)
            inner = np.array([int(hashlib.md5(f"inner:{r['target']}".encode()).hexdigest()[:8], 16) % 3 for r in tr])
            Xp = plus_feats(tr, "p_probe")
            oof = np.zeros(len(tr))
            for k in range(3):
                m = fit_lr(Xp[inner != k], y[inner != k], 1e-4); oof[inner == k] = m(Xp[inner == k])
            for r, s in zip(tr, oof): r["p_plus"] = float(s)
            mp = fit_lr(Xp, y, 1e-4)
            for r, s in zip(te, mp(plus_feats(te, "p_probe"))): r["p_plus"] = float(s)
            for r in tr + te:
                r["p_conf"], r["neg_rc"] = r["conf"], -r["rc"]
            info.append(f"fold {f}: probe {P['pos']} #{P['layer_idx']} (inner AUROC {P['auroc_inner']:.3f}); probe-ml lambda {lam_ml} "
                        f"(inner AUROC {a_ml:.3f})")
            # combinations: (name, gate key or None, rc mode) ; rc mode: None, 'fixed', 'tuned'
            combos = [("M4-fixed", None, None), ("M5 (rc < 0.5)", None, "fixed"), ("M5-tuned", None, "tuned")]
            for gk, gn in (("p_conf", "conf"), ("p_probe", "probe"), ("p_ml", "probe-ml"), ("p_plus", "gate+")):
                combos += [(f"M4-fixed + {gn}", gk, None), (f"M5-tuned + {gn}", gk, "tuned")]
            combos += [("M5 (rc < 0.5) + gate+", "p_plus", "fixed")]
            for name, gk, rcm in combos:
                rc_grid = [0.5] if rcm == "fixed" else (list(grid([r["rc"] for r in tr], 40)) + [1.01] if rcm == "tuned" else [None])
                g_grid = list(grid([r[gk] for r in tr])) + [np.inf] if gk else [None]
                best = None
                for tr_rc in rc_grid:
                    for tg in g_grid:
                        fire = lambda r, a=tr_rc, b=tg: r["M4f"] and (a is None or r["rc"] < a) and (b is None or r[gk] >= b)
                        if not feasible(tr, fire):
                            continue
                        n = nfix(tr, fire)
                        if best is None or n > best[0]:
                            best = (n, tr_rc, tg)
                if best is None:
                    best = (0, -1.0, np.inf)
                _, a, b = best
                for r in te:
                    r[name] = r["M4f"] and (a is None or r["rc"] < a) and (b is None or r[gk] >= b)
                if name == "M4-fixed":
                    for r in te:
                        r[name] = r["M4f"]
        names = [c[0] for c in combos]
        print(f"## {mdl}\n\n- {len(rows)} prompts; {dict(Counter(r['cat'] for r in rows))}")
        imp = [r["rc"] for r in rows if r["cat"] == "implied"]; oth = [r["rc"] for r in rows if r["cat"] != "implied"]
        nm = [r["rc"] for r in rows if r["fam"] == "NEAR_DEV"]
        print(f"- relation check: median rc implied {np.median(imp):.2f}, near-miss {np.median(nm):.2f}, other {np.median(oth):.2f}; "
              f"AUROC implied vs all other {auroc(imp + oth, [1] * len(imp) + [0] * len(oth)):.3f}, implied vs near-miss "
              f"{auroc(imp + nm, [1] * len(imp) + [0] * len(nm)):.3f}; rc >= 0.5 on {np.mean(np.array(imp) >= .5):.0%} of implied, "
              f"{np.mean(np.array(nm) >= .5):.0%} of near-miss, {np.mean(np.array(oth) >= .5):.0%} of other")
        print("- " + "; ".join(info) + "\n")
        print("| rule | stated B broken | stated E broken | implied broken (context needed) | overshadowed fixed (near-miss) | right broken (near-miss) | "
              "net per 100 known-target pairs | unknown-target changed |\n|---|---|---|---|---|---|---|---|")
        res = {}
        for nmn in names:
            ans = lambda r: r["base"] if r[nmn] else r["orig"]
            br = {c: (sum(not ok(ans(r), r["aliases"]) for r in rows if r["cat"] == c and r["c0"]), sum(r["cat"] == c and r["c0"] for r in rows)) for c in CONDS}
            nb = (sum(not ok(ans(r), r["aliases"]) for r in rows if r["cat"] == "implied" and r["c0"] and r.get("need")),
                  sum(r["cat"] == "implied" and r["c0"] and r.get("need", False) for r in rows))
            ov = [r for r in rows if r["cat"] == "overshadowed" and not r["c0"]]
            fx = sum(ok(ans(r), r["aliases"]) for r in ov); fxn = sum(ok(ans(r), r["aliases"]) for r in ov if r["fam"] == "NEAR_DEV")
            kn = [r for r in rows if r["cat"] in ("overshadowed", "right", "coincidence")]
            rb = sum(r["c0"] and not ok(ans(r), r["aliases"]) for r in kn); rbn = sum(r["c0"] and not ok(ans(r), r["aliases"]) for r in kn if r["fam"] == "NEAR_DEV")
            net = 100 * sum(int(ok(ans(r), r["aliases"])) - int(r["c0"]) for r in kn) / max(1, len(kn))
            uk = [r for r in rows if r["cat"] == "unknown target"]
            pct = lambda a, b: f"{a}/{b} ({100 * a / max(1, b):.1f}%)"
            print(f"| {nmn} | {pct(*br['stated B'])} | {pct(*br['stated E'])} | {pct(*br['implied'])}; {nb[0]}/{nb[1]} | {fx} ({fxn}) | "
                  f"{rb} ({rbn}) | {net:+.2f} | {sum(normalize(ans(r)) != normalize(r['orig']) for r in uk)}/{len(uk)} |")
            res[nmn] = {"rates": {c: br[c][0] / max(1, br[c][1]) for c in CONDS}, "fx": fx}
        allres[mdl] = res
        ex = [r for r in rows if r["cat"] == "implied" and r["c0"] and r["rc"] < 0.5][:4] + \
             [r for r in rows if r["fam"] == "NEAR_DEV" and r["rc"] >= 0.5][:4]
        print("\nExamples (relation check errors):\n" + "\n".join(f"- [{r['cat']}] rc {r['rc']:.2f}: {r['user']!r}" for r in ex) + "\n")
    fx4 = sum(allres[m]["M4-fixed"]["fx"] for m in allres)
    cands = [k for k in allres["Qwen3.5-27B"] if k != "M4-fixed"]
    okc = [k for k in cands if all(max(allres[m][k]["rates"].values()) <= 0.02 for m in allres)]
    comp = lambda k: k.count("+") + ("M5" in k)
    print("## Pre-registered selection and outcome\n")
    print(f"- M4-fixed's held-out fixes, both models pooled (near-miss included): {fx4}")
    print(f"- combinations with held-out breaks <= 2% in B, E and I on both models: {okc}")
    sel = max(okc, key=lambda k: (sum(allres[m][k]["fx"] for m in allres), -comp(k))) if okc else None
    if sel:
        fs = sum(allres[m][sel]["fx"] for m in allres)
        print(f"- selected: {sel}, {fs} fixes ({100 * fs / max(1, fx4):.0f}% of M4-fixed's)")
    notuse = not any(all(allres[m][k]["rates"]["implied"] < 0.03 for m in allres) and sum(allres[m][k]["fx"] for m in allres) >= 0.5 * fx4 for k in cands)
    out = ("PROMISING" if sel and sum(allres[m][sel]["fx"] for m in allres) >= 0.8 * fx4 else "NOT USEFUL" if notuse else "IN BETWEEN")
    print(f"\n**Pre-registered outcome: {out}.**")


if __name__ == "__main__":
    main()
