"""Part 2 of PREREG_M3SQ.md "Abstention extension and licensing probe": licensing probe (LP) on dev, 2-fold cross-fit.
  python posthoc/license_eval.py > out_lic/report.md
"""
import csv
import glob
import hashlib
import json
import sys
from collections import Counter
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import normalize
from gate_eval import auroc, fit_lr, ok
from rel_eval import MODELS, load_model, grid, feasible, nfix

CONDS = ("stated B", "stated E", "implied")
csv.field_size_limit(10 ** 8)
PROP = {str(r["id"]): r["prop"] for r in csv.DictReader(open("data_context/popQA.tsv"), delimiter="\t")}


def attach(rows, sets):
    H = {}
    for rec, gate, items, rel in sets:
        lic = rel.replace("out_rel/", "out_lic/")
        for f in sorted(glob.glob(f"{lic}.shard*[0-9]")):
            Z = np.load(f + ".npz"); A, Rr = Z["H_ans"], Z["H_rel"]
            for l in open(f):
                x = json.loads(l); H[x["qid"]] = (A[x["h"]], Rr[x["h"]])
    out = [r for r in rows if r["qid"] in H]
    for r in out:
        r["La"], r["Lr"] = H[r["qid"]]
        r["lab"] = int(r["cat"] == "implied")
        r["prop"] = PROP.get(str(r["target"]), "?")
    return out


def X(rs, pos, j):
    return np.stack([(r["La"] if pos == "ans" else r["Lr"])[j].astype(np.float32) for r in rs])


def train(tr):
    y = np.array([r["lab"] for r in tr], float)
    inner = np.array([int(hashlib.md5(f"inner:{r['target']}".encode()).hexdigest()[:8], 16) % 3 for r in tr])
    best = None
    for pos in ("ans", "rel"):
        for j in range(tr[0]["La"].shape[0]):
            Xt = X(tr, pos, j)
            for lam in (1e-2, 1e-1, 1.0):
                oof = np.zeros(len(tr))
                for k in range(3):
                    m = fit_lr(Xt[inner != k], y[inner != k], lam); oof[inner == k] = m(Xt[inner == k])
                a = auroc(oof, y)
                if best is None or a > best[0]:
                    best = (a, pos, j, lam, oof)
    a, pos, j, lam, oof = best
    m = fit_lr(X(tr, pos, j), y, lam)
    return {"auc": a, "pos": pos, "j": j, "lam": lam, "oof": oof, "f": lambda rs: m(X(rs, pos, j))}


def choose(tr, fire_of, grids):
    best = None
    for params in grids:
        fire = fire_of(*params)
        if feasible(tr, fire):
            n = nfix(tr, fire)
            if best is None or n > best[0]:
                best = (n, params)
    return best[1] if best else None


def main():
    res = {}
    print("# Licensing probe (LP) on dev: 2-fold cross-fit over targets, held-out\n")
    for mdl, sets in MODELS.items():
        rows = attach(load_model(sets), sets)
        info = []
        for f in (0, 1):
            tr, te = [r for r in rows if r["fold"] != f], [r for r in rows if r["fold"] == f]
            P = train(tr)
            for r, s in zip(tr, P["oof"]): r["lp"] = float(s)
            for r, s in zip(te, P["f"](te)): r["lp"] = float(s)
            info.append(f"fold {f}: {P['pos']} prompt, layer #{P['j']}, lambda {P['lam']}, inner AUROC {P['auc']:.3f}")
            if f == 0:
                best_cfg = (P["pos"], P["j"], P["lam"])
            rcg = list(grid([r["rc"] for r in tr], 40)) + [1.01]
            lpg = list(grid([r["lp"] for r in tr], 60)) + [np.inf]
            rules = {
                "M5-tuned": (lambda t: (lambda r: r["M4f"] and r["rc"] < t), [(t,) for t in rcg]),
                "M5-LP": (lambda t: (lambda r: r["M4f"] and r["lp"] < t), [(t,) for t in lpg]),
                "M5-LP+rc": (lambda a, b: (lambda r: r["M4f"] and r["lp"] < a and r["rc"] < b),
                             [(a, b) for a in lpg[::2] for b in rcg[::2]]),
            }
            for name, (mk, gr) in rules.items():
                p = choose(tr, mk, gr)
                fire = mk(*p) if p else (lambda r: False)
                for r in te:
                    r[name] = fire(r)
        print(f"## {mdl}\n\n- {len(rows)} prompts; implied {sum(r['lab'] for r in rows)}")
        imp = [r for r in rows if r["lab"]]; nm = [r for r in rows if r["fam"] == "NEAR_DEV"]; oth = [r for r in rows if not r["lab"]]
        for key in ("lp", "rc"):
            print(f"- {key}: held-out AUROC implied vs all other {auroc([r[key] for r in imp + oth], [1] * len(imp) + [0] * len(oth)):.3f}, "
                  f"implied vs near-miss {auroc([r[key] for r in imp + nm], [1] * len(imp) + [0] * len(nm)):.3f}")
        print("- " + "; ".join(info))
        # leave-one-relation-out template transfer (configuration fixed to fold 0's choice)
        pos, j, lam = best_cfg
        aucs = []
        for rel in sorted({r["prop"] for r in imp}):
            test = [r for r in rows if (r["lab"] or r["fam"] == "NEAR_DEV") and r["prop"] == rel]
            ti, tn = [r for r in test if r["lab"]], [r for r in test if not r["lab"]]
            if len(ti) < 10 or len(tn) < 10:
                continue
            trn = [r for r in rows if not ((r["lab"] or r["fam"] == "NEAR_DEV") and r["prop"] == rel)]
            m = fit_lr(X(trn, pos, j), np.array([r["lab"] for r in trn], float), lam)
            s = m(X(test, pos, j))
            aucs.append((rel, auroc(s, [r["lab"] for r in test]), len(ti), len(tn)))
        mean_loro = float(np.mean([a for _, a, _, _ in aucs])) if aucs else float("nan")
        print(f"- leave-one-relation-out AUROC, implied vs near-miss: mean {mean_loro:.3f} ("
              + ", ".join(f"{rel} {a:.2f} [{ni}/{nn}]" for rel, a, ni, nn in aucs) + ")\n")
        print("| rule | stated B broken | stated E broken | implied broken (context needed) | overshadowed fixed (near-miss) | right broken | net per 100 known |\n|---|---|---|---|---|---|---|")
        res[mdl] = {"loro": mean_loro}
        for name in ("M4-fixed", "M5-tuned", "M5-LP", "M5-LP+rc"):
            fire = (lambda r: r["M4f"]) if name == "M4-fixed" else (lambda r, k=name: r[k])
            ans = lambda r: r["base"] if fire(r) else r["orig"]
            br = {c: (sum(not ok(ans(r), r["aliases"]) for r in rows if r["cat"] == c and r["c0"]), sum(r["cat"] == c and r["c0"] for r in rows)) for c in CONDS}
            nb = (sum(not ok(ans(r), r["aliases"]) for r in rows if r["cat"] == "implied" and r["c0"] and r.get("need")),
                  sum(r["cat"] == "implied" and r["c0"] and r.get("need", False) for r in rows))
            ov = [r for r in rows if r["cat"] == "overshadowed" and not r["c0"]]
            fx = sum(ok(ans(r), r["aliases"]) for r in ov); fxn = sum(ok(ans(r), r["aliases"]) for r in ov if r["fam"] == "NEAR_DEV")
            kn = [r for r in rows if r["cat"] in ("overshadowed", "right", "coincidence")]
            rb = sum(r["c0"] and not ok(ans(r), r["aliases"]) for r in kn)
            net = 100 * sum(int(ok(ans(r), r["aliases"])) - int(r["c0"]) for r in kn) / max(1, len(kn))
            pct = lambda a, b: f"{a}/{b} ({100 * a / max(1, b):.1f}%)"
            print(f"| {name} | {pct(*br['stated B'])} | {pct(*br['stated E'])} | {pct(*br['implied'])}; {nb[0]}/{nb[1]} | {fx} ({fxn}) | {rb} | {net:+.2f} |")
            res[mdl][name] = {"fx": fx, "loss": max(br[c][0] / max(1, br[c][1]) for c in CONDS)}
        print()
    q9, q27 = res["Qwen3.5-9B"], res["Qwen3.5-27B"]
    lp_ok = [n for n in ("M5-LP", "M5-LP+rc") if q9[n]["loss"] <= 0.02 and q9[n]["fx"] > q9["M5-tuned"]["fx"]
             and q27[n]["loss"] <= 0.02 and q27[n]["fx"] >= 0.95 * q27["M5-tuned"]["fx"]]
    prom = bool(lp_ok) and q9["loro"] >= 0.90 and q27["loro"] >= 0.90
    beats9 = any(q9[n]["loss"] <= 0.02 and q9[n]["fx"] > q9["M5-tuned"]["fx"] for n in ("M5-LP", "M5-LP+rc"))
    notu = (not beats9) or q9["loro"] < 0.80
    print("## Pre-registered outcome\n")
    print(f"- LP rules meeting the promising conditions on fixes and breaks: {lp_ok}; leave-one-relation-out AUROC 27B "
          f"{q27['loro']:.3f}, 9B {q9['loro']:.3f}")
    print(f"\n**Pre-registered outcome: {'PROMISING' if prom else 'NOT USEFUL' if notu else 'IN BETWEEN'}.**")


if __name__ == "__main__":
    main()
