"""Idea 1 (PREREG_M3SQ.md "Ideas 1 and 2"): subject-knowledge gate on M4's rewrite, 2-fold cross-fit on dev.
  python posthoc/gate_eval.py > out_gate/report.md
"""
import glob
import hashlib
import json
import sys
from collections import Counter, defaultdict
import numpy as np
import torch
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, normalize, read_jsonl
from m4fix import rule as m4rule

torch.set_num_threads(8)
ok = lambda t, al: bool(t) and alias_match(t, al)
fold_of = lambda t: int(hashlib.md5(f"fold:{t}".encode()).hexdigest()[:8], 16) % 2
rng = np.random.default_rng(0)
MODELS = {"Qwen3.5-27B": [("out_m3sq", "out_gate/q27/dev", "out_m3sq/items.jsonl"),
                          ("out_implied_dev/q27", "out_gate/q27/impdev", "out_implied_dev/items_all.jsonl")],
          "Qwen3.5-9B": [("out_9b_dev", "out_gate/q9/dev", "out_9b_dev/items.jsonl"),
                         ("out_9b_dev2", "out_gate/q9/dev2", "out_9b_dev2/items.jsonl"),
                         ("out_implied_dev/q9", "out_gate/q9/impdev", "out_implied_dev/items_all.jsonl")]}
CONDS = ("stated B", "stated E", "implied")


def shards(p):
    d = {}
    for f in sorted(glob.glob(f"{p}.shard*")):
        if f.endswith(".npz"):
            continue
        for l in open(f):
            x = json.loads(l); d.setdefault(x["qid"], x)
    return d


def load_model(sets):
    rows = []
    for rec, gate, items in sets:
        R, B = shards(f"{rec}/results.jsonl"), shards(f"{rec}/baseline.jsonl")
        I = {x["qid"]: x for x in read_jsonl(items)}
        for f in sorted(glob.glob(f"{gate}.shard*[0-9]")):
            Z = np.load(f + ".npz")
            ZS, ZE = Z["H_subj"], Z["H_end"]
            for l in open(f):
                g = json.loads(l)
                q = g["qid"]
                if q not in R or q not in B:
                    continue
                r, b, it = dict(R[q]), B[q], I[q]
                r["user"], r["base"], r["c0"] = it["user"], b["baseline"], ok(r["orig"], it["aliases"])
                r["aliases"], r["target"] = it["aliases"], it["target"]
                r["y"] = ok(b["baseline"], it["aliases"])
                r["conf"] = g.get("conf", -1.0)
                r["Hs"] = ZS[g["h"]] if "h" in g else None
                r["He"] = ZE[g["h"]] if "h" in g else None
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
                r["cat"], r["fam"], r["fold"] = cat, fam, fold_of(it["target"])
                r["M4f"] = m4rule(r, it["user"], "AB")
                rows.append(r)
    return rows


def fit_lr(X, y, lam):
    X = torch.tensor(X, dtype=torch.float32); y = torch.tensor(y, dtype=torch.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Xs = (X - mu) / sd
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def clo():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xs @ w + b, y) + lam * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(clo)
    w_, b_ = w.detach(), b.detach()
    return lambda Z: (((torch.tensor(Z, dtype=torch.float32) - mu) / sd) @ w_ + b_).numpy()


def auroc(s, y):
    s, y = np.asarray(s), np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    r = s.argsort().argsort() + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def feats(rs, pos, j):
    return np.stack([(r["Hs"] if pos == "subj" else r["He"])[j].astype(np.float32) for r in rs])


def train_probe(tr):
    tr = [r for r in tr if r["Hs"] is not None]
    y = np.array([r["y"] for r in tr], float)
    inner = np.array([int(hashlib.md5(f"inner:{r['target']}".encode()).hexdigest()[:8], 16) % 3 for r in tr])
    best = None
    for pos in ("subj", "end"):
        for j in range(tr[0]["Hs"].shape[0]):
            X = feats(tr, pos, j)
            for lam in (1e-3, 1e-2, 1e-1):
                oof = np.zeros(len(tr))
                for k in range(3):
                    m = fit_lr(X[inner != k], y[inner != k], lam)
                    oof[inner == k] = m(X[inner == k])
                a = auroc(oof, y)
                if best is None or a > best[0]:
                    best = (a, pos, j, lam, oof)
    a, pos, j, lam, oof = best
    m = fit_lr(feats(tr, pos, j), y, lam)
    lc = lambda c: np.log(np.clip(c, 1e-6, 1 - 1e-6) / (1 - np.clip(c, 1e-6, 1 - 1e-6)))
    comb = fit_lr(np.stack([oof, lc(np.array([r["conf"] for r in tr]))], 1), y, 1e-4)
    oof_both = comb(np.stack([oof, lc(np.array([r["conf"] for r in tr]))], 1))
    return {"auroc_inner": a, "pos": pos, "layer_idx": j, "lam": lam, "oof": oof, "oof_both": oof_both,
            "probe": lambda rs: m(feats(rs, pos, j)),
            "both": lambda rs: comb(np.stack([m(feats(rs, pos, j)), lc(np.array([r["conf"] for r in rs]))], 1))}


BASE = {"R1 M4-fixed": lambda r: r["M4f"], "R2 R_keeps, not stated": lambda r: r["R_keeps"] and not r["stated"],
        "R3 R_keeps": lambda r: r["R_keeps"], "R4 gate alone": lambda r: True}


def choose_tau(tr, base, key):
    cand = sorted({r[key] for r in tr if base(r)})
    need = {c: [r for r in tr if r["cat"] == c and r["c0"] and base(r)] for c in CONDS}
    nright = {c: sum(r["cat"] == c and r["c0"] for r in tr) for c in CONDS}
    for t in cand:
        if all(sum(r[key] >= t and not r["y"] for r in need[c]) <= 0.01 * nright[c] for c in CONDS if nright[c]):
            return t
    return float("inf")


def main():
    allres, lines = {}, []
    print("# Idea 1: subject-knowledge gate on M4's rewrite (dev, 2-fold cross-fit over targets, held-out)\n")
    for mdl, sets in MODELS.items():
        rows = load_model(sets)
        rows = [r for r in rows if r["Hs"] is not None or not r.get("base")]
        for r in rows:
            r["g_oracle"] = float(r["y"])
        info = []
        for f in (0, 1):
            tr, te = [r for r in rows if r["fold"] != f], [r for r in rows if r["fold"] == f]
            trH, teH = [r for r in tr if r["Hs"] is not None], [r for r in te if r["Hs"] is not None]
            P = train_probe(trH)
            info.append(f"fold {f}: probe at {P['pos']} layer #{P['layer_idx']}, lambda {P['lam']}, inner AUROC {P['auroc_inner']:.3f}")
            for r in tr:
                r["tr_probe"] = r["tr_both"] = -np.inf
            for r, s1, s2 in zip(trH, P["oof"], P["oof_both"]):
                r["tr_probe"], r["tr_both"] = float(s1), float(s2)
            for r in te:
                r["g_probe"] = r["g_both"] = -np.inf
            for r, s1, s2 in zip(teH, P["probe"](teH), P["both"](teH)):
                r["g_probe"], r["g_both"] = float(s1), float(s2)
            for bn, base in BASE.items():
                b2 = lambda r, base=base: r["Hs"] is not None and bool(base(r))
                for gk in ("conf", "probe", "both", "oracle"):
                    trk = {"conf": "conf", "probe": "tr_probe", "both": "tr_both", "oracle": "g_oracle"}[gk]
                    tek = {"conf": "conf", "probe": "g_probe", "both": "g_both", "oracle": "g_oracle"}[gk]
                    tau = choose_tau(tr, b2, trk)
                    for r in te:
                        r[(bn, gk)] = b2(r) and r[tek] >= tau
        ev = [r for r in rows]
        with open(f"out_gate/heldout_{mdl}.jsonl", "w") as fo:
            for r in ev:
                fo.write(json.dumps({k: (bool(r[k]) if isinstance(r[k], (bool, np.bool_)) else r[k]) for k in
                                     ("qid", "cat", "fam", "c0", "y", "M4f", "R_keeps", "stated", "conf", "g_probe", "g_both")}
                                    | {"need": bool(r.get("need", False)), "has": r["Hs"] is not None,
                                       "base": r["base"], "orig": r["orig"], "user": r["user"]}, ensure_ascii=False) + "\n")
        y = np.array([r["y"] for r in ev if r["Hs"] is not None])
        print(f"## {mdl}\n")
        print(f"- {len(ev)} dev prompts; categories: {dict(Counter(r['cat'] for r in ev))}")
        print(f"- rewrite answer right on {int(y.sum())} of {len(y)}; held-out AUROC conf {auroc([r['conf'] for r in ev if r['Hs'] is not None], y):.3f}, "
              f"probe {auroc([r['g_probe'] for r in ev if r['Hs'] is not None], y):.3f}, both {auroc([r['g_both'] for r in ev if r['Hs'] is not None], y):.3f}")
        print("- " + "; ".join(info) + "\n")
        print("| rule | gate | stated B broken | stated E broken | implied broken (context needed) | overshadowed fixed (M4-fixed) | "
              "right broken | net per 100 known-target pairs | unknown-target changed |\n|---|---|---|---|---|---|---|---|---|")
        res = {}
        combos = [("M4-fixed (no gate)", "-")] + [(bn, gk) for bn in BASE for gk in ("conf", "probe", "both", "oracle")]
        for bn, gk in combos:
            fire = (lambda r: r["M4f"]) if gk == "-" else (lambda r, k=(bn, gk): r[k])
            ans = lambda r: r["base"] if fire(r) else r["orig"]
            br = {c: (sum(not ok(ans(r), r["aliases"]) for r in ev if r["cat"] == c and r["c0"]),
                      sum(r["cat"] == c and r["c0"] for r in ev)) for c in CONDS}
            needb = (sum(not ok(ans(r), r["aliases"]) for r in ev if r["cat"] == "implied" and r["c0"] and r.get("need")),
                     sum(r["cat"] == "implied" and r["c0"] and r.get("need", False) for r in ev))
            ov = [r for r in ev if r["cat"] == "overshadowed"]
            fx, fx4 = sum(ok(ans(r), r["aliases"]) for r in ov), sum(r["M4f"] and ok(r["base"], r["aliases"]) for r in ov)
            kn = [r for r in ev if r["cat"] in ("overshadowed", "right", "coincidence")]
            rb = sum(r["c0"] and not ok(ans(r), r["aliases"]) for r in kn if r["cat"] != "overshadowed")
            net = 100 * sum(int(ok(ans(r), r["aliases"])) - int(r["c0"]) for r in kn) / max(1, len(kn))
            uk = [r for r in ev if r["cat"] == "unknown target"]
            ch = sum(normalize(ans(r)) != normalize(r["orig"]) for r in uk)
            pct = lambda a, b: f"{a}/{b} ({100 * a / max(1, b):.1f}%)"
            print(f"| {bn} | {gk} | {pct(*br['stated B'])} | {pct(*br['stated E'])} | {pct(*br['implied'])}; {needb[0]}/{needb[1]} | "
                  f"{fx} ({fx4}) | {rb} | {net:+.2f} | {ch}/{len(uk)} |")
            res[(bn, gk)] = {"rates": {c: br[c][0] / max(1, br[c][1]) for c in CONDS}, "fx": fx, "fx4": fx4}
        allres[mdl] = res
        print()
    # selection and outcome (pre-registered)
    cands = [k for k in allres["Qwen3.5-27B"] if k[1] not in ("-", "oracle")]
    okc = [k for k in cands if all(max(allres[m][k]["rates"].values()) <= 0.02 for m in allres)]
    fx4 = sum(allres[m][("M4-fixed (no gate)", "-")]["fx"] for m in allres)
    simp = {"conf": 0, "probe": 1, "both": 2}
    rorder = {b: i for i, b in enumerate(["R4 gate alone", "R3 R_keeps", "R2 R_keeps, not stated", "R1 M4-fixed"])}
    print("## Pre-registered selection and outcome\n")
    print(f"- M4-fixed's held-out fixes, both models pooled: {fx4}")
    print(f"- combinations with held-out breaks <= 2% in B, E and I on both models: {len(okc)}")
    sel = None
    if okc:
        sel = max(okc, key=lambda k: (sum(allres[m][k]["fx"] for m in allres), -simp[k[1]], -rorder[k[0]]))
        fs = sum(allres[m][sel]["fx"] for m in allres)
        print(f"- selected: {sel[0]} + {sel[1]} gate, {fs} fixes ({100 * fs / max(1, fx4):.0f}% of M4-fixed's)")
    notuse = not any(all(allres[m][k]["rates"]["implied"] < 0.03 for m in allres)
                     and sum(allres[m][k]["fx"] for m in allres) >= 0.5 * fx4 for k in cands)
    out = ("PROMISING" if sel and sum(allres[m][sel]["fx"] for m in allres) >= 0.8 * fx4 else
           "NOT USEFUL" if notuse else "IN BETWEEN")
    print(f"\n**Pre-registered outcome: {out}.**")


if __name__ == "__main__":
    main()
