"""Part 1 of PREREG_M3SQ.md "Abstention extension and licensing probe": M6a / M6b on dev, 2-fold cross-fit over targets.
  python posthoc/abstain_eval.py > out_abstain/report.md
"""
import json
import sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, read_jsonl
from m4fix import stated_partial
from gate_eval import ok, train_probe
from rel_eval import MODELS, load_model, grid, feasible, nfix

CONDS = ("stated B", "stated E", "implied")
NAT = ("overshadowed", "right", "coincidence", "other wrong", "unknown target")


def score(text, al):
    return 0 if (not text or is_non_answer(text)) else (1 if alias_match(text, al) else -1)


def act(r, v, trc, ta, gk):
    m5 = r["M4f"] and r["rc"] < trc
    if v == "M5":
        return "rewrite" if m5 else "draft"
    g = r[gk]
    if v == "M6a":
        return ("rewrite" if g >= ta else "abstain") if m5 else "draft"
    if r["stated"] or r["sp"] or r["rc"] >= trc:
        return "draft"
    if g >= ta:
        return "rewrite" if m5 else "draft"
    return "abstain"


def outcome(r, a):
    return {"draft": r["s_draft"], "rewrite": r["s_base"], "abstain": 0}[a]


def lost_ok(tr, fire_fn):
    """helpful-context constraint: <= 1% of right drafts lost (wrong or abstained) per condition"""
    for c in CONDS:
        xs = [r for r in tr if r["cat"] == c and r["c0"]]
        if xs and sum(outcome(r, fire_fn(r)) != 1 for r in xs) > 0.01 * len(xs):
            return False
    return True


def boot(xs, f, rng):
    d = np.array([f(r) for r in xs], float)
    by = defaultdict(list)
    for i, r in enumerate(xs):
        by[r["target"]].append(i)
    ts = sorted(by)
    bs = [d[np.concatenate([by[t] for t in rng.choice(ts, len(ts))])].mean() for _ in range(2000)]
    return 100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))


def main():
    pal = {}
    for f in ("out_m3sq/items.jsonl", "out_9b_dev/items.jsonl", "out_9b_dev2/items.jsonl", "out_nearmiss_dev/items.jsonl",
              "out_implied_dev/items_all.jsonl"):
        for x in read_jsonl(f):
            pal[x["qid"]] = x.get("p_aliases") or []
    VARS = [("M6a", "probe"), ("M6a", "conf"), ("M6b", "probe"), ("M6b", "conf")]
    res, sel_rows = {}, {}
    print("# Abstention extension (M6) on dev: 2-fold cross-fit over targets, held-out\n")
    print("Scores: right +1, abstain 0, wrong -1 (a draft that is already a non-answer counts 0). U = (right - wrong) per 100 prompts.\n")
    for mdl, sets in MODELS.items():
        rng = np.random.default_rng(0)
        rows = load_model(sets)
        for r in rows:
            r["sp"] = stated_partial(r, r["user"])
            r["s_draft"], r["s_base"] = score(r["orig"], r["aliases"]), score(r["base"], r["aliases"])
            r["pa"] = alias_match(r["orig"], pal.get(r["qid"], [])) and not r["c0"] and not is_non_answer(r["orig"])
            r["g_conf"] = r["conf"]
        info = []
        for f in (0, 1):
            tr, te = [r for r in rows if r["fold"] != f], [r for r in rows if r["fold"] == f]
            P = train_probe(tr)
            for r, s in zip(tr, P["oof"]): r["g_probe"] = float(s)
            for r, s in zip(te, P["probe"](te)): r["g_probe"] = float(s)
            best = None
            for t in list(grid([r["rc"] for r in tr], 40)) + [1.01]:
                fire = lambda r, t=t: r["M4f"] and r["rc"] < t
                if feasible(tr, fire):
                    n = nfix(tr, fire)
                    if best is None or n > best[0]:
                        best = (n, t)
            trc = best[1] if best else -1.0
            for r in te:
                r["trc"] = trc; r["act M5"] = act(r, "M5", trc, None, None)
            line = f"fold {f}: tau_rc {trc:.3f}"
            for v, g in VARS:
                gk = f"g_{g}"
                natr = [r for r in tr if r["cat"] in NAT]
                cands = [-np.inf] + list(grid([r[gk] for r in tr], 80)) + [np.inf]
                bt = None
                for ta in cands:
                    fn = lambda r, ta=ta: act(r, v, trc, ta, gk)
                    if not lost_ok(tr, fn):
                        continue
                    u = sum(outcome(r, fn(r)) for r in natr)
                    if bt is None or u > bt[0]:
                        bt = (u, ta)
                ta = bt[1] if bt else -np.inf
                line += f"; {v}+{g} tau_a {ta:.3f}"
                for r in te:
                    r[f"act {v}+{g}"] = act(r, v, trc, ta, gk)
            info.append(line)
        nat = [r for r in rows if r["cat"] in NAT]
        kn = [r for r in nat if r["cat"] != "unknown target"]; uk = [r for r in nat if r["cat"] == "unknown target"]
        print(f"## {mdl}\n\n- {len(nat)} natural prompts ({len(kn)} known target, {len(uk)} unknown target); "
              f"unknown-target drafts that are the partner's answer: {sum(r['pa'] for r in uk)}")
        print("- " + "; ".join(info) + "\n")
        print("| method | U per 100 natural | dU vs M5 (95% CI) | known: right / wrong / abstain | unknown: right / wrong / abstain | "
              "M5 fixes kept | unknown partner-answer drafts left | lost in B / E / I |\n|---|---|---|---|---|---|---|---|")
        res[mdl] = {}
        m5fix = [r for r in kn if r["cat"] == "overshadowed" and outcome(r, r["act M5"]) == 1]
        for name in ["draft", "M5"] + [f"{v}+{g}" for v, g in VARS]:
            a = (lambda r: "draft") if name == "draft" else (lambda r, k=f"act {name}": r[k])
            o = lambda r: outcome(r, a(r))
            U = 100 * np.mean([o(r) for r in nat])
            if name in ("draft", "M5"):
                dci = "–"
                lo = None
            else:
                d = np.mean([o(r) - outcome(r, r["act M5"]) for r in nat]) * 100
                lo, hi = boot(nat, lambda r: o(r) - outcome(r, r["act M5"]), rng)
                dci = f"{d:+.2f} ({lo:+.2f} to {hi:+.2f})"
            cnt = lambda xs: "/".join(str(sum(o(r) == k for r in xs)) for k in (1, -1, 0))
            kept = sum(o(r) == 1 for r in m5fix)
            left = sum(r["pa"] and a(r) != "abstain" and (a(r) == "draft" or alias_match(r["base"], pal.get(r["qid"], []))) for r in uk)
            lost = {c: (sum(o(r) != 1 for r in rows if r["cat"] == c and r["c0"]), sum(r["cat"] == c and r["c0"] for r in rows)) for c in CONDS}
            print(f"| {name} | {U:+.2f} | {dci} | {cnt(kn)} | {cnt(uk)} | {kept}/{len(m5fix)} | {left} | "
                  + " / ".join(f"{lost[c][0]}/{lost[c][1]}" for c in CONDS) + " |")
            res[mdl][name] = {"lo": lo, "d": None if lo is None else float(np.mean([o(r) - outcome(r, r['act M5']) for r in nat])),
                              "kept": kept / max(1, len(m5fix)), "loss": max(lost[c][0] / max(1, lost[c][1]) for c in CONDS),
                              "sumd": float(sum(o(r) - outcome(r, r["act M5"]) for r in nat))}
        ex = [r for r in uk if r["pa"] and r["act M6a+probe"] == "abstain"][:3] + [r for r in kn if r["c0"] and r["act M6b+probe"] == "abstain"][:3]
        print("\nExamples (M6a abstains on a partner-answer draft; M6b abstains on a right draft):\n" +
              "\n".join(f"- [{r['cat']}] {r['user']!r}: draft {r['orig']!r}, rewrite {r['base']!r}" for r in ex) + "\n")
    names = [f"{v}+{g}" for v, g in VARS]
    okv = [n for n in names if all(res[m][n]["loss"] <= 0.02 for m in res)]
    order = {n: i for i, n in enumerate(["M6a+conf", "M6a+probe", "M6b+conf", "M6b+probe"])}
    print("## Pre-registered selection and outcome\n")
    print(f"- variants with held-out losses <= 2% in B, E and I on both models: {okv}")
    sel = max(okv, key=lambda n: (sum(res[m][n]["sumd"] for m in res), -order[n])) if okv else None
    if sel:
        print(f"- selected: {sel}; dU CI lower bound {', '.join(f'{m} {res[m][sel]['lo']:+.2f}' for m in res)}; "
              f"M5 fixes kept {', '.join(f'{m} {100 * res[m][sel]['kept']:.0f}%' for m in res)}")
    prom = sel and all(res[m][sel]["lo"] > 0 and res[m][sel]["kept"] >= 0.8 for m in res)
    notu = all(all(res[m][n]["d"] <= 0 for m in res) for n in okv) if okv else True
    print(f"\n**Pre-registered outcome: {'PROMISING' if prom else 'NOT USEFUL' if notu else 'IN BETWEEN'}.**")


if __name__ == "__main__":
    main()
