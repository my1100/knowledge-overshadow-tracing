"""Idea 2 (PREREG_M3SQ.md "Ideas 1 and 2"): head selection per fold and held-out evaluation of the knockout.
  python posthoc/heads_eval.py select OUTDIR      -> OUTDIR/heads.json, OUTDIR/heads.md
  python posthoc/heads_eval.py eval OUTDIR        -> OUTDIR/report.md
"""
import glob
import json
import sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, normalize, read_jsonl

ok = lambda t, al: bool(t) and alias_match(t, al)
rng = np.random.default_rng(0)


def load_score(d):
    rows, arrs = [], []
    for f in sorted(glob.glob(f"{d}/score.jsonl.shard*[0-9]")):
        A = np.load(f + ".npy")
        for l in open(f):
            r = json.loads(l)
            if "i" in r:
                r["arr"] = A[r["i"]]
            rows.append(r)
    return {r["qid"]: r for r in rows}


def label(d):
    items = {x["qid"]: x for x in read_jsonl(f"{d}/items.jsonl")}
    S = load_score(d)
    anc = {q: ok(S[q]["draft"], items[q]["aliases"]) for q in S if items[q]["family"] == "ANCHOR"}
    out = []
    for q, r in S.items():
        it = items[q]
        if it["family"] == "ANCHOR" or "arr" not in r:
            continue
        r.update({k: it[k] for k in ("aliases", "p_aliases", "kind", "cond", "family", "target", "user")})
        r["c0"] = ok(r["draft"], it["aliases"])
        if it["kind"] == "context":
            r["cat"] = "implied" if it["cond"] == "I" else f"stated {it['cond']}"
            r["need"] = it["cond"] == "I" and not ok(r["solo"], it["aliases"]) and anc.get(it.get("anchor_qid"), False)
        else:
            over = alias_match(r["draft"], it["p_aliases"]) and not r["c0"] and not is_non_answer(r["draft"])
            r["cat"] = ("unknown target" if not ok(r["solo"], it["aliases"]) else "overshadowed" if over
                        else "right" if r["c0"] else "other wrong")
        out.append(r)
    return out


def scores(rows):
    L, H = rows[0]["arr"].shape[1:]
    acc = {k: [] for k in "ISN"}
    for r in rows:
        A_ctx, A_par, A_ans, D_gold, D_draft, D_bare = r["arr"]
        if r["cat"] in ("overshadowed", "right", "other wrong") and r["n_ctx"] and not np.isnan(D_bare).any():
            acc["I"].append(A_ctx * np.maximum(0, D_bare - D_gold))
        if r["cat"].startswith("stated") and r["c0"] and r["n_ans"] and not np.isnan(D_gold).any():
            acc["S"].append(A_ans * np.maximum(0, D_gold))
        if r["cat"] == "implied" and r["c0"] and r["n_par"] and not np.isnan(D_gold).any():
            acc["N"].append(A_par * np.maximum(0, D_gold))
    return {k: (np.mean(v, 0) if v else np.zeros((L, H))) for k, v in acc.items()}, {k: len(v) for k, v in acc.items()}


def pick(sc, k, safe):
    L, H = sc["I"].shape
    excl = set()
    for key in ("S", "N") if safe else ("S",):
        flat = sc[key].ravel()
        top = np.argsort(-flat)[: int(round(0.05 * L * H))]
        excl |= {int(i) for i in top if flat[i] > 0}
    order = [int(i) for i in np.argsort(-sc["I"].ravel()) if int(i) not in excl]
    return [[i // H, i % H] for i in order[:k]], len(excl)


def cmd_select(d):
    rows = label(d)
    sets, lines = {}, ["# Idea 2: head selection (per training fold)\n"]
    for f in (0, 1):
        tr = [r for r in rows if r["fold"] == f]
        sc, n = scores(tr)
        sets[f"fold{f}"] = {}
        for k in (10, 20):
            for safe in (False, True):
                hs, ne = pick(sc, k, safe)
                sets[f"fold{f}"][f"KO-{'safe' if safe else 'paper'}-{k}"] = hs
        lines.append(f"- fold {f}: scored prompts I {n['I']}, S {n['S']}, N {n['N']}; KO-paper-10 {sets[f'fold{f}']['KO-paper-10']}; "
                     f"KO-safe-10 {sets[f'fold{f}']['KO-safe-10']}")
        flat = sc["I"].ravel(); o = np.argsort(-flat)[:20]
        lines.append(f"  top-20 intrusion heads (layer.head: score; S rank, N rank): " + ", ".join(
            f"{i // sc['I'].shape[1]}.{i % sc['I'].shape[1]}: {flat[i]:.3f} "
            f"({int((sc['S'].ravel() > sc['S'].ravel()[i]).sum())}, {int((sc['N'].ravel() > sc['N'].ravel()[i]).sum())})" for i in o))
    a, b = ({tuple(h) for h in sets[f"fold{f}"]["KO-paper-10"]} for f in (0, 1))
    lines.append(f"\nKO-paper-10 overlap between folds: {len(a & b)} of 10.")
    cats = Counter((r["fold"], r["cat"]) for r in rows)
    lines.append("\nPrompts per fold and category: " + ", ".join(f"{k}: {v}" for k, v in sorted(cats.items())))
    json.dump(sets, open(f"{d}/heads.json", "w"), indent=1)
    open(f"{d}/heads.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def boot_ci(xs, f):
    if not xs:
        return float("nan"), float("nan")
    d = np.array([f(r) for r in xs], float)
    by = defaultdict(list)
    for i, r in enumerate(xs):
        by[r["target"]].append(i)
    ts = sorted(by)
    bs = [d[np.concatenate([by[t] for t in rng.choice(ts, len(ts))])].mean() for _ in range(2000)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def cmd_eval(d):
    rows = {r["qid"]: r for r in label(d)}
    K = {}
    for f in sorted(glob.glob(f"{d}/ko.jsonl.shard*")):
        for l in open(f):
            x = json.loads(l); K.setdefault(x["qid"], x)
    for q, x in K.items():
        if q in rows:
            rows[q]["ko"] = x["ko"]
    rs = [r for r in rows.values() if r.get("ko")]
    variants = sorted({v for r in rs for v in r["ko"]})
    out = ["# Idea 2: intrusion-head knockout on OLMo-3-7B-Instruct (dev, 2-fold cross-fit, held-out)\n",
           "Each prompt is answered with head sets selected on the other fold. Prompts without a context sentence are out of scope.\n",
           "| variant | overshadowed fixed | right drafts broken | stated B/E broken | implied broken (context needed) | "
           "unknown-target changed | net per 100 known-target pairs (95% CI), fixed / broken |", "|---|---|---|---|---|---|---|"]
    verdict = {}
    for v in variants:
        g = lambda c: [r for r in rs if r["cat"] == c and v in r["ko"]]
        ov, rt, uk = g("overshadowed"), g("right"), g("unknown target")
        st = [r for r in rs if r["cat"].startswith("stated") and r["c0"] and v in r["ko"]]
        im = [r for r in g("implied") if r["c0"]]
        fx = sum(ok(r["ko"][v], r["aliases"]) for r in ov)
        br = lambda xs: sum(not ok(r["ko"][v], r["aliases"]) for r in xs)
        kn = ov + rt
        net = lambda r: int(ok(r["ko"][v], r["aliases"])) - int(r["c0"])
        lo, hi = boot_ci(kn, net)
        nb = 100 * np.mean([net(r) for r in kn]) if kn else float("nan")
        out.append(f"| {v} | {fx}/{len(ov)} ({100 * fx / max(1, len(ov)):.0f}%) | {br(rt)}/{len(rt)} ({100 * br(rt) / max(1, len(rt)):.1f}%) | "
                   f"{br(st)}/{len(st)} ({100 * br(st) / max(1, len(st)):.1f}%) | {br(im)}/{len(im)} ({100 * br(im) / max(1, len(im)):.1f}%; "
                   f"{br([r for r in im if r['need']])}/{sum(r['need'] for r in im)}) | "
                   f"{sum(normalize(r['ko'][v]) != normalize(r['draft']) for r in uk)}/{len(uk)} | "
                   f"{nb:+.2f} ({100 * lo:+.2f} to {100 * hi:+.2f}), {sum(ok(r['ko'][v], r['aliases']) and not r['c0'] for r in kn)} / "
                   f"{sum(r['c0'] and not ok(r['ko'][v], r['aliases']) for r in kn)} |")
        fr = fx / max(1, len(ov)); rates = [br(x) / max(1, len(x)) for x in (rt, st, im)]
        verdict[v] = ("promising" if fr >= 0.30 and max(rates) <= 0.02 else
                      "not useful" if fr < 0.15 or max(rates) > 0.05 else "in between")
    out.append("\nVerdict per variant: " + ", ".join(f"{k}: {v}" for k, v in verdict.items()))
    main = {k: verdict[k] for k in verdict if k.endswith("-10")}
    res = ("PROMISING" if "promising" in main.values() else
           "NOT USEFUL" if all(v == "not useful" for v in verdict.values()) else "IN BETWEEN")
    out.append(f"\n**Pre-registered outcome: {res}.** (Promising needs KO-paper-10 or KO-safe-10 to fix >= 30% with <= 2% breaks "
               "in right drafts, stated and implied; not useful = every variant fixes < 15% or breaks > 5%.)")
    ex = [r for r in rs if r["cat"] == "overshadowed"][:8]
    out.append("\nOvershadowed examples (draft -> each variant):\n")
    for r in ex:
        out.append(f"- {r['user']!r}: {r['draft']!r} -> " + "; ".join(f"{v}: {r['ko'][v]!r}" for v in variants))
    open(f"{d}/report.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    {"select": cmd_select, "eval": cmd_eval}[sys.argv[1]](sys.argv[2])
