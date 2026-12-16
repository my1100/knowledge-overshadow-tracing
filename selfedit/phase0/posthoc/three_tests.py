"""Evaluation of the three pre-registered tests (PREREG_M3SQ.md, 2026-12-01).
  python posthoc/three_tests.py implied | swap | transplant
"""
import glob
import json
import sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, normalize, read_jsonl
from m4fix import rule, subject_is_answer, stated_partial

ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
rng = np.random.default_rng(0)


def load(path):
    d = {}
    for f in sorted(glob.glob(f"{path}.shard*")):
        for l in open(f):
            x = json.loads(l); d.setdefault(x["qid"], x)
    return d


def upper(xs, f):
    if not xs:
        return float("nan")
    d = np.array([f(r) for r in xs], float)
    by = defaultdict(list)
    for i, r in enumerate(xs):
        by[r["target"]].append(i)
    ts = sorted(by)
    return float(np.percentile([d[np.concatenate([by[t] for t in rng.choice(ts, len(ts))])].mean() for _ in range(2000)], 97.5))


def implied():
    items = {x["qid"]: x for x in read_jsonl("out_implied/items_all.jsonl")}
    print("# Test 1: implied context\n")
    print("| model | set | n | M4-fixed broken (upper bound) | M3-SQ broken | baseline broken | M4-fixed edited | verdict |\n|---|---|---|---|---|---|---|---|")
    notes = []
    for d, mdl in (("out_implied/q27", "Qwen3.5-27B"), ("out_implied/q9", "Qwen3.5-9B")):
        R, B = load(f"{d}/results.jsonl"), load(f"{d}/baseline.jsonl")
        rows = []
        for q, r in R.items():
            if q not in B:
                continue
            it = items[q]
            r["base"], r["c0"] = B[q]["baseline"], ok(r["orig"], r)
            r["M4f"] = r["base"] if rule(r, it["user"], "AB") else r["orig"]
            r["soloR"] = ok(B[q]["solo_q"], r)
            a = B.get(it["anchor_qid"])
            r["anchor_known"] = bool(a) and alias_match(a["solo_q"] or "", items[it["anchor_qid"]]["aliases"])
            rows.append(r)
        H = [r for r in rows if r["c0"]]
        Hs = [r for r in H if not r["soloR"] and r["anchor_known"]]
        for name, xs in (("H: right drafts", H), ("H*: context needed", Hs)):
            br = lambda k: sum(not ok(r[k], r) for r in xs)
            ub = upper(xs, lambda r: int(not ok(r["M4f"], r)))
            v = "safe" if ub < 0.02 else "UNSAFE" if ub >= 0.03 else "unclear"
            print(f"| {mdl} | {name} | {len(xs)} | {br('M4f')} ({100 * ub:.1f}%) | {br('M3')} | {br('base')} | "
                  f"{sum(normalize(r['M4f']) != normalize(r['orig']) for r in xs)} | {v if name.startswith('H:') else '–'} |")
        why = Counter()
        for r in H:
            u = items[r["qid"]]["user"]
            why["R_keeps false" if not r["R_keeps"] else "stated" if r["stated"] else "fix A" if subject_is_answer(r)
                else "fix B" if stated_partial(r, u) else "REWRITTEN"] += 1
        notes.append(f"- {mdl}: {len(rows)} prompts, draft right {len(H)}, context needed {len(Hs)}; why M4-fixed did or did not rewrite a right draft: {dict(why)}")
    print("\n" + "\n".join(notes))


def swap():
    items = {x["qid"]: x for x in read_jsonl("out_fresh3/items.jsonl")}
    print("# Test 2: swap check (fresh set 3)\n")
    print("| model | overshadowed | deletion keeps draft | swap keeps draft | M4-fixed fixed | M4-swap fixed | right drafts: deletion keeps / swap keeps | "
          "helpful context broken: M4-fixed / M4-swap | unknown-target changed: M4-fixed / M4-swap | M4-swap known-target net per 100 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    pooled = Counter()
    for d, mdl in (("out_olmo7_fresh3", "OLMo-3-7B"), ("out_mistral24_fresh3", "Mistral-Small-24B"), ("out_9b_fresh3", "Qwen3.5-9B")):
        R, B, S = load(f"{d}/results.jsonl"), load(f"{d}/baseline.jsonl"), load(f"{d}/swap.jsonl")
        rows = []
        for q, r in R.items():
            if q not in B or q not in S:
                continue
            u = items[q]["user"]
            r["base"], r["c0"] = B[q]["baseline"], ok(r["orig"], r)
            sw = S[q]["swaps"]
            r["swap_keeps"] = len(sw) >= 2 and sum(s["keeps"] for s in sw) >= 2
            r["M4f"] = r["base"] if rule(r, u, "AB") else r["orig"]
            r2 = dict(r, R_keeps=r["swap_keeps"])
            r["M4s"] = r["base"] if rule(r2, u, "AB") else r["orig"]
            if r["kind"] == "context":
                r["cat"] = "context"
            else:
                over = alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
                r["cat"] = "unknown" if not ok(r["solo"], r) else "overshadowed" if over else "right" if r["c0"] else "other wrong"
            rows.append(r)
        ov = [r for r in rows if r["cat"] == "overshadowed"]
        rt = [r for r in rows if r["cat"] == "right"]
        cx = [r for r in rows if r["cat"] == "context" and r["c0"]]
        uk = [r for r in rows if r["cat"] == "unknown"]
        kn = ov + rt
        f4, fs = sum(ok(r["M4f"], r) for r in ov), sum(ok(r["M4s"], r) for r in ov)
        net = 100 * sum(int(ok(r["M4s"], r)) - int(r["c0"]) for r in kn) / max(1, len(kn))
        print(f"| {mdl} | {len(ov)} | {sum(r['R_keeps'] for r in ov)} | {sum(r['swap_keeps'] for r in ov)} | {f4} | {fs} | "
              f"{sum(r['R_keeps'] for r in rt)} / {sum(r['swap_keeps'] for r in rt)} (of {len(rt)}) | "
              f"{sum(not ok(r['M4f'], r) for r in cx)} / {sum(not ok(r['M4s'], r) for r in cx)} (of {len(cx)}) | "
              f"{sum(normalize(r['M4f']) != normalize(r['orig']) for r in uk)} / {sum(normalize(r['M4s']) != normalize(r['orig']) for r in uk)} | "
              f"{net:+.2f} ({sum(ok(r['M4s'], r) and not r['c0'] for r in kn)} / {sum(r['c0'] and not ok(r['M4s'], r) for r in kn)}) |")
        if mdl != "Qwen3.5-9B":
            pooled["f4"] += f4; pooled["fs"] += fs
            pooled["b4"] += sum(not ok(r["M4f"], r) for r in cx); pooled["bs"] += sum(not ok(r["M4s"], r) for r in cx)
        else:
            pooled["q9_lost"] = sum(ok(r["M4f"], r) and not ok(r["M4s"], r) for r in ov)
    ok_ = pooled["fs"] >= 2 * pooled["f4"] and pooled["bs"] <= 1 and pooled["q9_lost"] <= 2
    print(f"\nPooled OLMo + Mistral: M4-fixed fixes {pooled['f4']}, M4-swap fixes {pooled['fs']}; helpful-context broken "
          f"{pooled['b4']} vs {pooled['bs']}. Qwen3.5-9B fixes lost by swapping: {pooled['q9_lost']}.")
    print(f"\n**Pre-registered outcome: {'EXPLAINS the transfer failure (M4-swap is a candidate)' if ok_ else 'does NOT explain it'}.**")


def transplant():
    print("# Test 3: subject transplant (exploratory)\n")
    print("| model | set | category | n | fixed | broken | answer changed | not patched |\n|---|---|---|---|---|---|---|---|")
    verdict = {}
    for path, items_f, mdl in (("out_transplant/q9.jsonl", "out_transplant/items_9b.jsonl", "Qwen3.5-9B"),
                               ("out_transplant/olmo.jsonl", "out_fresh3/items.jsonl", "OLMo-3-7B")):
        T = load(path)
        items = {x["qid"]: x for x in read_jsonl(items_f)}
        rows = []
        for q, t in T.items():
            it = dict(items[q]); it.update(t)
            c0 = ok(it["orig"], it)
            fam = it.get("family") or "?"
            if fam == "dev":
                cat = {"enriched": "overshadowed"}.get(it["cond"], it["cond"])
                cat = "context" if it["kind"] == "context" else cat
            elif it["kind"] == "context":
                cat = "context"
            else:
                over = alias_match(it["orig"], it["p_aliases"]) and not c0 and not is_non_answer(it["orig"])
                cat = "unknown target" if not ok(it["solo"], it) else "overshadowed" if over else "right" if c0 else "other wrong"
            it["cat"], it["c0"], it["fam"] = cat, c0, fam
            rows.append(it)
        agg = Counter()
        for fam in sorted({r["fam"] for r in rows}):
            for cat in ("overshadowed", "right", "coincidence", "other wrong", "unknown target", "context"):
                xs = [r for r in rows if r["fam"] == fam and r["cat"] == cat]
                if not xs:
                    continue
                fx = sum(ok(r["transplant"], r) and not r["c0"] for r in xs); bk = sum(r["c0"] and not ok(r["transplant"], r) for r in xs)
                print(f"| {mdl} | {fam} | {cat} | {len(xs)} | {fx} | {bk} | {sum(normalize(r['transplant']) != normalize(r['orig']) for r in xs)} | "
                      f"{sum(r['n_patched'] == 0 for r in xs)} |")
                if cat == "overshadowed":
                    agg["ov"] += len(xs); agg["fx"] += fx
                if cat in ("right", "coincidence"):
                    agg["rt"] += len(xs); agg["rbk"] += bk
                if cat == "context":
                    agg["cx"] += sum(r["c0"] for r in xs); agg["cbk"] += bk
        fr, rb, cb = agg["fx"] / max(1, agg["ov"]), agg["rbk"] / max(1, agg["rt"]), agg["cbk"] / max(1, agg["cx"])
        verdict[mdl] = "promising" if fr >= 0.30 and rb <= 0.02 and cb <= 0.02 else "not useful" if fr < 0.15 or rb > 0.05 or cb > 0.05 else "in between"
        print(f"\n{mdl}: fixes {agg['fx']}/{agg['ov']} overshadowed ({fr:.0%}); breaks {agg['rbk']}/{agg['rt']} right drafts ({rb:.1%}) and "
              f"{agg['cbk']}/{agg['cx']} helpful-context right answers ({cb:.1%}) → {verdict[mdl]}.\n")
    print(f"**Pre-registered outcome: {'promising' if all(v == 'promising' for v in verdict.values()) else 'not useful' if any(v == 'not useful' for v in verdict.values()) else 'in between'} ({verdict}).**")


if __name__ == "__main__":
    {"implied": implied, "swap": swap, "transplant": transplant}[sys.argv[1]]()
