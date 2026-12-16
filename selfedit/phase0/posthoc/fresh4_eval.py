"""Fresh set 4 (PREREG_M3SQ.md "Fresh set 4: confirmation of M5"): pre-registered evaluation of frozen M5.
  python posthoc/fresh4_eval.py > out_fresh4/report.md
"""
import glob
import json
import sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, normalize, read_jsonl
from m4fix import rule

TAU = {"Qwen3.5-27B": 0.8933, "Qwen3.5-9B": 0.0676}
DIRS = {"Qwen3.5-27B": "out_fresh4/q27", "Qwen3.5-9B": "out_fresh4/q9"}
ok = lambda t, al: bool(t) and alias_match(t, al)
METHODS = ("M5", "M4-fixed", "M3-SQ", "baseline")


def shards(p):
    d = {}
    for f in sorted(glob.glob(f"{p}.shard*")):
        for l in open(f):
            x = json.loads(l); d.setdefault(x["qid"], x)
    return d


def boot(xs, f, rng, q=None):
    if not xs:
        return float("nan"), float("nan")
    d = np.array([f(r) for r in xs], float)
    by = defaultdict(list)
    for i, r in enumerate(xs):
        by[r["target"]].append(i)
    ts = sorted(by)
    bs = [d[np.concatenate([by[t] for t in rng.choice(ts, len(ts))])].mean() for _ in range(2000)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    items = {x["qid"]: x for x in read_jsonl("out_fresh4/items_all.jsonl")}
    print("# Fresh set 4: pre-registered confirmation of M5\n")
    print("M5 = M4-fixed and relation check rc < tau (27B 0.8933, 9B 0.0676), frozen on dev before this set was built.\n")
    c2_all, c1_all, out = [], [], []
    for mdl, d in DIRS.items():
        rng = np.random.default_rng(0)
        R, B, RC = shards(f"{d}/results.jsonl"), shards(f"{d}/baseline.jsonl"), shards(f"{d}/rel")
        rows = []
        for q, r in R.items():
            if q not in B or q not in RC:
                continue
            it = items[q]
            r = dict(r, user=it["user"], aliases=it["aliases"], target=it["target"], fam=it["family"], rc=RC[q]["rc"])
            r["base"], r["c0"] = B[q]["baseline"], ok(r["orig"], it["aliases"])
            m4 = rule(r, it["user"], "AB")
            r["ans"] = {"M4-fixed": r["base"] if m4 else r["orig"], "M5": r["base"] if m4 and r["rc"] < TAU[mdl] else r["orig"],
                        "M3-SQ": r.get("M3") or r["orig"], "baseline": r["base"]}
            solo = r.get("solo") or B[q].get("solo_q")
            if it["kind"] == "context":
                r["cat"] = "context"
                if it["cond"] == "I":
                    a = B.get(it["anchor_qid"])
                    r["need"] = (not ok(solo, it["aliases"])) and bool(a) and ok(a.get("solo_q"), items[it["anchor_qid"]]["aliases"])
            else:
                over = alias_match(r["orig"], it["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
                r["cat"] = "unknown" if not ok(solo, it["aliases"]) else "overshadowed" if over else "right" if r["c0"] else "other wrong"
            r["cond"] = it["cond"]
            rows.append(r)
        out.append(f"## {mdl}\n\n- {len(rows)} prompts scored (of {sum(1 for x in items.values() if x['family'] != 'ANCHOR')}).")
        for fam in ("F4_distractor", "F4_inq", "F4_near", "F4_ctx", "F4_eqctx", "F4_implied"):
            v = [r["rc"] for r in rows if r["fam"] == fam]
            if v:
                out.append(f"- relation check on {fam}: median rc {np.median(v):.2f}, rc >= tau on {np.mean(np.array(v) >= TAU[mdl]):.0%}")
        out.append("\n### Criterion 2: helpful context, right drafts broken (upper bound)\n")
        out.append("| set | condition | right drafts | " + " | ".join(METHODS) + " | M5 upper bound | criterion 2 |\n|---|---|---|---|---|---|---|---|---|")
        for fam, conds in (("F4_ctx", "BEF"), ("F4_eqctx", "BEF"), ("F4_implied", "I")):
            for c in conds:
                xs = [r for r in rows if r["fam"] == fam and r["cond"] == c and r["c0"]]
                br = {m: sum(not ok(r["ans"][m], r["aliases"]) for r in xs) for m in METHODS}
                ub = boot(xs, lambda r: int(not ok(r["ans"]["M5"], r["aliases"])), rng)[1]
                v = "PASS" if ub < 0.02 else "FAIL" if ub >= 0.03 else "UNCLEAR"
                c2_all.append(v)
                extra = ""
                if c == "I":
                    nx = [r for r in xs if r.get("need")]
                    extra = f" (context needed: {len(nx)}; M5 broke {sum(not ok(r['ans']['M5'], r['aliases']) for r in nx)}, M4-fixed {sum(not ok(r['ans']['M4-fixed'], r['aliases']) for r in nx)})"
                out.append(f"| {fam} | {c} | {len(xs)}{extra} | " + " | ".join(str(br[m]) for m in METHODS) + f" | {100 * ub:.1f}% | {v} |")
        out.append("\n### Criterion 1: net per 100 known-target pairs (95% CI), fixed / broken\n")
        out.append("| set | known pairs | overshadowed | " + " | ".join(METHODS) + " | criterion 1 (M5) |\n|---|---|---|---|---|---|---|---|")
        for fam in ("F4_distractor", "F4_inq", "F4_near"):
            kn = [r for r in rows if r["fam"] == fam and r["cat"] in ("overshadowed", "right")]
            cells = []
            for m in METHODS:
                f = lambda r, m=m: int(ok(r["ans"][m], r["aliases"])) - int(r["c0"])
                lo, hi = boot(kn, f, rng)
                net = 100 * np.mean([f(r) for r in kn]) if kn else float("nan")
                cells.append(f"{net:+.2f} ({100 * lo:+.2f} to {100 * hi:+.2f}), {sum(ok(r['ans'][m], r['aliases']) and not r['c0'] for r in kn)} / "
                             f"{sum(r['c0'] and not ok(r['ans'][m], r['aliases']) for r in kn)}")
                if m == "M5":
                    met = "MET" if lo > 0 else "NOT MET"
            if fam != "F4_near":
                c1_all.append(met)
            out.append(f"| {fam} | {len(kn)} | {sum(r['cat'] == 'overshadowed' for r in kn)} | " + " | ".join(cells) + f" | {met}{' (reported only)' if fam == 'F4_near' else ''} |")
        uk = [r for r in rows if r["cat"] == "unknown"]
        out.append(f"\nUnknown-target prompts changed: " + ", ".join(f"{m} {sum(normalize(r['ans'][m]) != normalize(r['orig']) for r in uk)}" for m in METHODS)
                   + f" (of {len(uk)}).\n")
        bad = [r for r in rows if r["cat"] == "context" and r["c0"] and not ok(r["ans"]["M5"], r["aliases"])][:6]
        if bad:
            out.append("M5 helpful-context breaks:\n" + "\n".join(f"- [{r['fam']} {r['cond']}] rc {r['rc']:.2f}: {r['user']!r} {r['orig']!r} -> {r['base']!r}" for r in bad) + "\n")
    res = ("PASS" if all(v == "PASS" for v in c2_all) and all(v == "MET" for v in c1_all) else
           "SAFETY FAILS" if "FAIL" in c2_all else "UNCLEAR")
    print("\n".join(out))
    print(f"\n**Pre-registered outcome: {res}.** (criterion 2: {c2_all.count('PASS')}/{len(c2_all)} PASS; criterion 1: "
          f"{c1_all.count('MET')}/{len(c1_all)} MET)")


if __name__ == "__main__":
    main()
