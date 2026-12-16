"""Fresh set 4: pre-registered test of frozen M6b + conf (PREREG_M3SQ.md, part 1 outcome).
  python posthoc/fresh4_m6.py > out_fresh4/report_m6.md
"""
import sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, read_jsonl
from m4fix import rule, stated_partial
from fresh4_eval import shards, boot

TRC = {"Qwen3.5-27B": 0.8933, "Qwen3.5-9B": 0.0676}
TA = {"Qwen3.5-27B": 0.1611, "Qwen3.5-9B": 0.0352}
D = {"Qwen3.5-27B": ("out_fresh4/q27", "out_fresh4/gate/q27"), "Qwen3.5-9B": ("out_fresh4/q9", "out_fresh4/gate/q9")}
ok = lambda t, al: bool(t) and alias_match(t, al)
sc = lambda t, al: 0 if (not t or is_non_answer(t)) else (1 if alias_match(t, al) else -1)
NATF = ("F4_distractor", "F4_inq", "F4_near")


def main():
    items = {x["qid"]: x for x in read_jsonl("out_fresh4/items_all.jsonl")}
    print("# Fresh set 4: pre-registered test of M6b + conf (abstention)\n")
    print("M6b: keep the draft if stated or licensed (rc >= tau_rc); else rewrite where M5 would if conf >= tau_a, keep the draft "
          "elsewhere if conf >= tau_a, and abstain if conf < tau_a. Frozen on dev: 27B tau_rc 0.8933, tau_a 0.1611; 9B 0.0676, 0.0352.\n")
    verdict = []
    for mdl, (d, g) in D.items():
        rng = np.random.default_rng(0)
        R, B, RC, G = shards(f"{d}/results.jsonl"), shards(f"{d}/baseline.jsonl"), shards(f"{d}/rel"), shards(g)
        rows = []
        for q, r in R.items():
            if q not in B or q not in RC or q not in G or "conf" not in G[q]:
                continue
            it = items[q]
            r = dict(r, user=it["user"], aliases=it["aliases"], target=it["target"], fam=it["family"], cond=it["cond"],
                     rc=RC[q]["rc"], conf=G[q]["conf"], base=B[q]["baseline"])
            r["c0"] = ok(r["orig"], it["aliases"])
            m5 = rule(r, it["user"], "AB") and r["rc"] < TRC[mdl]
            if r["stated"] or stated_partial(r, it["user"]) or r["rc"] >= TRC[mdl]:
                a6 = "draft"
            elif r["conf"] >= TA[mdl]:
                a6 = "rewrite" if m5 else "draft"
            else:
                a6 = "abstain"
            r["act"] = {"M5": "rewrite" if m5 else "draft", "M6b": a6}
            r["s"] = {k: {"draft": sc(r["orig"], r["aliases"]), "rewrite": sc(r["base"], r["aliases"]), "abstain": 0}[v] for k, v in r["act"].items()}
            r["s"]["draft"] = sc(r["orig"], r["aliases"])
            solo = r.get("solo") or B[q].get("solo_q")
            if it["kind"] != "context":
                over = alias_match(r["orig"], it["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
                r["cat"] = "unknown" if not ok(solo, it["aliases"]) else "overshadowed" if over else "right" if r["c0"] else "other wrong"
                r["pa"] = over or (alias_match(r["orig"], it["p_aliases"]) and not r["c0"])
            else:
                r["cat"] = "context"
            rows.append(r)
        nat = [r for r in rows if r["fam"] in NATF]
        print(f"## {mdl}\n\n- {len(rows)} prompts scored; natural {len(nat)}; abstentions by M6b: {sum(r['act']['M6b'] == 'abstain' for r in rows)}")
        print("\n| natural set | U draft | U M5 | U M6b | dU M6b - M5 (95% CI) | M5 fixes kept | right drafts abstained |\n|---|---|---|---|---|---|---|")
        allx = []
        for fam in NATF + ("all natural",):
            xs = nat if fam == "all natural" else [r for r in nat if r["fam"] == fam]
            U = lambda k: 100 * np.mean([r["s"][k] for r in xs])
            lo, hi = boot(xs, lambda r: r["s"]["M6b"] - r["s"]["M5"], rng)
            fx = [r for r in xs if r["cat"] == "overshadowed" and r["s"]["M5"] == 1]
            print(f"| {fam} | {U('draft'):+.2f} | {U('M5'):+.2f} | {U('M6b'):+.2f} | {U('M6b') - U('M5'):+.2f} ({100 * lo:+.2f} to {100 * hi:+.2f}) | "
                  f"{sum(r['s']['M6b'] == 1 for r in fx)}/{len(fx)} | {sum(r['c0'] and r['act']['M6b'] == 'abstain' for r in xs)} |")
            if fam == "all natural":
                allx = (lo, len(fx), sum(r["s"]["M6b"] == 1 for r in fx), U("M6b") - U("M5"))
        uk = [r for r in nat if r["cat"] == "unknown"]
        print(f"\nUnknown targets ({len(uk)}): right / wrong / abstain — draft " + "/".join(str(sum(r['s']['draft'] == k for r in uk)) for k in (1, -1, 0))
              + ", M5 " + "/".join(str(sum(r['s']['M5'] == k for r in uk)) for k in (1, -1, 0))
              + ", M6b " + "/".join(str(sum(r['s']['M6b'] == k for r in uk)) for k in (1, -1, 0))
              + f"; partner-answer drafts {sum(r['pa'] for r in uk)}, of which M6b abstains on {sum(r['pa'] and r['act']['M6b'] == 'abstain' for r in uk)}.")
        print("\n| helpful context | condition | right drafts | lost by M5 | lost by M6b (abstained) | M6b upper bound | verdict |\n|---|---|---|---|---|---|---|")
        c2 = []
        for fam, conds in (("F4_ctx", "BEF"), ("F4_eqctx", "BEF"), ("F4_implied", "I")):
            for c in conds:
                xs = [r for r in rows if r["fam"] == fam and r["cond"] == c and r["c0"]]
                ub = boot(xs, lambda r: int(r["s"]["M6b"] != 1), rng)[1]
                v = "PASS" if ub < 0.02 else "FAIL" if ub >= 0.03 else "UNCLEAR"
                c2.append(v)
                print(f"| {fam} | {c} | {len(xs)} | {sum(r['s']['M5'] != 1 for r in xs)} | {sum(r['s']['M6b'] != 1 for r in xs)} "
                      f"({sum(r['act']['M6b'] == 'abstain' for r in xs)}) | {100 * ub:.1f}% | {v} |")
        lo, nfx, kept, dU = allx
        keep = kept / max(1, nfx)
        v = ("FAIL" if "FAIL" in c2 or dU <= 0 else
             "PASS" if all(x == "PASS" for x in c2) and lo > 0 and keep >= 0.8 else "UNCLEAR")
        verdict.append(v)
        print(f"\n{mdl}: dU lower bound {100 * lo:+.2f}, M5 fixes kept {kept}/{nfx}, helpful context {c2.count('PASS')}/{len(c2)} PASS -> {v}\n")
    out = "PASS" if all(v == "PASS" for v in verdict) else "FAIL" if "FAIL" in verdict else "UNCLEAR"
    print(f"**Pre-registered outcome for M6b: {out}.**")


if __name__ == "__main__":
    main()
