"""Result check for the link-protection test (PREREG_M3SQ.md "M3-SQ with link protection").
Re-derives every number in out_prot/report.md independently and looks for counting or leakage problems.
  python posthoc/prot_check.py > out_prot/check.md
"""
import glob, json, sys
from collections import Counter
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, normalize, read_jsonl
from gate_eval import ok, fold_of

P = print
I = {x["qid"]: x for x in read_jsonl("out_opt/items_prot.jsonl")}
CAT = {json.loads(l)["qid"]: json.loads(l)["cat"] for l in open("out_opt/items_q9.jsonl")}

# 1. shards: duplicates, missing prompts, error records
lines, R = 0, {}
for f in sorted(glob.glob("out_prot/results.jsonl.shard*")):
    for l in open(f):
        x = json.loads(l); lines += 1
        R.setdefault(x["qid"], x)
P(f"# Result check: M3-SQ with link protection (Qwen3.5-9B dev)\n\n## 1. Completeness\n- {lines} result lines, {len(R)} unique prompts, "
  f"{len(I)} items; missing {len(set(I) - set(R))}; extra {len(set(R) - set(I))}")
P(f"- records with 'lic0': {sum('lic0' in r for r in R.values())}; trials eligible (changes, not copy) without lic_rem: "
  f"{sum(1 for r in R.values() for t in r['trials'] if not t.get('copy') and t.get('changes') and 'lic_rem' not in t)}")

rows = []
for q, r in R.items():
    it = I[q]
    r["aliases"], r["fold"], r["it"] = it["aliases"], fold_of(it["target"]), it
    r["c0"] = ok(r["orig"], it["aliases"])
    if it["family"] == "MIXED_DEV":
        pa = alias_match(r["orig"], it["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
        r["cat"] = "mixed right" if r["c0"] else "mixed overshadowed" if pa else "mixed other wrong"
    else:
        r["cat"] = CAT[q]
    for t in r["trials"]:
        t["ok"] = "lic_rem" in t and t["llr"] > 0
        t["drop"] = r["lic0"] - t["lic_rem"] if "lic_rem" in t else 0.0
    rows.append(r)


def pick(r, c):
    if not r["R_keeps"] or r["stated"]:
        return None
    el = [t for t in r["trials"] if t["ok"] and (c is None or t["drop"] < c)]
    return max(el, key=lambda t: t["llr"]) if el else None


def ans(r, key, c):
    t = pick(r, c)
    return t[key] if t else r["orig"]


# 2. the unprotected arm rebuilt offline must equal the method's own output
mis = [r for r in rows if normalize(ans(r, "g_ans", None)) != normalize(r["M3"])]
P(f"\n## 2. Offline rebuild of M3-SQ\n- rebuilt graded answer differs from the recorded M3 answer on {len(mis)} of {len(rows)} prompts")
for r in mis[:5]:
    P(f"  - {r['it']['user']!r}: recorded {r['M3']!r}, rebuilt {ans(r, 'g_ans', None)!r}")

# 3. threshold choice (fallback c = 0 when no grid value meets the 1% rule)
CONDS = ("stated B", "stated E", "implied")
P("\n## 3. Threshold choice on the training fold")
for f in (0, 1):
    tr = [r for r in rows if r["fold"] != f]
    for name, key in (("M3-SQ+P", "g_ans"), ("M3-SQ-rem+P", "r_ans")):
        s = []
        for c in [-2, -1, -0.5, 0, 0.25, 0.5, 1, 2, 4, 8, None]:
            br = {k: (sum(not ok(ans(r, key, c), r["aliases"]) for r in tr if r["cat"] == k and r["c0"]),
                      sum(r["cat"] == k and r["c0"] for r in tr)) for k in CONDS}
            fx = sum(ok(ans(r, key, c), r["aliases"]) for r in tr if r["cat"] == "overshadowed" and not r["c0"])
            s.append(f"c={c}: fixes {fx}, implied {br['implied'][0]}/{br['implied'][1]}, B {br['stated B'][0]}, E {br['stated E'][0]}")
        P(f"- fold {f} train, {name}: " + "; ".join(s))

# held-out arms with c = 0 (as in the report)
for r in rows:
    r["M3-SQ"], r["M3-SQ+P"] = ans(r, "g_ans", None), ans(r, "g_ans", 0.0)
    r["M3-SQ-rem"], r["M3-SQ-rem+P"] = ans(r, "r_ans", None), ans(r, "r_ans", 0.0)
ARMS = ["M3-SQ", "M3-SQ+P", "M3-SQ-rem", "M3-SQ-rem+P"]

# 4. table re-derived, plus the rows the report leaves out
P("\n## 4. Table re-derived, including drafts the report drops\n\n| row | n | " + " | ".join(ARMS) + " |\n|" + "---|" * 6)
def line(lab, xs, f):
    P(f"| {lab} | {len(xs)} | " + " | ".join(str(sum(f(r, a) for r in xs)) for a in ARMS) + " |")
fixd = lambda r, a: ok(r[a], r["aliases"])
brk = lambda r, a: not ok(r[a], r["aliases"])
chg = lambda r, a: normalize(r[a]) != normalize(r["orig"])
line("overshadowed, 9B draft wrong (fixed)", [r for r in rows if r["cat"] == "overshadowed" and not r["c0"]], fixd)
line("overshadowed, 9B draft RIGHT (broken) [not in report]", [r for r in rows if r["cat"] == "overshadowed" and r["c0"]], brk)
line("right, 9B draft right (broken)", [r for r in rows if r["cat"] == "right" and r["c0"]], brk)
line("right, 9B draft WRONG (fixed) [not in report]", [r for r in rows if r["cat"] == "right" and not r["c0"]], fixd)
for k in ("coincidence", "stated B", "stated E", "implied"):
    line(f"{k}, right draft (broken)", [r for r in rows if r["cat"] == k and r["c0"]], brk)
for k in ("stated B", "stated E", "implied"):
    line(f"{k}, wrong draft (fixed) [not in report]", [r for r in rows if r["cat"] == k and not r["c0"]], fixd)
line("mixed overshadowed (fixed)", [r for r in rows if r["cat"] == "mixed overshadowed"], fixd)
line("mixed right (broken)", [r for r in rows if r["cat"] == "mixed right"], brk)
line("mixed other wrong (fixed)", [r for r in rows if r["cat"] == "mixed other wrong"], fixd)
line("unknown target (changed)", [r for r in rows if r["cat"] == "unknown target"], chg)
line("unknown target (changed to the distractor's answer) [not in report]",
     [r for r in rows if r["cat"] == "unknown target"], lambda r, a: chg(r, a) and alias_match(r[a], r["it"].get("p_aliases") or []))

# 5. paired view of fixes: what protection costs, and why
ov = [r for r in rows if r["cat"] == "overshadowed" and not r["c0"]]
lost = [r for r in ov if fixd(r, "M3-SQ") and not fixd(r, "M3-SQ+P")]
gain = [r for r in ov if not fixd(r, "M3-SQ") and fixd(r, "M3-SQ+P")]
def on_partner(r, t):
    p = normalize(r["it"].get("partner") or "")
    return bool(p) and (normalize(t["span"]) in p or p in normalize(t["span"]))
why = Counter()
for r in lost:
    t0, t1 = pick(r, None), pick(r, 0.0)
    why["distractor span blocked, no other candidate" if t1 is None and on_partner(r, t0) else
        "distractor span blocked, edit moved to another span" if on_partner(r, t0) else
        "other span blocked" if t1 is None else "edit moved"] += 1
P(f"\n## 5. Fixes: M3-SQ {sum(fixd(r, 'M3-SQ') for r in ov)} -> M3-SQ+P {sum(fixd(r, 'M3-SQ+P') for r in ov)} of {len(ov)}\n"
  f"- lost {len(lost)}, gained {len(gain)}; reasons for lost fixes: {dict(why)}")
dd = [pick(r, None)["drop"] for r in lost]
P(f"- licensing drop of the blocked edit span on lost fixes: median {np.median(dd):.2f}, range {min(dd):.2f} to {max(dd):.2f}")

# 6. remaining implied / mixed-right breaks: partial-name leak or not
P("\n## 6. Remaining breaks of M3-SQ+P on right drafts with a valid link")
kinds = Counter()
for r in rows:
    if r["cat"] not in ("implied", "mixed right") or not r["c0"] or ok(r["M3-SQ+P"], r["aliases"]):
        continue
    anc = normalize(r["it"]["anchor"] if r["cat"] == "mixed right" else r["it"]["partner"])
    t = pick(r, 0.0); sp = normalize(t["span"])
    dis = normalize(r["it"]["partner"]) if r["cat"] == "mixed right" else ""
    if sp == anc:
        k = "edited span is the whole anchor"
    elif sp and sp in anc:
        k = "edited span is part of the anchor"
    elif dis and sp and (sp in dis or dis in sp):
        k = "edited span is the distractor"
    else:
        k = "edited span is elsewhere"
    kinds[k] += 1
    P(f"- [{r['cat']}] {r['it']['user']!r}: {r['orig']!r} -> {r['M3-SQ+P']!r}; edited {t['span']!r} (drop {t['drop']:.1f}); {k}")
P(f"- counts: {dict(kinds)}")

# 7. leakage: do implied anchors in held-out prompts also appear in the probe's training fold?
lic = {}
for f in ("out_implied_dev/items_all.jsonl", "out_implied_dev/items.jsonl"):
    try:
        for x in read_jsonl(f):
            lic[x["qid"]] = x
    except FileNotFoundError:
        pass
anc_fold = {}
for x in lic.values():
    if x.get("partner"):
        anc_fold.setdefault(normalize(x["partner"]), set()).add(fold_of(x["target"]))
imp = [r for r in rows if r["cat"] == "implied" and r["c0"]]
seen = lambda r: (1 - r["fold"]) in anc_fold.get(normalize(r["it"]["partner"]), set())
for lab, xs in (("anchor also in the probe's training fold", [r for r in imp if seen(r)]), ("anchor only in held-out fold", [r for r in imp if not seen(r)])):
    P(f"\n## 7. Leakage check\n" if lab.startswith("anchor also") else "", end="")
    P(f"- implied right drafts, {lab}: n={len(xs)}; M3-SQ breaks {sum(brk(r, 'M3-SQ') for r in xs)}, M3-SQ+P breaks "
      f"{sum(brk(r, 'M3-SQ+P') for r in xs)}; median anchor drop {np.median([pick(r, None)['drop'] for r in xs if pick(r, None)] or [np.nan]):.2f}")

# 8. uncertainty: bootstrap over targets for the headline differences
rng = np.random.default_rng(0)
tg = sorted({r["it"]["target"] for r in rows})
by = {}
for r in rows:
    by.setdefault(r["it"]["target"], []).append(r)
def stat(rs):
    o = [r for r in rs if r["cat"] == "overshadowed" and not r["c0"]]
    im = [r for r in rs if r["cat"] == "implied" and r["c0"]]
    return (sum(fixd(r, "M3-SQ+P") for r in o) / max(1, sum(fixd(r, "M3-SQ") for r in o)),
            sum(brk(r, "M3-SQ+P") for r in im) / max(1, len(im)))
bs = np.array([stat([r for t in rng.choice(tg, len(tg)) for r in by[t]]) for _ in range(2000)])
k, b = stat(rows)
P(f"\n## 8. Uncertainty (bootstrap over {len(tg)} targets, 2000 draws)\n- share of M3-SQ fixes kept by M3-SQ+P: {k:.2f} "
  f"(95% CI {np.percentile(bs[:, 0], 2.5):.2f} to {np.percentile(bs[:, 0], 97.5):.2f}); pre-registered bar 0.90\n"
  f"- M3-SQ+P implied break rate: {b:.3f} (95% CI {np.percentile(bs[:, 1], 2.5):.3f} to {np.percentile(bs[:, 1], 97.5):.3f}); "
  f"bars: <= 0.02 promising, >= 0.05 not useful")
