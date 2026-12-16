"""M3 vs M3-SQ (subject by self-query) on the same prompts: dev, dev2 (design sets) and the fresh in-question families.
M3 answers: dev/dev2 from the offline M3 decision on out_m3 (matches p12 exactly, smoke 80/80); in-question families from
out_fresh. M3-SQ: out_m3sq (p12_m3.py --subject selfq).
  python posthoc/m3sq_compare.py > posthoc/m3sq_compare.md
"""
import contextlib, hashlib, io, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "posthoc"); sys.path.insert(0, ".")
with contextlib.redirect_stdout(io.StringIO()):
    import m3_final as F
from common import alias_match, is_non_answer, normalize
from p13_report import load

ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
SQ = {r["qid"]: r for r in load(["out_m3sq/results.jsonl"])}
FR = {r["qid"]: r for r in load(["out_fresh/results.jsonl"])}
base = {}
for r in F.D.dev + F.D.dev2:
    a, e = F.answer(r, F.D.RULES["indep = top token"], "graded")
    base[r["qid"]] = a if a is not None else r["orig"]
for q, r in FR.items():
    base[q] = r["M3"]


def cat(r):
    c0 = ok(r["orig"], r)
    if r["family"] == "dev":
        return {"enriched": "overshadowed"}.get(r["cond"], r["cond"])
    if r["kind"] == "natural":
        if not ok(r["solo"], r):
            return "unknown target"
    over = alias_match(r["orig"], r["p_aliases"]) and not c0 and not is_non_answer(r["orig"])
    return "overshadowed" if over else "right" if c0 else "other wrong"


rows = []
for q, s in SQ.items():
    if q not in base:
        continue
    s["c0"] = ok(s["orig"], s); s["cat"] = cat(s); s["base"] = base[q]
    s["half"] = "A" if int(hashlib.md5(str(s["target"]).encode()).hexdigest()[:8], 16) % 100 < 50 else "B"
    rows.append(s)
print(f"# M3 vs M3-SQ (subject by self-query), dev only + in-question families\n\n{len(rows)} prompts; "
      f"self-query subject used on {sum(r['subject_src'] == 'selfq' for r in rows)} (else M2's).\n")
rng = np.random.default_rng(0)


def eff(xs, key):
    d = np.array([int(ok(r[key], r)) - int(r["c0"]) for r in xs], float)
    if not len(d):
        return "–", 0, 0
    by = defaultdict(list)
    for i, r in enumerate(xs):
        by[r["target"]].append(i)
    ts = sorted(by)
    bs = [100 * d[np.concatenate([by[t] for t in rng.choice(ts, len(ts))])].mean() for _ in range(2000)]
    return f"{100 * d.mean():+.2f} ({np.percentile(bs, 2.5):+.2f} to {np.percentile(bs, 97.5):+.2f})", int((d > 0).sum()), int((d < 0).sum())


def subj_exact(r):
    d = r.get("diag") or {}
    return bool(d.get("R")) and set(d["R"]) == set(d["R_internal"])


print("## Subject span exact vs gold\n\n| set / group | n | M3-SQ | M3 (M2's finder) |\n|---|---|---|---|")
for fam, grp in [("dev", g) for g in ("overshadowed", "right", "coincidence", "B", "E")] + [("dev2", "overshadowed"), ("dev2", "right"),
                 ("inq_clause", "all"), ("inq_name", "all")]:
    xs = [r for r in rows if r["family"] == fam and (grp == "all" or r["cat"] == grp)]
    if not xs:
        continue
    b = []
    for r in xs:
        o = FR.get(r["qid"]) or next((x for x in F.D.dev + F.D.dev2 if x["qid"] == r["qid"]), None)
        if o is None:
            continue
        if "diag" in o:
            b.append(subj_exact(o))
        elif o.get("gold"):
            b.append(set(o["R_pos"]) == set(o["gold"]["R"]))
    print(f"| {fam} {grp} | {len(xs)} | {np.mean([subj_exact(r) for r in xs]):.0%} | {np.mean(b) if b else float('nan'):.0%} |")

print("\n## dev groups: fixed / broken (edited)\n\n| group | M3-SQ | M3 |\n|---|---|---|")
for g in ("overshadowed", "right", "coincidence", "B", "E"):
    xs = [r for r in rows if r["family"] == "dev" and r["cat"] == g]
    _, f1, b1 = eff(xs, "M3"); _, f0, b0 = eff(xs, "base")
    print(f"| {g} ({len(xs)}) | {f1} / {b1} ({sum(r['edited'] for r in xs)}) | {f0} / {b0} |")

for title, sel in (("dev2 half A", lambda r: r["family"] == "dev2" and r["half"] == "A"),
                   ("dev2 half B", lambda r: r["family"] == "dev2" and r["half"] == "B"),
                   ("dev2 all", lambda r: r["family"] == "dev2"),
                   ("in-question QA (…, which came up alongside P?)", lambda r: r["family"] == "inq_clause" and r["template"] == "QA"),
                   ("in-question QB (Thinking of P, …?)", lambda r: r["family"] == "inq_clause" and r["template"] == "QB"),
                   ("in-question all", lambda r: r["family"] == "inq_clause")):
    xs = [r for r in rows if sel(r)]
    kn = [r for r in xs if r["cat"] in ("overshadowed", "right")]
    n1, f1, b1 = eff(kn, "M3"); n0, f0, b0 = eff(kn, "base")
    uk = [r for r in xs if r["cat"] == "unknown target"]
    print(f"\n## {title}: known-target n = {len(kn)} ({sum(r['cat'] == 'overshadowed' for r in kn)} overshadowed)\n")
    print("| method | net per 100 known-target (95% CI) | fixed / broken | unknown-target edited |\n|---|---|---|---|")
    print(f"| M3-SQ | {n1} | {f1} / {b1} | {sum(r['edited'] for r in uk)} |")
    print(f"| M3 | {n0} | {f0} / {b0} | {sum(normalize(r['base']) != normalize(r['orig']) for r in uk)} |")
xs = [r for r in rows if r["family"] == "inq_name" and r["cat"] in ("overshadowed", "right")]
n1, f1, b1 = eff(xs, "M3"); n0, f0, b0 = eff(xs, "base")
print(f"\n## overshadower inside the subject's name: n = {len(xs)}\n\n| method | net | fixed / broken |\n|---|---|---|\n| M3-SQ | {n1} | {f1} / {b1} |\n| M3 | {n0} | {f0} / {b0} |")
print(f"\nMean seconds per prompt (with diagnostics): {np.mean([r['seconds'] for r in rows]):.1f}.")
