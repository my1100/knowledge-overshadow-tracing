"""M3-SQ with the graded edit vs with M2's removal edit (same decision, same prompts; dev, dev2, in-question families)."""
import glob, hashlib, json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, ".")
from common import alias_match, is_non_answer
from p13_report import load

ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
rs = load(["out_m3sq/results.jsonl"])
RM = {}
for f in glob.glob("out_m3sq/removal.jsonl.shard*"):
    for l in open(f):
        x = json.loads(l); RM[x["qid"]] = x["removal"]
miss = 0
for r in rs:
    r["c0"] = ok(r["orig"], r)
    r["graded"] = r["M3"]
    if r["flag"]:
        if r["qid"] not in RM:
            miss += 1
        r["removal"] = RM.get(r["qid"], r["orig"])
    else:
        r["removal"] = r["orig"]
    if r["family"] == "dev":
        r["cat"] = {"enriched": "overshadowed"}.get(r["cond"], r["cond"])
    else:
        over = alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
        known = ok(r["solo"], r) if r["kind"] == "natural" else True
        r["cat"] = "unknown target" if not known else "overshadowed" if over else "right" if r["c0"] else "other wrong"
    r["half"] = "A" if int(hashlib.md5(str(r["target"]).encode()).hexdigest()[:8], 16) % 100 < 50 else "B"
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


print(f"# M3-SQ: graded edit vs removal edit (same decision)\n\n{sum(r['flag'] for r in rs)} flagged prompts; removal decode "
      f"missing for {miss}.\n")
print("## dev groups: fixed / broken\n\n| group | graded | removal |\n|---|---|---|")
for g in ("overshadowed", "right", "coincidence", "B", "E"):
    xs = [r for r in rs if r["family"] == "dev" and r["cat"] == g]
    _, f1, b1 = eff(xs, "graded"); _, f2, b2 = eff(xs, "removal")
    print(f"| {g} ({len(xs)}) | {f1} / {b1} | {f2} / {b2} |")
print("\n## Known-target pairs (overshadowed + right): net per 100 (95% CI), fixed / broken\n")
print("| set | n | graded | removal |\n|---|---|---|---|")
for title, sel in (("dev2 half A", lambda r: r["family"] == "dev2" and r["half"] == "A"),
                   ("dev2 half B", lambda r: r["family"] == "dev2" and r["half"] == "B"),
                   ("dev2 all", lambda r: r["family"] == "dev2"),
                   ("in-question QA", lambda r: r["family"] == "inq_clause" and r["template"] == "QA"),
                   ("in-question QB", lambda r: r["family"] == "inq_clause" and r["template"] == "QB"),
                   ("in-question all", lambda r: r["family"] == "inq_clause"),
                   ("inside the subject's name", lambda r: r["family"] == "inq_name")):
    kn = [r for r in rs if sel(r) and r["cat"] in ("overshadowed", "right")]
    a, f1, b1 = eff(kn, "graded"); b_, f2, b2 = eff(kn, "removal")
    print(f"| {title} | {len(kn)} | {a}, {f1} / {b1} | {b_}, {f2} / {b2} |")
print("\n## Other categories: fixed / broken\n\n| set / group | graded | removal |\n|---|---|---|")
for fam in ("dev2", "inq_clause"):
    for g in ("other wrong", "unknown target"):
        xs = [r for r in rs if r["family"] == fam and r["cat"] == g]
        _, f1, b1 = eff(xs, "graded"); _, f2, b2 = eff(xs, "removal")
        print(f"| {fam} {g} ({len(xs)}) | {f1} / {b1} | {f2} / {b2} |")
