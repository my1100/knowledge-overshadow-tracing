"""Dev only: combine the internal decision with the text rewrite (M4 design). Rules written before the dev baseline run.
Records: out_m3sq/results.jsonl (M3-SQ) + out_m3sq/baseline.jsonl (SQ-rewrite answer) on dev, dev2 and the in-question
design families. Each rule decides per prompt whether the rewrite answer replaces the draft:
  M3-SQ      (reference) graded edit when flagged
  baseline   always rewrite
  C1         rewrite iff the draft stays the top token with the subject removed (internal: the answer does not come
             from the subject) AND the draft is not written in the prompt outside the subject (text check 'stated')
  C2         rewrite iff M3-SQ flags (C1 + an eligible candidate span with LLR > 0)
  C3         rewrite iff not stated            (text check only: what do the internals add?)
  C4         rewrite iff draft stays top without the subject   (internal only: what does the text check add?)
  python posthoc/m4_design.py [results] [baseline] > posthoc/m4_design.md
"""
import hashlib, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, ".")
from common import alias_match, is_non_answer, normalize
from p20_report import load

res = sys.argv[1] if len(sys.argv) > 1 else "out_m3sq/results.jsonl"
bas = sys.argv[2] if len(sys.argv) > 2 else "out_m3sq/baseline.jsonl"
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
R, B = load(res), load(bas)
RULES = {"M3-SQ": None, "baseline": lambda r: True, "C1: subject-independent & not stated": lambda r: r["R_keeps"] and not r["stated"],
         "C2: M3-SQ flag": lambda r: r["flag"], "C3: not stated": lambda r: not r["stated"], "C4: subject-independent": lambda r: r["R_keeps"]}
rows = []
for q, r in R.items():
    if q not in B:
        continue
    r["base"] = B[q]["baseline"]; r["c0"] = ok(r["orig"], r)
    fam = r.get("family") or "?"
    if fam == "dev":
        r["cat"] = {"enriched": "overshadowed"}.get(r["cond"], r["cond"])
    elif r["kind"] == "context":
        r["cat"] = f"context {r['cond']}"
    else:
        over = alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
        known = ok(r["solo"], r) if r["kind"] == "natural" else True
        r["cat"] = "unknown target" if not known else "overshadowed" if over else "right" if r["c0"] else "other wrong"
    r["half"] = "A" if int(hashlib.md5(str(r["target"]).encode()).hexdigest()[:8], 16) % 100 < 50 else "B"
    rows.append(r)
ans = lambda r, n: r["M3"] if RULES[n] is None else (r["base"] if RULES[n](r) else r["orig"])
rng = np.random.default_rng(0)


def net(xs, n):
    d = np.array([int(ok(ans(r, n), r)) - int(r["c0"]) for r in xs], float)
    if not len(d):
        return "–"
    by = defaultdict(list)
    for i, r in enumerate(xs):
        by[r["target"]].append(i)
    ts = sorted(by)
    bs = [100 * d[np.concatenate([by[t] for t in rng.choice(ts, len(ts))])].mean() for _ in range(1000)]
    return f"{100 * d.mean():+.2f} ({np.percentile(bs, 2.5):+.2f} to {np.percentile(bs, 97.5):+.2f}), {int((d > 0).sum())} / {int((d < 0).sum())}"


def fb(xs, n):
    return (f"{sum(ok(ans(r, n), r) and not r['c0'] for r in xs)} / {sum(r['c0'] and not ok(ans(r, n), r) for r in xs)} "
            f"({sum(normalize(ans(r, n)) != normalize(r['orig']) for r in xs)})")


print(f"# M4 design: internal decision + text rewrite\n\n{len(rows)} prompts ({res}).\n")
fams = sorted({r["family"] for r in rows})
ctxcats = [c for c in ("B", "E", "context B", "context E", "context F") if any(r["cat"] == c for r in rows)]
print("## Known-target pairs (overshadowed + right): net per 100 (95% CI), fixed / broken\n")
sets = []
for fam in fams:
    if fam == "dev2":
        sets += [("dev2 half A", lambda r: r["family"] == "dev2" and r["half"] == "A"), ("dev2 half B", lambda r: r["family"] == "dev2" and r["half"] == "B")]
    sets.append((fam, lambda r, fam=fam: r["family"] == fam))
print("| rule | " + " | ".join(s for s, _ in sets) + " |\n|---|" + "---|" * len(sets))
for n in RULES:
    print(f"| {n} | " + " | ".join(net([r for r in rows if sel(r) and r["cat"] in ("overshadowed", "right")], n) for _, sel in sets) + " |")
print("\n## Per category: fixed / broken (answers changed)\n")
cats = ["overshadowed", "right", "coincidence", "other wrong", "unknown target"] + ctxcats
cols = [(fam, c) for fam in fams for c in cats if any(r["family"] == fam and r["cat"] == c for r in rows)]
print("| rule | " + " | ".join(f"{f} {c} ({sum(r['family'] == f and r['cat'] == c for r in rows)})" for f, c in cols) + " |\n|---|" + "---|" * len(cols))
for n in RULES:
    print(f"| {n} | " + " | ".join(fb([r for r in rows if r["family"] == f and r["cat"] == c], n) for f, c in cols) + " |")
