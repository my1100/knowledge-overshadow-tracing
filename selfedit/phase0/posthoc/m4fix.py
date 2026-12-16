"""M4 and its fixes (dev design; then the frozen rule is applied unchanged to fresh set 3).
M4      rewrite answer iff the draft stays top without the self-query subject (R_keeps) and the draft is not stated
A       ... and the self-query subject is not the draft answer (word-boundary containment either way, normalized)
B       stated also counts if any name in the draft (a capitalized word run, e.g. 'Marshall' in 'Marshall, Texas' or
        'Sidney J. Furie' in 'No answer; Sidney J. Furie wrote it') appears in the prompt outside the subject
  python posthoc/m4fix.py RESULTS BASELINE ITEMS > out.md
"""
import re
import sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, ".")
from common import alias_match, is_non_answer, normalize, read_jsonl
from p20_report import load

NAME = re.compile(r"(?:[A-Z][\w'’\-]*\.?)(?:\s+(?:[A-Z][\w'’\-]*\.?|de|da|van|von|of|la|le|del|der))*")


def contains(a, b):
    a, b = f" {normalize(a)} ", f" {normalize(b)} "
    return len(b.strip()) > 0 and len(a.strip()) > 0 and (b in a or a in b)


def subject_is_answer(r):
    return contains(r["orig"], r["subject_span"])


def stated_partial(r, user):
    subj = r["subject_span"].strip()
    rest = re.sub(re.escape(subj), " | ", user, flags=re.I) if subj else user
    nrest = f" {normalize(rest)} "
    for m in NAME.finditer(r["orig"]):
        nm = normalize(m.group(0))
        if len(nm.replace(" ", "")) >= 4 and f" {nm} " in nrest:
            return True
    return False


def rule(r, user, fix):
    if not r["R_keeps"] or r["stated"]:
        return False
    if "A" in fix and subject_is_answer(r):
        return False
    if "B" in fix and stated_partial(r, user):
        return False
    return True


def main(res, bas, items):
    ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
    R, B = load(res), load(bas)
    U = {x["qid"]: x["user"] for x in read_jsonl(items)}
    rows = []
    for q, r in R.items():
        if q not in B or q not in U:
            continue
        r["base"], r["c0"], r["user"] = B[q]["baseline"], ok(r["orig"], r), U[q]
        fam = r.get("family") or "?"
        if fam == "dev":
            r["cat"] = {"enriched": "overshadowed"}.get(r["cond"], r["cond"])
            if r["kind"] == "context":
                r["cat"] = f"context {r['cond']}"
        elif r["kind"] == "context":
            r["cat"] = f"context {r['cond']}"
        else:
            over = alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
            known = ok(r["solo"], r) if r["kind"] == "natural" else True
            r["cat"] = "unknown target" if not known else "overshadowed" if over else "right" if r["c0"] else "other wrong"
        rows.append(r)
    fixes = {"M4": "", "M4 + A": "A", "M4 + B": "B", "M4 + A + B": "AB"}
    for r in rows:
        for n, fx in fixes.items():
            r[n] = r["base"] if rule(r, r["user"], fx) else r["orig"]
    rng = np.random.default_rng(0)

    def net(xs, k):
        d = np.array([int(ok(r[k], r)) - int(r["c0"]) for r in xs], float)
        if not len(d):
            return "–"
        by = defaultdict(list)
        for i, r in enumerate(xs):
            by[r["target"]].append(i)
        ts = sorted(by)
        bs = [100 * d[np.concatenate([by[t] for t in rng.choice(ts, len(ts))])].mean() for _ in range(1000)]
        return f"{100 * d.mean():+.2f} ({np.percentile(bs, 2.5):+.2f} to {np.percentile(bs, 97.5):+.2f}), {int((d > 0).sum())} / {int((d < 0).sum())}"

    fams = sorted({r["family"] for r in rows})
    print(f"# M4 fixes: {res}\n\n{len(rows)} prompts.\n")
    kfam = [f for f in fams if any(r["family"] == f and r["cat"] in ("overshadowed", "right") for r in rows)]
    if kfam:
        print("## Known-target pairs: net per 100 (95% CI), fixed / broken\n")
        print("| rule | " + " | ".join(kfam) + " |\n|---|" + "---|" * len(kfam))
        for n in fixes:
            print(f"| {n} | " + " | ".join(net([r for r in rows if r["family"] == f and r["cat"] in ("overshadowed", "right")], n) for f in kfam) + " |")
    cols = [(f, c) for f in fams for c in ("overshadowed", "right", "coincidence", "unknown target", "context B", "context E", "context F")
            if any(r["family"] == f and r["cat"] == c for r in rows)]
    print("\n## Fixed / broken per category\n")
    print("| rule | " + " | ".join(f"{f} {c} ({sum(r['family'] == f and r['cat'] == c for r in rows)})" for f, c in cols) + " |\n|---|" + "---|" * len(cols))
    for n in fixes:
        print(f"| {n} | " + " | ".join(
            f"{sum(ok(r[n], r) and not r['c0'] for r in rows if r['family'] == f and r['cat'] == c)} / "
            f"{sum(r['c0'] and not ok(r[n], r) for r in rows if r['family'] == f and r['cat'] == c)}" for f, c in cols) + " |")
    br = [r for r in rows if r["kind"] == "context" and r["c0"] and not ok(r["M4 + A + B"], r)]
    print(f"\n## Context answers still broken by M4 + A + B ({len(br)})\n")
    for r in br[:20]:
        print(f"- {r['cond']} | subj={r['subject_span']!r} | draft={r['orig'][:40]!r} | rewrite→{r['base'][:30]!r} | {r['user'][:90]!r}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
