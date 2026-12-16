"""Dev only: can the attention-scaling effect replace M2's textual 'stated' check?
text rule (M2 rev 2)   the draft answer (normalized) is written in the user text outside the internal subject span
ig-copy@k              among the k user tokens with the largest integrated-gradient effect on log p(t*) (p10_scale.py),
                       one is the answer token itself: its text equals t*'s text (stripped, case-folded). Token
                       identity only; no search of the prompt for the answer string.
any-copy               reference: some user token equals t* (no ig), to show what ig adds over token matching
ig-prefix@k / any-prefix  the same with a prefix match (one token's text starts with the other's): the answer's first
                       token is tokenized without the leading space ('Mil' vs the prompt's ' Milan')
The check acts as a veto: M2 flags iff the best eligible LLR > 0, indep, and not vetoed. Outcomes of a flag are taken from
the corrected dev run (out_icp_dev) or, for prompts it vetoed, from the rev-2 run (out_icp_dev_r2: same trials, buggy
'stated'), whose Stage 2 decoded those removals; the chosen span must match. Otherwise the outcome is 'undecoded'.
  python posthoc/stated_dev.py > posthoc/stated_dev.md
"""
import glob, json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, ".")
from common import alias_match


def load(pat):
    d = {}
    for f in sorted(glob.glob(pat)):
        for l in open(f):
            r = json.loads(l); d.setdefault(r["qid"], r)
    return d


res, r2, sc = load("out_icp_dev/results.jsonl.shard*"), load("out_icp_dev_r2/results.jsonl.shard*"), load("out_scale/scale.jsonl.shard*")
GROUPS = ("overshadowed", "right", "coincidence", "B", "E")
grp = lambda r: {"enriched": "overshadowed"}.get(r["cond"], r["cond"])
key = lambda s: s.strip().casefold()


def best_of(r):
    el = [x for x in r["trials"] if not x["copy"] and x["changes"]]
    return max(el, key=lambda x: x["llr"]) if el else None


rows, miss = [], defaultdict(int)
for q, r in res.items():
    s = sc.get(q[4:] if q.startswith("dev-g:") else q)   # context items: M2 run ids "dev-g:B:..", p10 ids "g:B:.."
    if s is None:
        miss["no scale record"] += 1; continue
    if key(s["t_star"]) != key(r["t_star"]):
        miss["t* differs"] += 1; continue
    rows.append((r, s))
print(f"# Can the attention-scaling effect replace the 'stated' text check? (dev)\n\n{len(rows)} of {len(res)} dev prompts "
      f"joined with p10 scale records; skipped: {dict(miss) or 'none'}.\n")


def user_region(s):
    """user tokens with a nonzero gradient mask = exactly p10's reg (user text before the final '?')"""
    return [i for i, (a, b) in enumerate(zip(s["g0"], s["ig"])) if a != 0.0 or b != 0.0]   # tokens rounded to 0 in both are dropped


def vetoes(r, s):
    reg = user_region(s); t = key(s["t_star"]); ig = np.array(s["ig"])
    is_t = lambda i: bool(t) and key(s["tokens"][i]) == t
    is_p = lambda i: bool(t) and bool(key(s["tokens"][i])) and (key(s["tokens"][i]).startswith(t) or t.startswith(key(s["tokens"][i])))
    order = sorted(reg, key=lambda i: -ig[i])
    return {"none (no check)": False, "text rule (M2 rev 2)": r["stated"],
            "ig-copy@1": any(is_t(i) for i in order[:1]), "ig-copy@2": any(is_t(i) for i in order[:2]),
            "ig-copy@3": any(is_t(i) for i in order[:3]), "any-copy (no ig)": any(is_t(i) for i in reg),
            "ig-prefix@1": any(is_p(i) for i in order[:1]), "ig-prefix@2": any(is_p(i) for i in order[:2]),
            "ig-prefix@3": any(is_p(i) for i in order[:3]), "any-prefix (no ig)": any(is_p(i) for i in reg)}


names = list(vetoes(*rows[0]).keys())
T = {n: defaultdict(lambda: defaultdict(int)) for n in names}
agree = defaultdict(lambda: defaultdict(int)); ex = defaultdict(list)
for r, s in rows:
    g = grp(r)
    if g not in GROUPS:
        continue
    b = best_of(r)
    pre = bool(b) and b["llr"] > 0 and r["indep"]
    c0 = alias_match(r["orig"], r["aliases"])
    v = vetoes(r, s)
    for n in names:
        agree[n][g] += v[n] == r["stated"]
        c = T[n][g]; c["n"] += 1; c["veto"] += v[n]
        if not (pre and not v[n]):
            continue
        c["flag"] += 1
        if r["flag"]:
            ans = r["M2"]
        else:
            o = r2.get(r["qid"])
            ans = o["M2"] if o and o["flag"] and o["S"] == b["span"] else None
        if ans is None:
            c["undecoded"] += 1; continue
        c1 = alias_match(ans, r["aliases"])
        c["fixed"] += c1 and not c0; c["broken"] += c0 and not c1
    if v["ig-prefix@2"] != r["stated"] and len(ex[g]) < 6:
        reg = user_region(s); ig = np.array(s["ig"]); top = sorted(reg, key=lambda i: -ig[i])[:2]
        ex[g].append(f"text={r['stated']} ig-prefix@2={v['ig-prefix@2']} t*={s['t_star']!r} draft={r['orig'][:30]!r} "
                     f"top-2 ig={[s['tokens'][i] for i in top]} pre-flag={pre}")

print("## Veto rate (how often each check says 'the answer is read from the prompt')\n")
print("| check | " + " | ".join(GROUPS) + " |\n|---|" + "---|" * len(GROUPS))
for n in names:
    print(f"| {n} | " + " | ".join(f"{T[n][g]['veto']}/{T[n][g]['n']}" for g in GROUPS) + " |")
print("\nAgreement with the text rule: " + "; ".join(
    f"{n}: " + ", ".join(f"{g} {agree[n][g]}/{T[n][g]['n']}" for g in GROUPS) for n in names if n.startswith("ig") or n.startswith("any")) + ".\n")
print("## M2 dev decision with each check as the veto\n")
print("Flagged / fixed / broken / undecoded per group (undecoded = flag whose Stage 2 answer is in neither dev run).\n")
print("| check | " + " | ".join(GROUPS) + " |\n|---|" + "---|" * len(GROUPS))
for n in names:
    print(f"| {n} | " + " | ".join(f"{T[n][g]['flag']} / {T[n][g]['fixed']} / {T[n][g]['broken']} / {T[n][g]['undecoded']}"
                                     for g in GROUPS) + " |")
for g, xs in ex.items():
    print(f"\n{g}: ig-prefix@2 vs text disagreements (first 6)"); [print(f"- {x}") for x in xs]
