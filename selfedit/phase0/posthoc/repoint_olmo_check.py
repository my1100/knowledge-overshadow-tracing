"""Result check: re-pointing on OLMo-3.1-32B. Recomputes from raw records without the eval scripts' row code.
  python posthoc/repoint_olmo_check.py > out_repoint_olmo32/check.md
"""
import glob, json, re, sys
from collections import Counter
from math import comb
sys.path.insert(0, ".")
from common import alias_match, is_non_answer, normalize

def load(pat):
    d = {}
    for f in sorted(glob.glob(pat)):
        for l in open(f):
            x = json.loads(l); d.setdefault(x["qid"], x)
    return d
I = {json.loads(l)["qid"]: json.loads(l) for l in open("out_olmo32_dev/items.jsonl")}
M, B, RP = load("out_olmo32_dev/results.jsonl.shard*"), load("out_olmo32_dev/baseline.jsonl.shard*"), load("out_repoint_olmo32/results.jsonl.shard*")
ok = lambda t, al: bool(t) and alias_match(t, al)
P = print
P("# Result check: re-pointing on OLMo-3.1-32B\n")
P(f"- records: items {len(I)}, M3 {len(M)}, baseline {len(B)}, repoint {len(RP)}; qids in all four {len(set(I) & set(M) & set(B) & set(RP))}")

rows = []
for q, it in I.items():
    if q not in M or q not in B or q not in RP:
        continue
    m, b, x = M[q], B[q], RP[q]
    orig = m["orig"]; c0 = ok(orig, it["aliases"])
    wrongp = alias_match(orig, it["p_aliases"]) and not c0 and not is_non_answer(orig)
    if it["kind"] == "context":
        cat = "implied" if it["cond"] == "I" else "stated " + it["cond"]
    elif it["family"] == "MIXED_DEV":
        cat = "mixed right" if c0 else "mixed overshadowed" if wrongp else "mixed other"
    else:
        cat = "unknown" if not ok(b.get("solo_q"), it["aliases"]) else "overshadowed" if wrongp else "right" if c0 else "other wrong"
    A = dict(x["arms"]); A["rewrite"] = b["baseline"]
    rows.append(dict(q=q, it=it, cat=cat, c0=c0, orig=orig, A=A, x=x, m=m, fixable=cat == "overshadowed" and ok(b["baseline"], it["aliases"])))
for r in rows:
    r["hard"] = r["fixable"] and not ok(r["A"]["hide"], r["it"]["aliases"])
F = [r for r in rows if r["fixable"]]; H = [r for r in rows if r["hard"]]
fx = lambda r, a: ok(r["A"][a], r["it"]["aliases"])
P(f"- categories {dict(Counter(r['cat'] for r in rows))}")
P(f"- fixable {len(F)}, hard {len(H)}")
ARMS = ("hide", "move", "boost2", "boost4", "boost8", "rewrite")
P("\n## 1. Recomputed table\n\n| row | n | " + " | ".join(ARMS) + " |\n|" + "---|" * (len(ARMS) + 2))
def line(lab, xs, f):
    P(f"| {lab} | {len(xs)} | " + " | ".join(str(sum(f(r, a) for r in xs)) for a in ARMS) + " |")
line("fixable fixed", F, fx); line("hard fixed", H, fx)
line("all overshadowed fixed", [r for r in rows if r["cat"] == "overshadowed"], fx)
for c in ("right", "stated B", "stated E", "implied"):
    line(f"{c} right drafts broken", [r for r in rows if r["cat"] == c and r["c0"]], lambda r, a: not fx(r, a))

P("\n## 2. Were the spans found? (an arm with no span returns the draft, so breaks would be 0 by construction)\n")
for c in ("overshadowed", "right", "stated B", "stated E", "implied", "mixed right"):
    xs = [r for r in rows if r["cat"] == c]
    P(f"- {c}: {len(xs)} prompts; overshadower span found {sum(r['x']['nO'] > 0 for r in xs)}, subject span found {sum(r['x']['nS'] > 0 for r in xs)}")
def partner_hits(it):
    u, p = it["user"], it["partner"] or ""
    ms = list(re.finditer(re.escape(p), u)) or list(re.finditer(re.escape(p), u, flags=re.I))
    inword = sum(1 for mm in ms if (mm.start() > 0 and u[mm.start() - 1].isalnum()) or (mm.end() < len(u) and u[mm.end()].isalnum()))
    return len(ms), inword
pc = [partner_hits(r["it"]) for r in rows if r["fixable"] or (r["cat"] == "implied" and r["c0"])]
P(f"- fixable + implied right drafts: partner matched {Counter(n for n, _ in pc)} times; matches inside a longer word: {sum(w > 0 for _, w in pc)}")
for r in [r for r in rows if (r["fixable"] or r["cat"] == "implied") and partner_hits(r["it"])[1] > 0][:6]:
    P(f"  - {r['it']['user']!r}: partner {r['it']['partner']!r}")

P("\n## 3. This run's draft vs the recorded draft\n")
mis = [r for r in rows if normalize(r["x"]["draft"]) != normalize(r["orig"])]
P(f"- {len(mis)} differ; by category {dict(Counter(r['cat'] for r in mis))}; fixable among them {sum(r['fixable'] for r in mis)}")
for r in mis[:16]:
    P(f"  - [{r['cat']}] recorded {r['orig']!r} vs this run {r['x']['draft']!r}")

P("\n## 4. Hedged answers counted as fixes (answer names the gold AND the partner's answer)\n")
for a in ("hide", "move", "boost8", "rewrite"):
    h = [r for r in F if fx(r, a) and alias_match(r["A"][a], r["it"]["p_aliases"])]
    P(f"- {a}: {len(h)} of {sum(fx(r, a) for r in F)} fixable fixes" + (f", e.g. {h[0]['A'][a]!r}" if h else ""))

P("\n## 5. Hide vs rewrite on implied right drafts\n")
Im = [r for r in rows if r["cat"] == "implied" and r["c0"]]
bh = {r["q"] for r in Im if not fx(r, "hide")}; bw = {r["q"] for r in Im if not fx(r, "rewrite")}
P(f"- broken: hide {len(bh)}, rewrite {len(bw)}, both {len(bh & bw)}, hide only {len(bh - bw)}, rewrite only {len(bw - bh)}")
ov = [r for r in rows if r["cat"] == "overshadowed"]
P(f"- all overshadowed: hide fixes {sum(fx(r, 'hide') for r in ov)}, rewrite {sum(fx(r, 'rewrite') for r in ov)}; hide-only {sum(fx(r, 'hide') and not fx(r, 'rewrite') for r in ov)}")
P(f"- stated right drafts broken: hide {sum(not fx(r, 'hide') for r in rows if r['cat'].startswith('stated') and r['c0'])}, "
  f"rewrite {sum(not fx(r, 'rewrite') for r in rows if r['cat'].startswith('stated') and r['c0'])}")

P("\n## 6. Move vs hide: paired sign tests\n")
def sign(a, b):
    n = a + b; k = min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
g, l = sum(fx(r, "move") and not fx(r, "hide") for r in F), sum(fx(r, "hide") and not fx(r, "move") for r in F)
bi, bj = sum(not fx(r, "move") and fx(r, "hide") for r in Im), sum(not fx(r, "hide") and fx(r, "move") for r in Im)
P(f"- fixable: move-only {g}, hide-only {l}, two-sided sign p = {sign(g, l):.2f}")
P(f"- implied right drafts broken: move-only {bi}, hide-only {bj}, p = {sign(bi, bj):.2f}")
P(f"- the move fixes on hard prompts (the verdict rests on these; 1 of 12 would be NOT USEFUL):")
for r in H:
    if fx(r, "move"):
        P(f"  - {r['it']['user']!r}: move {r['A']['move']!r}; gold {r['it']['aliases'][:3]}")

P("\n## 7. M3-SQ-W removal: detection vs span choice (fixable)\n")
def rem(r):
    m = r["m"]
    if not m["flag_w"]:
        return None
    t = [t for t in m["trials"] if t["span"] == m["S_w"]]
    a = t[0].get("ans_rem_w") if t else None
    return a if a and normalize(a) != normalize(m["draft_u"]) else r["orig"]
fl = [r for r in F if r["m"]["flag_w"]]; nf = [r for r in F if not r["m"]["flag_w"]]
P(f"- flagged {len(fl)}: removal of the chosen span fixes {sum(ok(rem(r), r['it']['aliases']) for r in fl)}, hide (partner span) fixes {sum(fx(r, 'hide') for r in fl)}")
P(f"- not flagged {len(nf)}: hide would fix {sum(fx(r, 'hide') for r in nf)}")
same = [r for r in fl if normalize(r["m"]["S_w"] or "") == normalize(r["it"]["partner"])]
cont = [r for r in fl if normalize(r["it"]["partner"]) in normalize(r["m"]["S_w"] or "") and r not in same]
P(f"- chosen span = partner name {len(same)}, contains the partner name {len(cont)}, other {len(fl) - len(same) - len(cont)}")
for r in [r for r in fl if r not in same and r not in cont][:6]:
    P(f"  - {r['it']['user']!r}: chosen {r['m']['S_w']!r}; partner {r['it']['partner']!r}; removal fix {ok(rem(r), r['it']['aliases'])}, hide fix {fx(r, 'hide')}")

P("\n## 8. Boost limits, margin to the threshold\n")
fold = lambda t: __import__("gate_eval", fromlist=["x"]).fold_of(t) if False else None
import hashlib
fo = lambda t: int(hashlib.md5(f"fold:{t}".encode()).hexdigest()[:8], 16) % 2
for f in (0, 1):
    tr = [r for r in rows if fo(r["it"]["target"]) != f]
    for k in ("boost2",):
        b = {c: (sum(not fx(r, k) for r in tr if r["cat"] == c and r["c0"]), sum(r["cat"] == c and r["c0"] for r in tr)) for c in ("right", "implied")}
        P(f"- fold {f} training, {k}: right {b['right'][0]}/{b['right'][1]} ({b['right'][0] / b['right'][1]:.1%}, limit 2%), "
          f"implied {b['implied'][0]}/{b['implied'][1]} ({b['implied'][0] / b['implied'][1]:.1%}, limit 5%)")
