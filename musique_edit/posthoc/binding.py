"""Offline: (1) wrong answers classified by which question condition the draft fails to respect (uses the dataset's hop
decomposition, gold); (2) fixes per class for the main arms; (3) entities per clause under the current units (rough proxy)."""
import collections, glob, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import m0_baseline as m0, m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
Gl, Cb, Am, Ou = ld("out_global/records.part*.jsonl"), ld("out_combo/records*.jsonl"), ld("out_amprules/records.part*.jsonl"), ld("out_outlier/records.part*.jsonl")
ALL = [i for i in items if i in Gl]
RIGHT = [i for i in ALL if items[i]["base_right"]]; WRONG = [i for i in ALL if not items[i]["base_right"]]
P = print
inc = lambda a, t: bool(a) and bool(m0.norm(a)) and m0.norm(a) in m0.norm(t)
ptxt = lambda p: p["title"] + " " + p["paragraph_text"]
def info(i):
    r = items[i]["r"]; hops = r["question_decomposition"]; ps = r["paragraphs"]
    bridges = [h["answer"] for h in hops[:-1]]
    return r, hops, ps, bridges
def cls(i):
    r, hops, ps, bridges = info(i)
    d = items[i]["g"]["final"]
    if any(m0.norm(d) == m0.norm(b) or (inc(b, d) and len(m0.norm(d).split()) <= len(m0.norm(b).split()) + 2) for b in bridges):
        return "A. draft is an earlier hop's answer (outer condition dropped)"
    where = [k for k, p in enumerate(ps) if inc(d, ptxt(p))]
    if not where:
        return "D. draft not found in any paragraph"
    fin = hops[-1]["paragraph_support_idx"]
    if fin in where:
        return "C. draft taken from the final-hop paragraph (right place, wrong span)"
    if any(any(inc(b, ptxt(ps[k])) for b in bridges) for k in where):
        return "B2. draft from another paragraph that mentions a bridge entity"
    return "B1. draft from a paragraph that mentions no bridge entity (inner condition dropped)"
P("## 1. Which question condition does the wrong draft fail to respect? (gold hop decomposition; 128 wrong items)\n")
C = collections.defaultdict(list)
for i in WRONG:
    C[cls(i)].append(i)
ok = lambda i, a: m0.norm(a) != m0.norm(items[i]["g"]["final"]) and bool(m0.correct(a, [items[i]["r"]["answer"]] + list(items[i]["r"].get("answer_aliases") or []))[0])
arms = [("option 2 λ1", lambda i: Gl[i]["arms"]["o2 l1 attn"]["answer"]), ("clause outlier power", lambda i: Cb[i]["arms"]["outlier | 64 heads | power"]["answer"]),
        ("suppress only", lambda i: Am[i]["arms"]["suppress only"]["answer"]), ("question subject x3", lambda i: Am[i]["arms"]["subject x3"]["answer"])]
P("| class | items | " + " | ".join(f"fixed: {n}" for n, _ in arms) + " |\n|---|---|" + "---|" * len(arms))
for k in sorted(C):
    P(f"| {k} | {len(C[k])} | " + " | ".join(str(sum(ok(i, f(i)) for i in C[k])) for _, f in arms) + " |")
P(f"| all | {len(WRONG)} | " + " | ".join(str(sum(ok(i, f(i)) for i in WRONG)) for _, f in arms) + " |")
P("\nRight items, for comparison: the final-hop paragraph mentions a bridge entity on "
  f"{sum(any(inc(b, ptxt(info(i)[2][info(i)[1][-1]['paragraph_support_idx']])) for b in info(i)[3]) for i in RIGHT)} of {len(RIGHT)}; "
  f"the answer's paragraph(s) include the final-hop paragraph on {sum(inc(items[i]['g']['final'], ptxt(info(i)[2][info(i)[1][-1]['paragraph_support_idx']])) for i in RIGHT)}.")
P("\nBy cause label:\n")
def grp(it):
    if it["confirmed"]: return "confirmed overshadowing"
    if it["loose_stands"] or it["cause"] == "overshadowing by a distractor": return "other overshadowing"
    return it["cause"]
gs = ["confirmed overshadowing", "other overshadowing", "other", "stopped short", "cannot use the evidence", "perturbation"]
P("| class | " + " | ".join(gs) + " |\n|---|" + "---|" * len(gs))
for k in sorted(C):
    c = collections.Counter(grp(items[i]) for i in C[k])
    P(f"| {k[:2]} | " + " | ".join(str(c[g]) for g in gs) + " |")
P("\n## 2. Entities per unit under the current units (proxy: runs of capitalised words, numbers excluded)\n")
CAP = re.compile(r"(?:[A-Z][\w'’.-]*)(?:\s+(?:of|the|de|van|von|da|and|&)?\s*[A-Z][\w'’.-]*)*")
def nent(text, first=True):
    t = text.strip()
    runs = [m for m in CAP.finditer(t)]
    out = 0
    for m in runs:
        s = m.group(0)
        if m.start() == 0 and len(s.split()) == 1 and s.lower() in STOP:
            continue
        out += 1
    return out
STOP = set("the a an in on at it he she they his her its this that these those there after before during when while as by for from with and but or if because although since who which what where why how one two also however".split())
U = {json.loads(l)["id"]: json.loads(l) for f in ("units_dev.jsonl", "units_olmo_extra.jsonl") for l in open(os.path.join(HERE, f))}
dn, qn = [], []
for i in ALL:
    if i not in U: continue
    for d in U[i]["docs"]:
        for u in d["units"][1:]:
            dn.append(nent(u["text"]))
    for u in U[i]["question_units"]:
        qn.append(nent(u["text"] if isinstance(u, dict) else u))
dn, qn = np.array(dn), np.array(qn)
P(f"- document clauses ({len(dn)}; items with units {sum(i in U for i in ALL)} of {len(ALL)}): 0 entities {np.mean(dn == 0):.0%}, 1 {np.mean(dn == 1):.0%}, 2 {np.mean(dn == 2):.0%}, 3+ {np.mean(dn >= 3):.0%}")
P(f"- question phrases ({len(qn)}): 0 entities {np.mean(qn == 0):.0%}, 1 {np.mean(qn == 1):.0%}, 2+ {np.mean(qn >= 2):.0%}")
