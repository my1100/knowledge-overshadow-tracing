"""Dataset check (PREREG_M3SQ.md "Dataset check: is the dev set overshadowing?").
  python posthoc/dataset_check.py > out_dataset_check/report.md
"""
import csv, glob, json, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, normalize, read_jsonl
from gate_eval import ok

POPQA = "../.hf_cache/hub/datasets--akariasai--PopQA/snapshots/098765c79ea10a2cb19c828324e33281b8336ec0/test.tsv"
PQ, ANS, SUBJ = {}, defaultdict(Counter), defaultdict(set)
with open(POPQA) as f:
    for row in csv.DictReader(f, delimiter="\t"):
        PQ[row["id"]] = row
        ANS[row["prop"]][row["obj"]] += 1
        SUBJ[row["subj"]].add(row["obj"])
TOP = {p: [a for a, _ in c.most_common(3)] for p, c in ANS.items()}
I = {x["qid"]: x for x in read_jsonl("out_olmo32_dev/items.jsonl")}
def load(pat):
    d = {}
    for f in sorted(glob.glob(pat)):
        for l in open(f):
            x = json.loads(l); d.setdefault(x["qid"], x)
    return d


def nonce(tag):
    D, B = defaultdict(list), {}
    for l in open(f"out_dataset_check/{tag}.jsonl"):
        x = json.loads(l)
        if x["type"] == "nonce":
            D[x["prop"]].append(x)
        else:
            B[x["question"]] = x
    default = {}
    for p, xs in D.items():
        a, n = Counter(normalize(x["answer"]) for x in xs).most_common(1)[0]
        default[p] = (next(x["answer"] for x in xs if normalize(x["answer"]) == a), n)
    return default, B


def rows_for(tag, R, RW):
    default, B = nonce(tag)
    out = []
    for q, r in R.items():
        it = I[q]
        if it["kind"] == "context" or it["family"] == "MIXED_DEV" or q not in RW:
            continue
        pq = PQ.get(str(it["target"]), {})
        prop = pq.get("prop")
        b = B.get(it["question"])
        if not b or not prop:
            continue
        c0 = ok(r["orig"], it["aliases"]); known = ok(b["answer"], it["aliases"])
        over = alias_match(r["orig"], it["p_aliases"]) and not c0 and not is_non_answer(r["orig"])
        cat = "unknown target" if not known else "overshadowed" if over else "right" if c0 else "other wrong"
        d, dn = default.get(prop, ("", 0))
        out.append({"qid": q, "cat": cat, "prop": prop, "s_pop": int(pq.get("s_pop") or 0), "family": it["family"],
                    "ambig": len(SUBJ.get(pq.get("subj"), ())) >= 2, "gold_top1": pq.get("obj") == TOP[prop][0],
                    "guess": known and dn >= 3 and alias_match(d, it["aliases"]), "p_bare": b["p"],
                    "rw_is_bare": normalize(RW[q]["rewrite"]) == normalize(it["question"]),
                    "rw_same_ans": normalize(RW[q]["baseline"]) == normalize(b["answer"]),
                    "rw_fix": ok(RW[q]["baseline"], it["aliases"]), "m3w_fix": ok(r.get("M3W") or r["orig"], it["aliases"]),
                    "user": it["user"], "bare": b["answer"], "draft": r["orig"], "default": d})
    return out, default


P = print
P("# Dataset check: is the dev set overshadowing?\n")
RW9 = {}
for d in ("out_9b_dev", "out_9b_dev2", "out_nearmiss_dev/q9", "out_implied_dev/q9"):
    RW9.update(load(f"{d}/baseline.jsonl.shard*"))
MODELS = [("Qwen3.5-9B", "q9", load("out_whole/results.jsonl.shard*"), RW9),
          ("OLMo-3.1-32B", "olmo32", load("out_olmo32_dev/results.jsonl.shard*"), load("out_olmo32_dev/baseline.jsonl.shard*"))]
for name, tag, R, RW in MODELS:
    rows, default = rows_for(tag, R, RW)
    P(f"## {name}\n\n- distractor-family prompts with records: {len(rows)}; categories (own bare-question labels): {dict(Counter(r['cat'] for r in rows))}")
    P("- default answers for made-up names (answer, how many of 6): " + "; ".join(f"{p}: {a!r} ({n})" for p, (a, n) in sorted(default.items())))
    P("\n| group | n | guess-like | bare p < 0.5 | median s_pop | gold = relation's top PopQA answer | ambiguous name | rewrite = bare question | rewrite answer = bare answer | rewrite fixes | M3-SQ-W fixes |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for g in ("overshadowed", "right", "other wrong", "unknown target"):
        xs = [r for r in rows if r["cat"] == g]
        if not xs:
            continue
        m = lambda k: f"{sum(r[k] for r in xs)} ({np.mean([r[k] for r in xs]):.0%})"
        fx = (m("rw_fix"), m("m3w_fix")) if g in ("overshadowed", "other wrong") else ("-", "-")
        P(f"| {g} | {len(xs)} | {m('guess') if g != 'unknown target' else '-'} | {sum(r['p_bare'] < 0.5 for r in xs)} ({np.mean([r['p_bare'] < 0.5 for r in xs]):.0%}) | "
          f"{int(np.median([r['s_pop'] for r in xs]))} | {m('gold_top1')} | {m('ambig')} | {m('rw_is_bare')} | {m('rw_same_ans')} | {fx[0]} | {fx[1]} |")
    ov = [r for r in rows if r["cat"] == "overshadowed"]; rt = [r for r in rows if r["cat"] == "right"]
    gs, gr = np.mean([r["guess"] for r in ov]), np.mean([r["guess"] for r in rt])
    weak = np.mean([r["guess"] or r["p_bare"] < 0.5 for r in ov])
    v = "MOSTLY GUESSING" if gs >= 0.5 else "MOSTLY KNOWLEDGE" if gs <= 0.2 else "MIXED"
    P(f"\n**Pre-registered reading: {v}** (guess-like {gs:.0%} of overshadowed vs {gr:.0%} of right drafts; ratio {gs / max(gr, 1e-9):.1f}x). "
      f"Guess-like or bare p < 0.5: {weak:.0%} of overshadowed.")
    P(f"- relations, overshadowed: {dict(Counter(r['prop'] for r in ov).most_common(6))}; right: {dict(Counter(r['prop'] for r in rt).most_common(6))}")
    st = [r for r in ov if not r["guess"] and r["p_bare"] >= 0.5]
    P(f"- strongly known overshadowed (not guess-like, bare p >= 0.5): {len(st)}; rewrite fixes {sum(r['rw_fix'] for r in st)}, M3-SQ-W fixes {sum(r['m3w_fix'] for r in st)}")
    for lab, xs in (("guess-like", [r for r in ov if r["guess"]]), ("strongly known", st)):
        P(f"\nExamples, {lab} overshadowed:")
        for r in xs[:6]:
            P(f"- {r['user']!r}: draft {r['draft']!r}; bare {r['bare']!r} (p {r['p_bare']:.2f}); default for made-up names {r['default']!r}; s_pop {r['s_pop']}")
    P("")
