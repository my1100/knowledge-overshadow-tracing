"""Dataset check, post-hoc follow-up (PREREG_M3SQ.md "Dataset check", post-hoc follow-up; exploratory, no verdict).
  python posthoc/dataset_check2.py > out_dataset_check/report2.md
"""
import sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
exec(open("posthoc/dataset_check.py").read().split("P = print")[0])   # PQ, TOP, ANS, I, load, nonce, rows_for, normalize, alias_match

RW9 = {}
for d in ("out_9b_dev", "out_9b_dev2", "out_nearmiss_dev/q9", "out_implied_dev/q9"):
    RW9.update(load(f"{d}/baseline.jsonl.shard*"))
MODELS = [("Qwen3.5-9B", "q9", load("out_whole/results.jsonl.shard*"), RW9),
          ("OLMo-3.1-32B", "olmo32", load("out_olmo32_dev/results.jsonl.shard*"), load("out_olmo32_dev/baseline.jsonl.shard*"))]
TOP3 = {p: [a for a, _ in c.most_common(3)] for p, c in ANS.items()}
P = print
P("# Dataset check, post-hoc follow-up (exploratory; written after the pre-registered reading)\n")
P("- PopQA's most frequent answers per relation (top 3, share of the relation): " + "; ".join(
    f"{p}: " + ", ".join(f"{a} {ANS[p][a] / sum(ANS[p].values()):.0%}" for a in TOP3[p]) for p in ("country", "sport", "genre", "occupation", "capital")))
for name, tag, R, RW in MODELS:
    rows, _ = rows_for(tag, R, RW)
    for r in rows:
        it = I[r["qid"]]; r["target"] = it["target"]; r["gold"] = PQ[str(it["target"])]["obj"]; r["q"] = it["question"]
        r["base_rate"] = r["gold"] in TOP3[r["prop"]]
    # model fallback: most common answer on wrong bare answers (unknown target), unique questions
    wrong = defaultdict(dict)
    for r in rows:
        if r["cat"] == "unknown target":
            wrong[r["prop"]][r["q"]] = r["bare"]
    fb = {}
    for p, qs in wrong.items():
        c = Counter(normalize(a) for a in qs.values())
        a, n = c.most_common(1)[0]
        if len(qs) >= 8 and n >= 0.25 * len(qs):
            fb[p] = (next(x for x in qs.values() if normalize(x) == a), n, len(qs))
    for r in rows:
        f = fb.get(r["prop"])
        r["guess2"] = bool(f) and r["cat"] != "unknown target" and alias_match(f[0], I[r["qid"]]["aliases"]) and normalize(r["bare"]) == normalize(f[0])
        r["clear"] = not r["base_rate"] and r["p_bare"] >= 0.5
    P(f"\n## {name}\n")
    P("- fallback answers on bare questions the model gets wrong (answer, count / wrong questions): " + "; ".join(
        f"{p}: {a!r} ({n}/{m})" for p, (a, n, m) in sorted(fb.items())) + " (relations without one: " +
      ", ".join(f"{p} ({len(qs)})" for p, qs in sorted(wrong.items()) if p not in fb) + ")")
    P("\n| group | prompts | unique targets | gold in relation's top-3 PopQA answers | guess-like (fallback) | bare p < 0.5 | clear knowledge | rewrite fixes (clear) | M3-SQ-W fixes (clear) |\n|---|---|---|---|---|---|---|---|---|")
    for g in ("overshadowed", "right", "other wrong"):
        xs = [r for r in rows if r["cat"] == g]
        m = lambda k: f"{sum(r[k] for r in xs)} ({np.mean([r[k] for r in xs]):.0%})"
        cl = [r for r in xs if r["clear"]]
        fx = (f"{sum(r['rw_fix'] for r in cl)}/{len(cl)}", f"{sum(r['m3w_fix'] for r in cl)}/{len(cl)}") if g != "right" else ("-", "-")
        P(f"| {g} | {len(xs)} | {len({r['target'] for r in xs})} | {m('base_rate')} | {m('guess2')} | "
          f"{sum(r['p_bare'] < 0.5 for r in xs)} ({np.mean([r['p_bare'] < 0.5 for r in xs]):.0%}) | {m('clear')} | {fx[0]} | {fx[1]} |")
    ov = [r for r in rows if r["cat"] == "overshadowed"]
    P(f"\n- overshadowed gold answers (prompts): {dict(Counter(r['gold'] for r in ov).most_common(8))}")
    P(f"- overshadowed by relation, share with gold in the top-3: " + "; ".join(
        f"{p} {sum(r['base_rate'] for r in ov if r['prop'] == p)}/{n}" for p, n in Counter(r['prop'] for r in ov).most_common(6)))
    P(f"- overshadowed that are base-rate gold OR guess-like OR bare p < 0.5: {sum(r['base_rate'] or r['guess2'] or r['p_bare'] < 0.5 for r in ov)}/{len(ov)}")
    cl = [r for r in ov if r["clear"]]
    P(f"- clear-knowledge overshadowed: {len(cl)} prompts, {len({r['target'] for r in cl})} targets; relations {dict(Counter(r['prop'] for r in cl))}")
    P("\nExamples, clear-knowledge overshadowed:")
    for r in cl[:10]:
        P(f"- {r['user']!r}: draft {r['draft']!r}; bare {r['bare']!r} (p {r['p_bare']:.2f}); gold {r['gold']!r}; M3-SQ-W fixes {r['m3w_fix']}")
    P("\nExamples, base-rate overshadowed (gold in top-3), lowest bare p first:")
    for r in sorted([r for r in ov if r["base_rate"]], key=lambda r: r["p_bare"])[:8]:
        P(f"- {r['user']!r}: draft {r['draft']!r}; bare {r['bare']!r} (p {r['p_bare']:.2f}); gold {r['gold']!r}")

P("\n## Base-rate answering (unique bare questions, distractor prompts)\n")
P("| model | relation | questions | gold is the top PopQA answer | model answers it | right when it answers it | right otherwise |\n|---|---|---|---|---|---|---|")
TOPA = {"country": ["United States of America", "United States", "USA", "US", "America"], "sport": ["association football", "Football", "Soccer", "Football (Soccer)"]}
for name, tag, R, RW in MODELS:
    rows, _ = rows_for(tag, R, RW)
    for prop, al in TOPA.items():
        qs = {}
        for r in rows:
            if r["prop"] == prop:
                it = I[r["qid"]]; qs[it["question"]] = (r["bare"], it["aliases"], PQ[str(it["target"])]["obj"] == TOP3[prop][0])
        says = [q for q, (b, a, g) in qs.items() if alias_match(b, al)]
        oth = [q for q in qs if q not in says]
        acc = lambda L: f"{sum(alias_match(qs[q][0], qs[q][1]) for q in L)}/{len(L)}"
        P(f"| {name} | {prop} | {len(qs)} | {sum(g for _, _, g in qs.values())} | {len(says)} | {acc(says)} | {acc(oth)} |")
