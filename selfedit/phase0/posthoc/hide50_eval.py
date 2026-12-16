"""The 50 cases (PREREG_M3SQ.md "The 50 cases: hiding the whole distractor sentence").
  python posthoc/hide50_eval.py > out_hide50/report.md
"""
import glob, json, sys
from collections import Counter
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, normalize, read_jsonl
from gate_eval import ok

I = {x["qid"]: x for x in read_jsonl("out_hide50/items.jsonl")}
R = {}
for f in sorted(glob.glob("out_hide50/results.jsonl.shard*")):
    for l in open(f):
        x = json.loads(l); R.setdefault(x["qid"], x)
rows = []
for q, r in R.items():
    it = I[q]; r["it"] = it
    for v in r["conds"].values():
        v["right"] = ok(v["answer"], it["aliases"])
        v["partner"] = bool(v["answer"]) and alias_match(v["answer"], it["p_aliases"]) and not v["right"]
    r["knows"] = r["conds"]["bare question"]["right"]
    rows.append(r)
same = sum(normalize(r["conds"]["full"]["answer"]) == normalize(r["it"]["draft"]) for r in rows)
P = print
P(f"# The 50 cases: hiding the whole distractor sentence (Qwen3.5-9B dev, oracle spans)\n\n- {len(rows)} of {len(I)} prompts run; "
  f"check: full-prompt answer equals the recorded draft on {same}/{len(rows)} ({same / max(1, len(rows)):.1%}; needs >= 98%)\n")
CONDS = ["full", "name hidden", "frame hidden", "sentence hidden", "bare question", "rewrite"]
GROUPS = ["fixed", "hide fails", "removal fixes", "rule blocks", "not a candidate"]
P("## Right answers under each condition (greedy), by M3-SQ outcome group\n")
P("| group | n | 9B knows (bare right) | " + " | ".join(CONDS) + " |\n|" + "---|" * (len(CONDS) + 3))
for g in GROUPS:
    xs = [r for r in rows if r["group"] == g]
    cells = []
    for c in CONDS:
        ys = [r for r in xs if c in r["conds"]]
        cells.append(f"{sum(r['conds'][c]['right'] for r in ys)}/{len(ys)}")
    P(f"| {g} | {len(xs)} | {sum(r['knows'] for r in xs)} | " + " | ".join(cells) + " |")

H = [r for r in rows if r["group"] == "hide fails"]
P("\n## The 50 'hide fails' prompts\n")
P(f"- families: {dict(Counter(r['family'] for r in H))}; with a separate context sentence: {sum(r['has_ctx'] for r in H)}")
P(f"- 9B does not know the target (bare question wrong): {sum(not r['knows'] for r in H)}")
art = [r for r in H if r["conds"].get("name hidden", {}).get("right")]
P(f"- hiding only the name already gives the right answer: {len(art)} "
  f"(M3-SQ's removal test compares first tokens only; same first token in "
  f"{sum(r['conds']['full']['top'] == r['conds']['name hidden']['top'] for r in art)} of them)")
for r in art[:6]:
    P(f"  - {r['user']!r}: draft {r['it']['draft']!r} -> name hidden {r['conds']['name hidden']['answer']!r}")
K = [r for r in H if r["has_ctx"] and r["knows"]]
n_s = sum(r["conds"]["sentence hidden"]["right"] for r in K)
P(f"\n**Pre-registered reading** (hide fails, context sentence, 9B knows; n={len(K)}): sentence hidden right on {n_s}/{len(K)} "
  f"({n_s / max(1, len(K)):.0%}) -> " + ("INTERNAL MATCHES TEXT" if n_s >= 0.8 * len(K) else "INTERNAL FALLS SHORT" if n_s <= 0.5 * len(K) else "IN BETWEEN")
  + f". Bare question right on {len(K)}/{len(K)} by construction; rewrite right on {sum(r['conds'].get('rewrite', {}).get('right', False) for r in K)}/{sum('rewrite' in r['conds'] for r in K)}.")
for lab, xs in (("hide fails, context, 9B knows", K), ("hide fails, context, 9B does not know", [r for r in H if r["has_ctx"] and not r["knows"]]),
                ("fixed (reference), context, 9B knows", [r for r in rows if r["group"] == "fixed" and r["has_ctx"] and r["knows"]])):
    if not xs:
        continue
    P(f"\n### {lab} (n={len(xs)})\n\n| condition | right | overshadower's answer | median margin log p(right) - log p(draft) | margin > 0 | right first token in top 1 / top 5 |\n|---|---|---|---|---|---|")
    for c in CONDS:
        ys = [r for r in xs if c in r["conds"]]
        if not ys:
            continue
        m = [r["conds"][c]["margin"] for r in ys]; rk = [r["conds"][c]["rank_right"] for r in ys]
        P(f"| {c} | {sum(r['conds'][c]['right'] for r in ys)}/{len(ys)} | {sum(r['conds'][c]['partner'] for r in ys)} | {np.median(m):+.2f} | "
          f"{np.mean(np.array(m) > 0):.0%} | {np.mean(np.array(rk) == 1):.0%} / {np.mean(np.array(rk) <= 5):.0%} |")

# where the remaining contamination sits: name vs frame
P("\n## Name vs frame (hide fails with a context sentence; margin change from the full prompt)\n")
Hc = [r for r in H if r["has_ctx"] and "frame hidden" in r["conds"] and "name hidden" in r["conds"]]
if Hc:
    d = lambda r, c: r["conds"][c]["margin"] - r["conds"]["full"]["margin"]
    P(f"- n={len(Hc)}; median margin gain: name hidden {np.median([d(r, 'name hidden') for r in Hc]):+.2f}, frame hidden "
      f"{np.median([d(r, 'frame hidden') for r in Hc]):+.2f}, sentence hidden {np.median([d(r, 'sentence hidden') for r in Hc]):+.2f}")
    P(f"- sentence hidden right but name hidden wrong: {sum(r['conds']['sentence hidden']['right'] and not r['conds']['name hidden']['right'] for r in Hc)}; "
      f"frame hidden alone right: {sum(r['conds']['frame hidden']['right'] for r in Hc)}")
    P(f"- sentence hidden vs bare question (text) on the same prompts: margin median {np.median([r['conds']['sentence hidden']['margin'] for r in Hc]):+.2f} vs "
      f"{np.median([r['conds']['bare question']['margin'] for r in Hc]):+.2f}; answers agree on "
      f"{sum(normalize(r['conds']['sentence hidden']['answer']) == normalize(r['conds']['bare question']['answer']) for r in Hc)}/{len(Hc)}")

P("\n## Examples (hide fails)\n")
for r in H[:14]:
    c = r["conds"]
    P(f"- {r['user']!r} [{r['family']}; knows: {r['knows']}]: draft {r['it']['draft']!r}; " + "; ".join(
        f"{k}: {c[k]['answer']!r} ({c[k]['margin']:+.1f})" for k in CONDS[1:] if k in c))
