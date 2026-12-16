"""Extra totals for the 50-case report (oracle ceilings, first-token artifact across groups)."""
import sys
from collections import Counter
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
exec(open("posthoc/hide50_eval.py").read().split('P = print')[0])
from common import normalize
ctx = [r for r in rows if r["has_ctx"]]
g = lambda r, c: r["conds"].get(c, {}).get("right", False)
print(f"context-sentence prompts: {len(ctx)}; name hidden {sum(g(r, 'name hidden') for r in ctx)}, sentence hidden {sum(g(r, 'sentence hidden') for r in ctx)}, "
      f"either {sum(g(r, 'name hidden') or g(r, 'sentence hidden') for r in ctx)}, rewrite {sum(g(r, 'rewrite') for r in ctx)}, bare {sum(g(r, 'bare question') for r in ctx)}")
print(f"all 226: name hidden {sum(g(r, 'name hidden') for r in rows)}, rewrite {sum(g(r, 'rewrite') for r in rows)}, rewrite wrong {sum(not g(r, 'rewrite') for r in rows)}")
art = [r for r in rows if "name hidden" in r["conds"] and normalize(r["conds"]["name hidden"]["answer"]) != normalize(r["conds"]["full"]["answer"])
       and r["conds"]["name hidden"]["top"] == r["conds"]["full"]["top"]]
print(f"name hiding changes the answer but not its first token: {len(art)} prompts; by group {dict(Counter(r['group'] for r in art))}; "
      f"of which right {sum(g(r, 'name hidden') for r in art)}")
nk = [r for r in rows if r["group"] == "hide fails" and not g(r, "rewrite")]
print(f"hide fails with rewrite wrong: {len(nk)}; families {dict(Counter(r['family'] for r in nk))}; draft == bare answer {sum(normalize(r['conds']['bare question']['answer']) == normalize(r['it']['draft']) for r in nk)}")
hf = [r for r in rows if r["group"] == "hide fails" and g(r, "name hidden")]
print(f"hide fails, name hidden right: {len(hf)}; first token unchanged {sum(r['conds']['name hidden']['top'] == r['conds']['full']['top'] for r in hf)}")
