"""Revision-2 dev: why are context prompts (B/E, answer stated) still flagged? Dev only."""
import glob, json, sys, ast
sys.path.insert(0, ".")
from common import normalize, alias_match
from p9_icp import build_items
it = {x["qid"]: x for x in build_items() if x["set"] == "dev"}
rs = [json.loads(l) for f in sorted(glob.glob("out_icp_dev/results.jsonl.shard*")) for l in open(f)]
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
for c in ("B", "E"):
    xs = [r for r in rs if r["cond"] == c]
    print(f"\n## {c}: {len(xs)} prompts; stated={sum(r['stated'] for r in xs)}, indep={sum(r['indep'] for r in xs)}, "
          f"draft right={sum(ok(r['orig'], r) for r in xs)}, flagged={sum(r['flag'] for r in xs)}")
    for r in xs:
        if not r["flag"]:
            continue
        x = it[r["qid"]]
        tr = r["trials"] if isinstance(r["trials"], list) else ast.literal_eval(r["trials"])
        print(f"- user={x['user']!r}\n  ans_entity={x['answer_entity']!r} draft={r['orig']!r} M2={r['M2']!r} "
              f"right={ok(r['orig'], r)}->{ok(r['M2'], r)}\n  R^={r['subject_span']!r} stated={r['stated']} "
              f"lp*={r['lp_star']:.2f} lpR={r['lpR']:.2f} S={r['S']!r}")
        for t in tr:
            print(f"    cand {t['span']!r} llr={t['llr']:.2f} copy={t['copy']} changes={t['changes']} t_rem={t['t_rem']!r}")
