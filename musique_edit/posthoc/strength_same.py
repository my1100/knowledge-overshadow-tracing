import glob, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import m0_baseline as m0
R = [json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, "out_strength/records.part*.jsonl"))) for l in open(f)]
for h in ("64", "all"):
    a = lambda r, s: m0.norm(r["arms"][f"outlier | {h} heads | {s}"]["answer"])
    for s in ("exp + power", "removal + power"):
        print(f"{h} heads: {s} = power (rerun) on {sum(a(r, s) == a(r, 'power (rerun)') for r in R)}/128; "
              f"margin |diff| median {sorted(abs(r['arms'][f'outlier | {h} heads | {s}']['margin'] - r['arms'][f'outlier | {h} heads | power (rerun)']['margin']) for r in R)[64]:.2f}")
    o = [r for r in R if any(d == "down" for d, _ in r["sel"].values())]
    print(f"{h} heads: suppress-only changes the answer on {sum(a(r, 'exp, suppress only') != m0.norm(r['plain']['answer']) for r in o)}/{len(o)} prompts with a suppressed clause")
