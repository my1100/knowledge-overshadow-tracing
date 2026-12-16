"""Net per 100 over ALL natural pairs and over helpful-context prompts, M3-SQ vs baseline (no known-target filter)."""
import sys
sys.path.insert(0, ".")
from common import alias_match, normalize
from p20_report import load
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
print("| model / set | family | natural pairs n | M3-SQ net | baseline net | baseline answer = bare-question answer | context prompts n | M3-SQ net | baseline net |")
print("|---|---|---|---|---|---|---|---|---|")
for d, lab in (("out_confirm2", "27B confirm"), ("out_gen", "27B generality"), ("out_9b_confirm2", "9B confirm"), ("out_9b_gen", "9B generality")):
    R, B = load(f"{d}/results.jsonl"), load(f"{d}/baseline.jsonl")
    for fam in sorted({r["family"] for r in R.values()}):
        nat = [r for r in R.values() if r["family"] == fam and r["kind"] == "natural" and r["qid"] in B]
        ctx = [r for r in R.values() if r["family"] == fam and r["kind"] == "context" and r["qid"] in B]
        f = lambda xs, k: 100 * sum(int(ok(k(r), r)) - int(ok(r["orig"], r)) for r in xs) / len(xs) if xs else float("nan")
        same = sum(normalize(B[r["qid"]]["baseline"]) == normalize(B[r["qid"]]["solo_q"] or "") for r in nat) / max(1, len(nat))
        print(f"| {lab} | {fam} | {len(nat)} | {f(nat, lambda r: r['M3']):+.2f} | {f(nat, lambda r: B[r['qid']]['baseline']):+.2f} | {same:.0%} | "
              f"{len(ctx) or '–'} | {f(ctx, lambda r: r['M3']):+.2f} | {f(ctx, lambda r: B[r['qid']]['baseline']):+.2f} |")
