import sys; sys.path.insert(0, "/home/marie/.ssh/selfedit/phase0")
from p0_verify import pick_correct
from p0_eval import split_of, prevalence, tune_and_test, POPULATIONS, table
from common import read_jsonl
verify, vote, pairs, stage1, pip = sys.argv[1:6]
recs = read_jsonl(verify); vt = {r["qid"]: r for r in read_jsonl(vote)}
for r in recs:
    r["_split"] = split_of(r["qid"]); v = vt[r["qid"]]
    r["_draft_correct"] = v["clusters"][v["draft_cluster"]]["correct"]
pis = prevalence(pairs, stage1, pip == "1")
grid = [0, 1, 2, 4, 8, 12, 16, 24, 32, 48]
for pop, groups in POPULATIONS.items():
    items = [r for r in recs if r["group"] in groups]
    if len({r["group"] for r in items}) < 2: continue
    rows = [(f"verifier, {n} candidates, extended grid", tune_and_test(items, lambda r, g, n=n: pick_correct(r, n, g), grid, pis[pop])) for n in ("edit", "plain", "sample")]
    print(table(rows, pop, pis[pop]))
