"""Add the mixed set to the OPT run: items with fold and self-query subject (PREREG "Probe-guided attention edit")."""
import json, sys
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import read_jsonl
from gate_eval import fold_of, shards
R = shards("out_mixed_dev/q9/results.jsonl")
with open("out_opt/items_mixed_q9.jsonl", "w") as f:
    for it in read_jsonl("out_mixed_dev/items.jsonl"):
        if it["qid"] in R:
            f.write(json.dumps({"qid": it["qid"], "user": it["user"], "target": it["target"], "fold": fold_of(it["target"]),
                                "cat": "mixed", "fam": "MIXED_DEV", "subject_span": R[it["qid"]].get("subject_span") or ""}, ensure_ascii=False) + "\n")
print("mixed items:", sum(1 for _ in open("out_opt/items_mixed_q9.jsonl")))
