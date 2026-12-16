"""Items for the OLMo-3.1-32B dev run (experiment 2): the 2061 prompts of out_opt/items_prot.jsonl plus each prompt's
bare question (from the source item files; else the user message's last sentence). -> out_olmo32_dev/items.jsonl"""
import json, re, sys
sys.path.insert(0, ".")
from common import read_jsonl
Q = {}
for f in ("out_9b_dev/items.jsonl", "out_9b_dev2/items.jsonl", "out_implied_dev/items_all.jsonl", "out_nearmiss_dev/items.jsonl",
          "out_mixed_dev/items.jsonl", "out_m3sq/items.jsonl"):
    try:
        for x in read_jsonl(f):
            if x.get("question"):
                Q.setdefault(x["qid"], x["question"])
    except FileNotFoundError:
        pass
n_src = 0
with open("out_olmo32_dev/items.jsonl", "w") as fo:
    for x in read_jsonl("out_opt/items_prot.jsonl"):
        q = Q.get(x["qid"])
        if q:
            n_src += 1
        else:
            q = re.split(r"(?<=[.!])\s+", x["user"])[-1]
        fo.write(json.dumps({**x, "question": q}, ensure_ascii=False) + "\n")
print(f"bare question from source files for {n_src} of 2061 prompts; the rest from the last sentence")
