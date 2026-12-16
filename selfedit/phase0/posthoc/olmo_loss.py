import sys
from collections import Counter
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, read_jsonl
from p20_report import load
from m4fix import subject_is_answer, stated_partial
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
U = {x["qid"]: x["user"] for x in read_jsonl("out_fresh3/items.jsonl")}
for d, lab in (("out_mistral24_fresh3", "Mistral-Small-24B"), ("out_olmo7_fresh3", "OLMo-3-7B"), ("out_9b_fresh3", "Qwen3.5-9B"), ("out_fresh3", "Qwen3.5-27B")):
    R, B = load(f"{d}/results.jsonl"), load(f"{d}/baseline.jsonl")
    nat = [r for r in R.values() if r["kind"] == "natural"]
    known = [r for r in nat if ok(r["solo"], r)]
    ov = [r for r in known if alias_match(r["orig"], r["p_aliases"]) and not ok(r["orig"], r) and not is_non_answer(r["orig"])]
    c = Counter()
    for r in ov:
        b = B[r["qid"]]["baseline"]
        if r.get("subject_src") != "selfq": k = "self-query subject not found"
        elif not r["R_keeps"]: k = "draft not top without subject"
        elif r["stated"]: k = "stated"
        elif subject_is_answer(r): k = "fix A blocks"
        elif stated_partial(r, U[r["qid"]]): k = "fix B blocks"
        elif not ok(b, r): k = "rewrite answer wrong"
        else: k = "FIXED"
        c[k] += 1
    print(f"{lab}: natural {len(nat)}, known target {len(known)} ({len(known)/len(nat):.0%}), overshadowed {len(ov)} | {dict(c.most_common())}")
