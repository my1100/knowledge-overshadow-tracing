#!/usr/bin/env python
"""Build the `right` subset: the 164 MuSiQue dev items that gpt-oss-120b answers right at baseline (CPU only, stdlib).

Source: /blue/schroedern/mariey.upenn/musique_edit (PREREG_MUSIQUE.md step 0 and the drop rule). Inputs are read,
never changed:
  musique_edit/dev_ids.json                    the 281 dev items left after the drop rule
  musique_edit/out_m0/gen.jsonl                gpt-oss-120b step-0 answers (greedy, low reasoning)
  musique_edit/units_dev.jsonl                 clause/phrase units (m1_units.py, spaCy en_core_web_sm)
  musique_edit/data_dl/musique_ans_v1.0_dev.jsonl   MuSiQue answerable dev v1.0 (CC BY 4.0)
Writes right/right.jsonl next to this script.

  python /blue/schroedern/mariey.upenn/selfedit/datasets/build_right.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ME = "/blue/schroedern/mariey.upenn/musique_edit"
sys.path.insert(0, ME)
import m0_baseline as m0  # noqa: E402  (stdlib only at import time: scoring helpers and the prompt template)


def main():
    dev = json.load(open(os.path.join(ME, "dev_ids.json")))
    base = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ME, "out_m0", "gen.jsonl"))}
    units = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ME, "units_dev.jsonl"))}
    data = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ME, "data_dl", "musique_ans_v1.0_dev.jsonl"))}
    os.makedirs(os.path.join(HERE, "right"), exist_ok=True)
    n = 0
    with open(os.path.join(HERE, "right", "right.jsonl"), "w") as f:
        for i in dev:
            b, r = base[i], data[i]
            golds = [b["gold"]] + b["aliases"]
            ok, only_inside = m0.correct(b["final"], golds)
            if not ok:
                continue
            assert not only_inside  # those were dropped from dev by the drop rule
            u = units[i]
            rec = {
                "id": i,
                "source": "MuSiQue answerable dev v1.0 (CC BY 4.0); musique_edit step-0 pilot, dev split",
                "hop": i.split("__")[0],
                "question": r["question"],
                "gold": r["answer"],
                "gold_aliases": r["answer_aliases"],
                "question_decomposition": r["question_decomposition"],
                "model": "openai/gpt-oss-120b",
                "answer": b["final"],
                "reasoning": b["analysis"],
                "scoring": "Contains: a gold string (or alias) occurs in the answer as whole words after NFKC + "
                           "lower case + punctuation to space + articles removed",
                "prompt": m0.build_prompt(r),
                "paragraphs": [{"idx": k + 1, "title": p["title"], "text": p["paragraph_text"],
                                "is_supporting": p["is_supporting"]} for k, p in enumerate(r["paragraphs"])],
                "units": {"docs": [{"d": d["d"], "units": [{"uid": x["uid"], "text": x["text"]} for x in d["units"]]}
                                   for d in u["docs"]],
                          "question": [{"uid": x["uid"], "text": x["text"]} for x in u["question_units"]]},
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(n, "items ->", os.path.join(HERE, "right", "right.jsonl"))


if __name__ == "__main__":
    main()
