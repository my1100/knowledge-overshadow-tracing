#!/usr/bin/env python
"""Paraphrased-query variant of the CounterFact in-context set (user request 2026-12-12; CPU only, stdlib).
Reads items.jsonl and changes ONLY the question of every prompt (all records, labels, variants and ids are kept), so
the query no longer repeats the queried record word for word. Writes items_para.jsonl. Subjects and objects stay:
the question must still say which record it means.
  python build_para.py
"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
art = lambda o: ("an " if o[:1].lower() in "aeiou" else "a ") + o
NP = {   # the queried fact as a noun phrase, in other words than the record template (build_ko.AFF)
    "P101": lambda s, o: f"{s}, whose area of expertise is {o}",
    "P106": lambda s, o: f"{s}, who works professionally as {art(o)}",
    "P136": lambda s, o: f"{s}, a performer of {o}",
    "P641": lambda s, o: f"{s}, a professional {o} player",
    "P413": lambda s, o: f"{s}, who plays in the {o} position",
    "P1303": lambda s, o: f"{s}, who performs on the {o}",
    "P103": lambda s, o: f"{s}, whose native language is {o}",
    "P108": lambda s, o: f"{s}, who works for {o}",
}
Q = {"Location": "In which city did the event involving {np}, take place?",
     "Time": "In what year did the event involving {np}, take place?",
     "Gender": "What gender is {np}?"}
NEGQ = {"P103": "Which of these people has a mother tongue other than {o}?",
        "P19": "Which of these people has a birthplace other than {o}?",
        "P20": "Which of these people died somewhere other than {o}?",
        "P413": "Which of these people plays in a position other than {o}?"}
INSTR = "Answer with only the answer, no explanation."


def main():
    items = [json.loads(l) for l in open(os.path.join(HERE, "items.jsonl"))]
    n = 0
    with open(os.path.join(HERE, "items_para.jsonl"), "w") as f:
        for it in items:
            t = it["task"]
            for v, d in it["variants"].items():
                p = d["prompt"]
                if t in Q:
                    head, _, _ = p.rpartition("\n\n")
                    rel, o = it["group"]
                    newq = Q[t].format(np=NP[rel](it["query_subject"], o))
                    rec = re.search(r"\? (.*)\n" + re.escape(INSTR) + "$", p).group(1)   # the old (verbatim) query sentence
                    assert rec not in newq and rec in head
                    d["prompt"] = f"{head}\n\n{newq}\n{INSTR}"
                elif t == "Negation":
                    head, _, _ = p.rpartition("\n\n")
                    rel, o = it["group"]
                    d["prompt"] = f"{head}\n\n{NEGQ[rel].format(o=o)}\n{INSTR}"
                else:   # Logical: reword the question and the reversed ordering sentence of the query
                    m = re.search(r"Question:\nWhich event happened earliest\? Event A: (.*?) Event B: (.*?) Event C: (.*?) "
                                  r"Event A happened after Event B, and Event B happened after Event C\.\n"
                                  r"Answer with the event label only\.$", p, re.S)
                    a, b, c = m.groups()
                    head = p[:m.start()]
                    newq = (f"Question:\nOf the following three events, which one took place first? Event A: {a} Event B: {b} "
                            f"Event C: {c} Event B came before Event A, and Event C came before Event B.\n"
                            "Answer with the event label only.")
                    d["prompt"] = head + newq
                n += 1
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(n, "prompts rewritten ->", os.path.join(HERE, "items_para.jsonl"))


if __name__ == "__main__":
    main()
