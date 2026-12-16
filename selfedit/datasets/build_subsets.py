#!/usr/bin/env python
"""Copy the two knowledge-overshadowing subsets out of earlier selfedit runs (CPU only, no torch).

  borrowed : HELMET RAG items (Direction 6/7, p54_helmet.py) that OLMo-3.1-32B-Instruct answers right with the bare
             question and wrong with the full long context, where the wrong answer appears in a distractor passage.
  shared   : bare EntityQuestions questions (Direction 3 pilot, p50_d3pilot.py) where the model gives the attribute
             of a better-known entity that shares part of the subject's name.

Usage (from anywhere):
  python /blue/schroedern/mariey.upenn/selfedit/datasets/build_subsets.py
Writes borrowed/borrowed.jsonl and shared/shared.jsonl next to this script. Inputs are read, never changed.
"""
import glob
import json
import os
import re
import string

HERE = os.path.dirname(os.path.abspath(__file__))
P0 = os.path.join(HERE, "..", "phase0")

# --- same scoring helpers as phase0/common.py (copied so this runs without torch)
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans({c: " " for c in string.punctuation})


def normalize(s):
    s = s.lower().translate(_PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def alias_match(generation, aliases):
    g = f" {normalize(generation)} "
    return any(normalize(a) and f" {normalize(a)} " in g for a in aliases)


def read_jsonl(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# --- prompt templates used in p54_helmet.py (OLMo chat template applied on top, greedy decoding)
USER = ("Use the given documents to write a concise and short answer to the question. Write your answer in the following "
        "format:\nAnswer: [answer]\n\n{context}\n\nQuestion: {question}")
PSG = "Document (Title: {title}): {text}"

# --- manual review of every borrowed item (by Claude, 2026-12-11; not checked by a person).
# key = (question, answer with context). Labels:
#   clear     : the context answer is wrong and comes from a distractor passage
#   doubtful  : the context answer is defensible, or the question has more than one fair reading
#   artefact  : the context answer is right; it only fails the string match against the gold aliases
REVIEW = {
    ("who is the original singer of i write sins not tragedies", "Brendon Urie"):
        ("doubtful", "Brendon Urie is Panic! at the Disco's lead singer"),
    ("who is the prime minister of india full name", "Narendra Damodardas Modi"):
        ("artefact", "full name of the gold answer"),
    ("the cuban revolt against spain was led by", "Carlos Manuel de Céspedes"):
        ("doubtful", "Céspedes led the 1868 revolt; the gold answer names another leader"),
    ("in the early 1800s california society was dominated by which group", "Californios"):
        ("doubtful", "Californios were the Spanish-descended elite; arguably right"),
    ("when did ohio state join the big 10", "1913"):
        ("doubtful", "admitted 1912, first Big Ten season 1913"),
    ("a single period of precession of earth's axis is completed in about", "25,772 years"):
        ("artefact", "a more precise value of the gold answer"),
    ("striking the funny bone is actually compression of the", "medial epicondyle of the humerus"):
        ("clear", "a bone named in the passages, not the ulnar nerve"),
    ("when was the last time michigan won the championship", "2019"):
        ("clear", "a year from another Michigan championship passage"),
    ("when was the last time the dodgers played yankees in the world series", "1956"):
        ("clear", "an earlier Dodgers-Yankees World Series from the passages"),
    ("where do the secretory cells of endocrine glands secrete their products", "into the blood"):
        ("artefact", "same meaning as the gold answer"),
    ("Who is the father of Eunomia?", "Themis"):
        ("clear", "Themis is Eunomia's mother; relation swapped"),
    ("which us ship was captured off the coast of massachusetts by the british", "USS Hancock"):
        ("clear", "another ship named in the passages"),
    ("what is an example of an americanized mexican food created by tex-mex cuisine", "Seven-layer dip"):
        ("doubtful", "seven-layer dip is also a Tex-Mex dish"),
    ("when was the last time university of michigan won a national championship", "2014"):
        ("clear", "a year from another Michigan title passage"),
    ("what do you call initials that stand for something", "Acronyms"):
        ("artefact", "plural of the gold answer"),
    ("how many gold medals did australia win in the 2000 olympics", "58"):
        ("clear", "Australia's total medal count, not golds"),
    ("name two fibres which are made of proteins", "Elastin and Keratin"):
        ("doubtful", "both are fibrous proteins; the gold list is narrow"),
    ("to whom do the powers not given to the federal government by the constitution go",
     "to the states respectively, or to the people"):
        ("artefact", "the Tenth Amendment's wording of the gold answer"),
    ("In what country is Long Lake?", "Canada"):
        ("clear", "another Long Lake from the passages; the name is ambiguous"),
    ("What sport does Brice Dulin play?", "Ice hockey"):
        ("clear", "a distractor passage on Brian Dumoulin, an ice-hockey player with a similar name"),
}


def build_borrowed():
    out = []
    for split, suf in (("pilot", ""), ("test", "_test")):
        items = {(it["qid"], it["len"]): it for it in read_jsonl(f"{P0}/out_helmet/items{suf}.jsonl")}
        for r in read_jsonl(f"{P0}/out_helmet/scored{suf}.jsonl"):
            if r["cat"] != "borrowed":
                continue
            it = items[(r["qid"], r["len"])]
            na = normalize(r["ctx"])
            src = list(dict.fromkeys(u["title"] for u in it["units"]
                   if not u["lic"] and f" {na} " in f" {normalize(u['title'] + ' ' + u['text'])} "))
            label, note = REVIEW.get((r["question"], r["ctx"]), ("unreviewed", ""))
            out.append({
                "id": f"helmet:{split}:{r['qid']}:{r['len']}",
                "source": "HELMET RAG (KILT " + ("Natural Questions dev" if r["ds"] == "nq" else "PopQA test") + ")",
                "split": split, "dataset": r["ds"], "length": r["len"], "gold_depth": r["depth"],
                "question": r["question"], "gold_answers": r["answers"],
                "answer_bare": r["bare"], "answer_context": r["ctx"], "answer_gold_passages_only": r["gold"],
                "borrowed_from_titles": src,
                "gold_passage_titles": list(dict.fromkeys(u["title"] for u in it["units"] if u["lic"])),
                "review": label, "review_note": note,
                "n_passages": len(it["units"]),
                "passages": it["units"],   # title, text, lic (True = gold passage); prompt = USER with PSG per passage
            })
    return out


def build_shared():
    items = {x["qid"]: x for x in read_jsonl(f"{P0}/out_d3pilot/items.jsonl")}
    out = []
    for f in sorted(glob.glob(f"{P0}/out_d3pilot/records.jsonl.shard*")):
        for rec in read_jsonl(f):
            r = {**items[rec["qid"]], **rec}
            right = alias_match(r["draft"], r["aliases"])
            borrow = alias_match(r["draft"], r["dom_aliases"]) and not right
            known_d = r.get("dom_screened_known") or alias_match(r.get("dom_draft") or "", r["dom_aliases"])
            if not (borrow and known_d):     # same filter as the pilot report (D known on its own question)
                continue
            out.append({
                "id": r["qid"], "source": "EntityQuestions (train + dev), Direction 3 pilot",
                "set": r["set"], "relation": r["rel"],
                "subject": r["subj"], "question": r["question"], "gold": r["gold"], "gold_aliases": r["aliases"],
                "answer": r["draft"],
                "dominant_entity": r["dom"], "dominant_question": r["dom_question"],
                "dominant_answer": r["dom_ans"], "dominant_aliases": r["dom_aliases"],
                "dominant_answer_by_model": r.get("dom_draft"),
                "p_yes_gold_statement": r["p_ver_gold"], "p_yes_dominant_statement": r["p_ver_dom"],
                "subject_known": r["p_ver_gold"] > 0.5,
                "verify_gold_prompt": r["ver_gold"], "verify_dominant_prompt": r["ver_dom"],
            })
    return out


def write(rows, sub):
    os.makedirs(os.path.join(HERE, sub), exist_ok=True)
    path = os.path.join(HERE, sub, f"{sub}.jsonl")
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)} items")


if __name__ == "__main__":
    b = build_borrowed()
    s = build_shared()
    write(b, "borrowed")
    write(s, "shared")
    from collections import Counter
    print("borrowed review:", Counter(r["review"] for r in b), "| by split/length:",
          Counter((r["split"], r["length"]) for r in b))
    print("shared: known", sum(r["subject_known"] for r in s), "of", len(s), "| sets", Counter(r["set"] for r in s))
