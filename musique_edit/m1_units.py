"""Units for PREREG_MUSIQUE.md steps 1-3: a flat partition of every document and the question into clauses/phrases.

Runs in the CPU-only `musique-prep` env (spaCy en_core_web_sm).  python m1_units.py [--ids dev_ids.json]
Writes units_dev.jsonl and units_dev_stats.md.  Concatenating a document's units (title unit excluded) gives its
paragraph text exactly, and the question's units give the question exactly (asserted).
"""
import argparse, collections, json, os

import spacy

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data_dl", "musique_ans_v1.0_dev.jsonl")
PUNCT_AFTER = {",", ";", ":", ")"}
DASHES = {"-", "--", "–", "—"}
CLAUSE_DEPS = {"relcl", "advcl", "ccomp", "acl"}
MAX_WORDS, MIN_WORDS_DOC, MIN_WORDS_Q = 12, 3, 2


def nwords(span_toks):
    return sum(1 for t in span_toks if t.is_alpha or t.like_num or any(ch.isalnum() for ch in t.text))


def segments(doc, bounds):
    b = sorted(x for x in set(bounds) if 0 <= x < len(doc.text))
    if not b or b[0] != 0:
        b = [0] + b
    return list(zip(b, b[1:] + [len(doc.text)]))


def toks_in(doc, s, e):
    return [t for t in doc if s <= t.idx < e]


def merge_short(doc, segs, sent_of, min_words):
    """Merge a segment with < min_words words into its neighbour in the same sentence (previous first, else next)."""
    changed = True
    while changed:
        changed = False
        for i, (s, e) in enumerate(segs):
            if nwords(toks_in(doc, s, e)) >= min_words or len(segs) == 1:
                continue
            if i > 0 and sent_of(segs[i - 1][0]) == sent_of(s):
                segs[i - 1] = (segs[i - 1][0], e); del segs[i]; changed = True; break
            if i + 1 < len(segs) and sent_of(segs[i + 1][0]) == sent_of(s):
                segs[i + 1] = (s, segs[i + 1][1]); del segs[i]; changed = True; break
    return segs


def clause_bounds(doc, s, e):
    out = set()
    for t in toks_in(doc, s, e):
        if t.dep_ in CLAUSE_DEPS or (t.dep_ == "conj" and t.pos_ in {"VERB", "AUX"}):
            le = t.left_edge
            b = le.idx
            if le.i > 0 and doc[le.i - 1].dep_ in {"cc", "mark"}:
                b = doc[le.i - 1].idx
            if s < b < e:
                out.add(b)
    return out


def split_paragraph(nlp, text):
    doc = nlp(text)
    sent_starts = sorted(s.start_char for s in doc.sents)
    sent_of = lambda c: max(i for i, x in enumerate(sent_starts) if x <= c) if c >= sent_starts[0] else 0
    bounds = set(sent_starts)
    for t in doc:
        nxt = doc[t.i + 1].idx if t.i + 1 < len(doc) else None
        if t.text in PUNCT_AFTER and nxt is not None:
            bounds.add(nxt)
        elif t.text == "(":
            bounds.add(t.idx)
        elif t.text in DASHES and t.idx > 0 and text[t.idx - 1].isspace() and nxt is not None:
            bounds.add(nxt)
    segs = segments(doc, bounds)
    out = []
    for s, e in segs:  # long pieces: split again at clause boundaries
        if nwords(toks_in(doc, s, e)) > MAX_WORDS:
            out += segments_within(s, e, clause_bounds(doc, s, e))
        else:
            out.append((s, e))
    return merge_short(doc, out, sent_of, MIN_WORDS_DOC)


def segments_within(s, e, inner):
    b = [s] + sorted(inner)
    return list(zip(b, b[1:] + [e]))


def split_question(nlp, q):
    doc = nlp(q)
    bounds = {0}
    for t in doc:
        nxt = doc[t.i + 1].idx if t.i + 1 < len(doc) else None
        if t.text in PUNCT_AFTER and nxt is not None:
            bounds.add(nxt)
        in_name = t.head.pos_ == "PROPN" and nxt is not None and doc[t.i + 1].text[:1].isupper()
        if t.dep_ == "prep" and t.head.pos_ in {"NOUN", "PROPN", "VERB", "AUX", "ADJ"} and not in_name:
            bounds.add(t.idx)  # no split inside a name ("Directory of Public Worship")
        if t.dep_ in CLAUSE_DEPS:
            bounds.add(t.left_edge.idx)
    for nc in doc.noun_chunks:
        if nc.start > 0 and doc[nc.start - 1].dep_ not in {"prep", "det", "poss", "case"}:
            bounds.add(nc.start_char)
    segs = segments(doc, bounds)
    return merge_short(doc, segs, lambda c: 0, MIN_WORDS_Q)


def main(a):
    nlp = spacy.load("en_core_web_sm")
    want = set(json.load(open(os.path.join(HERE, a.ids))))
    rows = [json.loads(l) for l in open(DATA)]
    rows = [r for r in rows if r["id"] in want]
    out = open(os.path.join(HERE, a.out), "w")
    n_units, words, q_units, long_left = [], [], [], 0
    for r in rows:
        docs = []
        for i, p in enumerate(r["paragraphs"]):
            text = p["paragraph_text"]
            units = [{"uid": f"D{i + 1}.U0", "kind": "title", "text": p["title"]}]
            for k, (s, e) in enumerate(split_paragraph(nlp, text)):
                units.append({"uid": f"D{i + 1}.U{k + 1}", "kind": "text", "text": text[s:e]})
            assert "".join(u["text"] for u in units[1:]) == text, (r["id"], i)
            docs.append({"d": i + 1, "title": p["title"], "is_supporting": p["is_supporting"], "units": units})
            for u in units[1:]:
                w = len(u["text"].split()); words.append(w); long_left += w > 20
        qs = split_question(nlp, r["question"])
        qunits = [{"uid": f"Q.U{k + 1}", "text": r["question"][s:e]} for k, (s, e) in enumerate(qs)]
        assert "".join(u["text"] for u in qunits) == r["question"], r["id"]
        n_units.append(sum(len(d["units"]) - 1 for d in docs)); q_units.append(len(qunits))
        out.write(json.dumps({"id": r["id"], "question": r["question"], "docs": docs, "question_units": qunits}) + "\n")
    out.close()
    w = sorted(words); n = sorted(n_units)
    ex = rows[0]["question"]
    L = [f"# Units for {len(rows)} items (spaCy {spacy.__version__}, en_core_web_sm {nlp.meta['version']})", "",
         f"- Document units per item (titles excluded): min {n[0]}, median {n[len(n) // 2]}, max {n[-1]}.",
         f"- Words per unit: median {w[len(w) // 2]}, p90 {w[int(.9 * len(w))]}, max {w[-1]}; units over 20 words: "
         f"{long_left} ({long_left / len(w):.1%}).",
         f"- Question units per item: {dict(sorted(collections.Counter(q_units).items()))}.", "", "Examples:", ""]
    for line in open(os.path.join(HERE, a.out)).readlines()[:8]:
        it = json.loads(line)
        L.append("- Q: " + " | ".join(u["text"].strip() for u in it["question_units"]))
    it = json.loads(open(os.path.join(HERE, a.out)).readline())
    L += ["", "First document of the first item:", ""] + [f"- `{u['uid']}` {u['text'].strip()}" for u in it["docs"][0]["units"]]
    open(os.path.join(HERE, a.out.replace(".jsonl", "_stats.md")), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="dev_ids.json")
    ap.add_argument("--out", default="units_dev.jsonl")
    main(ap.parse_args())
