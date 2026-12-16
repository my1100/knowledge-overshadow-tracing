"""Exploratory (not pre-registered, 2026-12-12): is the MuSiQue dev set (281 items, gpt-oss-120b step-0 answers) usable as a
knowledge-overshadowing dev set? CPU only, stored files only: data_dl dev file, dev_ids.json, out_m0/gen.jsonl, and the
test-pool baseline for scale. Writes out_m0/ko_suitability.md. Run from musique_edit/: python ko_suitability.py
"""
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m0_baseline as m0   # noqa: E402

STOP = set("the of in and a an to for on at by is was were from with as that which who whom what when where how did does "
           "do its it his her their this these those or be been are has have had".split())


def load(ids_file, gen_file):
    ids = json.load(open(os.path.join(HERE, ids_file)))
    data = {}
    for l in open(os.path.join(HERE, "data_dl", "musique_ans_v1.0_dev.jsonl")):
        r = json.loads(l)
        data[r["id"]] = r
    gen = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(HERE, gen_file))}
    return [(data[i], gen[i]) for i in ids if i in gen]


def golds(d):
    return [d["answer"]] + list(d.get("answer_aliases") or [])


def content(s):
    return {w for w in m0.norm(s).split() if w not in STOP and len(w) > 2}


def analyse(d, g):
    pred = g["final"] or ""
    G = golds(d)
    right = m0.correct(pred, G)[0]
    p = m0.norm(pred)
    paras = d["paragraphs"]
    hit = [(x["idx"], x["is_supporting"]) for x in paras if p and f" {p} " in f" {m0.norm(x['title'] + ' ' + x['paragraph_text'])} "]
    in_q = bool(p) and f" {p} " in f" {m0.norm(d['question'])} "
    if right:
        cat = "right"
    elif not p:
        cat = "other-wrong"
    elif in_q or any(s for _, s in hit):
        cat = "relevant-source"
    elif hit:
        cat = "distractor-source"
    else:
        cat = "other-wrong"
    hops = [h["answer"] for h in d["question_decomposition"]]
    bridge = any(m0.correct(pred, [a])[0] for a in hops[:-1])
    f1 = max(m0.f1(pred, x) for x in G)
    near = f1 >= 0.5 or bool(content(pred) & set().union(*[content(x) for x in G]))
    # the distractor paragraph(s) holding the wrong answer: do they name an entity of the question or of a hop?
    anchors = content(d["question"]) | set().union(*[content(a) for a in hops[:-1]])
    sim = [x for x in paras if not x["is_supporting"] and (x["idx"], False) in hit and content(x["title"]) & anchors]
    an = (g.get("analysis") or "")
    hedged = bool(re.search(r"not (mentioned|given|provided|stated|in the doc)|no (information|mention)|likely|probably|"
                            r"assume|guess|i (think|believe|recall)|known that|from (general|my) knowledge", an, re.I))
    return {"id": d["id"], "hop": g["hop"], "q": d["question"], "gold": d["answer"], "pred": pred, "cat": cat,
            "bridge": bridge, "near": near, "f1": f1, "n_dist_hits": sum(1 for _, s in hit if not s),
            "similar_entity_distractor": bool(sim), "sim_titles": [x["title"] for x in sim], "hedged": hedged}


def main():
    rows = [analyse(d, g) for d, g in load("dev_ids.json", "out_m0/gen.jsonl")]
    L = []
    P = L.append
    P("# MuSiQue dev as a knowledge-overshadowing dev set (gpt-oss-120b, step-0 answers; exploratory, 2026-12-12)\n")
    P("Stored answers only, no model calls. Script: `ko_suitability.py`.\n")
    c = collections.Counter(r["cat"] for r in rows)
    P(f"Items {len(rows)}: " + ", ".join(f"{k} {c[k]}" for k in ("right", "distractor-source", "relevant-source", "other-wrong")) + ".\n")
    W = [r for r in rows if r["cat"] != "right"]
    P("## Wrong answers by type and by what the stored data say about the cause\n")
    P("| type | n | near miss of gold (F1 >= 0.5 or shared content word) | answer = an earlier hop's answer | "
      "distractor names a question / hop entity | reasoning hedges or says not in documents |")
    P("|---|---|---|---|---|---|")
    for k in ("distractor-source", "relevant-source", "other-wrong"):
        s = [r for r in W if r["cat"] == k]
        P(f"| {k} | {len(s)} | {sum(r['near'] for r in s)} | {sum(r['bridge'] for r in s)} | "
          f"{sum(r['similar_entity_distractor'] for r in s) if k == 'distractor-source' else '-'} | {sum(r['hedged'] for r in s)} |")
    P("")
    D = [r for r in W if r["cat"] == "distractor-source"]
    cand = [r for r in D if not r["near"]]
    P(f"distractor-source and not a near miss: **{len(cand)}** "
      f"({sum(r['similar_entity_distractor'] for r in cand)} with a distractor about a question / hop entity).\n")
    P("| hop | question | gold | answer | distractors holding it | similar-entity distractor | near miss |")
    P("|---|---|---|---|---|---|---|")
    for r in sorted(D, key=lambda r: (r["near"], r["hop"])):
        P(f"| {r['hop']} | {r['q'][:80]} | {r['gold'][:28]} | {r['pred'][:28]} | {r['n_dist_hits']} | "
          f"{'; '.join(r['sim_titles'])[:40] or '-'} | {'yes' if r['near'] else 'no'} |")
    P("\n### other-wrong, by hop (answer in no paragraph)\n")
    O = [r for r in W if r["cat"] == "other-wrong"]
    P(f"{len(O)} items; near misses {sum(r['near'] for r in O)}; empty answers {sum(not r['pred'] for r in O)}; "
      f"reasoning hedges {sum(r['hedged'] for r in O)}.\n")
    # scale: test pool baseline
    tp = load("test941_ids.json", "out_m0_test/gen.jsonl") if os.path.exists(os.path.join(HERE, "test941_ids.json")) else []
    if tp:
        tr = [analyse(d, g) for d, g in tp]
        tc = collections.Counter(r["cat"] for r in tr)
        td = [r for r in tr if r["cat"] == "distractor-source"]
        P(f"\n## Scale: the 941-item test pool (baseline run, never edited)\n")
        P(f"{len(tr)} items: " + ", ".join(f"{k} {tc[k]}" for k in ("right", "distractor-source", "relevant-source", "other-wrong"))
          + f". distractor-source and not a near miss: {sum(not r['near'] for r in td)} "
          f"({sum((not r['near']) and r['similar_entity_distractor'] for r in td)} with a similar-entity distractor).")
    txt = "\n".join(L)
    open(os.path.join(HERE, "out_m0", "ko_suitability.md"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
