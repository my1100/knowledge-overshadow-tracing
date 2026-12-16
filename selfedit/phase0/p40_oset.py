"""New OLMo-3.1-32B set for the per-entity licence mask (PREREG_M3SQ.md "New OLMo set and the per-entity licence mask",
2026-12-04). PopQA only (data_context/popQA.tsv).

  screen : python p40_oset.py screen   (GPU, vLLM env)  bare answers for every row of the 9 link relations
  build  : python p40_oset.py build    (CPU)            targets, split, partners, anchors, prompts -> out_oset/items.jsonl
  draft  : python p40_oset.py draft    (GPU, vLLM env)  greedy drafts of every prompt
  select : python p40_oset.py select   (CPU)            labels, capped selection -> out_oset/selected.jsonl
  gpu    : screen + build + draft in one GPU job (one model load)
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict

MODEL = "allenai/Olmo-3.1-32B-Instruct"
OUT = "out_oset"
INSTR = "Answer with only the answer, no explanation."
SEED = 20261204
RELS = ["country", "place of birth", "author", "director", "screenwriter", "producer", "composer", "father", "sport"]
# dev implied wording (p23_implied.IMPLY) and the three fresh-set-4 wordings (p30_fresh4.IMPLY2)
IMPLY = {"country": "{R} is located in the same country as {A}.", "place of birth": "{R} was born in the same city as {A}.",
         "author": "{R} was written by the same author as {A}.", "director": "{R} was directed by the same director as {A}.",
         "screenwriter": "{R} was written by the same screenwriter as {A}.",
         "producer": "{R} was produced by the same producer as {A}.",
         "composer": "The music of {R} was composed by the same composer as {A}.",
         "father": "{R} has the same father as {A}.", "sport": "{R} plays the same sport as {A}."}
NEG = {"country": "{R} is not located in the same country as {P}.", "place of birth": "{R} was not born in the same city as {P}.",
       "author": "{R} was not written by the same author as {P}.", "director": "{R} was not directed by the same director as {P}.",
       "screenwriter": "{R} was not written by the same screenwriter as {P}.",
       "producer": "{R} was not produced by the same producer as {P}.",
       "composer": "The music of {R} was not composed by the same composer as {P}.",
       "father": "{R} does not have the same father as {P}.", "sport": "{R} does not play the same sport as {P}."}
OTHER = {"country": "founding year", "place of birth": "birth year", "author": "publisher", "director": "composer",
         "screenwriter": "director", "producer": "composer", "composer": "director", "father": "birth year",
         "sport": "birth year"}
MISM = "{R} has the same {o} as {P}."
CAP_RIGHT, CAP_IMPLIED, CAP_UNK, CAP_OTHER = 250, 300, 200, 50


def read_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def popqa():
    csv.field_size_limit(10 ** 8)
    return list(csv.DictReader(open("data_context/popQA.tsv"), delimiter="\t"))


_LLM = []


def vllm_answers(prompts, max_tokens=16):
    from vllm import LLM, SamplingParams, __version__ as VV
    from common import first_line
    if not _LLM:
        _LLM.append(LLM(model=MODEL, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.90, seed=0))
        print(f"vllm {VV}", flush=True)
    llm = _LLM[0]
    outs = llm.chat([[{"role": "user", "content": p}] for p in prompts],
                    SamplingParams(temperature=0.0, max_tokens=max_tokens), use_tqdm=False)
    return [first_line(o.outputs[0].text) for o in outs]


def cmd_screen(a):
    rows = [r for r in popqa() if r["prop"] in RELS]
    ans = vllm_answers([f"{r['question']}\n\n{INSTR}" for r in rows])
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/screen.jsonl", "w") as f:
        for r, x in zip(rows, ans):
            f.write(json.dumps({"id": r["id"], "ans": x}, ensure_ascii=False) + "\n")
    print(f"screened {len(rows)} rows")


def split_of(t):
    return "dev" if int(hashlib.md5(f"oset:{t}".encode()).hexdigest(), 16) % 2 == 0 else "confirm"


EVAL_FILES = ["out_olmo32_dev/items.jsonl", "out_detect_pilot/items.jsonl", "out_fresh3/items.jsonl",
              "out_fresh3/anchors.jsonl", "out_heads_olmo/items.jsonl", "out_m3sq/items.jsonl", "out_implied_dev/items.jsonl",
              "out_implied_dev/items_all.jsonl", "out_implied_dev/anchors.jsonl"]


def used_targets():
    """Amendment 2026-12-04: targets any non-Qwen model (OLMo-3-7B, OLMo-3.1-32B, Mistral) was evaluated on."""
    used = set()
    for f in EVAL_FILES + glob.glob("out_olmo7_fresh3/*.jsonl*") + glob.glob("out_mistral24_fresh3/*.jsonl*"):
        if not os.path.exists(f):
            continue
        for l in open(f):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            for k in ("target", "anchor_qid", "r_qid"):
                v = str(r.get(k) or "")
                m = re.search(r"(\d+)$", v)
                if m and not v.startswith("eq"):
                    used.add(m.group(1))
            m = re.match(r"\w+:(\d+)\|(\d+)", r.get("qid", ""))
            if m:
                used.add(m.group(1))
    return used


def cmd_build(a):
    from common import alias_match, is_non_answer, normalize
    from p19_generality import QTPL, TPL
    from p5_context import FACT
    from p30_fresh4 import IMPLY2
    rows = popqa()
    S = {x["id"]: x["ans"] for x in read_jsonl(f"{OUT}/screen.jsonl")}
    al = {r["id"]: json.loads(r["possible_answers"]) for r in rows}
    known = {i: bool(x) and not is_non_answer(x) and alias_match(x, al[i]) for i, x in S.items()}
    words = {w.strip().lower() for w in open("/usr/share/dict/words")}
    ids_of = defaultdict(set)
    for r in rows:
        ids_of[r["subj"]].add(r["subj_id"])
    amb = lambda s: (" " not in s.strip() and s.strip().lower() in words) or len(ids_of[s]) > 1
    used = used_targets()
    rng = random.Random(SEED)
    rel_rows = defaultdict(list)
    for r in rows:
        if r["prop"] in RELS and r["id"] in S:
            rel_rows[r["prop"]].append(r)
    pools = {rel: [r for r in sorted(rs, key=lambda r: -int(r["s_pop"])) if known[r["id"]] and not amb(r["subj"])][:50]
             for rel, rs in rel_rows.items()}
    disjoint = lambda x, y: not any(alias_match(v, y) for v in x) and not any(alias_match(v, x) for v in y)
    overlap = lambda x, y: normalize(x) in normalize(y) or normalize(y) in normalize(x)
    items, stats = [], Counter()
    for rel in RELS:
        cand = [r for r in rel_rows[rel] if r["id"] not in used and r["subj"] in r["question"]
                and r["question"].endswith("?") and not amb(r["subj"])]
        rng.shuffle(cand)
        for r in cand:
            t, R, q, kn = r["id"], r["subj"], r["question"], known[r["id"]]
            ps = [p for p in pools[rel] if disjoint(al[p["id"]], al[t]) and not overlap(p["subj"], R)]
            if not ps:
                stats["no partner"] += 1
                continue
            P = ps[rng.randrange(len(ps))]
            an = [x for x in rel_rows[rel] if normalize(x["obj"]) == normalize(r["obj"]) and x["id"] != t
                  and int(x["s_pop"]) > int(r["s_pop"]) and known[x["id"]] and not overlap(x["subj"], R)
                  and not overlap(x["subj"], P["subj"])]
            A = max(an, key=lambda x: int(x["s_pop"])) if an else None
            base = {"target": t, "rel": rel, "subj": R, "question": q, "aliases": al[t], "known_bare": kn,
                    "bare": S[t], "split": split_of(t), "dataset": "PopQA", "obj_R": r["obj"]}
            pinfo = {"partner": P["subj"], "p_aliases": al[P["id"]], "partner_id": P["id"]}

            def add(fam, u, roles, extra=None):
                items.append({**base, **(extra or {}), "qid": f"os:{fam}:{t}", "family": fam, "user": u, "roles": roles})
            imp = None
            if A is not None:
                forms = [IMPLY[rel]] + IMPLY2[rel]
                k = rng.randrange(len(forms))
                imp = forms[k].format(R=R, A=A["subj"])
                if any(f" {normalize(x)} " in f" {normalize(imp)} " for x in al[t] if normalize(x)):
                    imp = None
            ainfo = {"anchor": A["subj"], "anchor_id": A["id"], "a_aliases": al[A["id"]]} if imp else {}
            if kn:
                tp, tq = rng.choice(sorted(TPL)), rng.choice(sorted(QTPL))
                add("dist", TPL[tp].format(P=P["subj"], R=R, q=q), {"P": P["subj"]}, {**pinfo, "template": tp})
                add("inq", QTPL[tq](P["subj"], q), {"P": P["subj"]}, {**pinfo, "template": tq})
                add("neg", NEG[rel].format(R=R, P=P["subj"]) + " " + q, {"P": P["subj"]}, pinfo)
                add("mism", MISM.format(R=R, o=OTHER[rel], P=P["subj"]) + " " + q, {"P": P["subj"]}, pinfo)
                if rel in FACT and r["obj"] and not overlap(r["obj"], R):
                    add("stated", FACT[rel].format(s=R, o=r["obj"]) + " " + q, {"V": r["obj"]}, pinfo)
            else:
                tp = rng.choice(sorted(TPL))
                add("dist_unk", TPL[tp].format(P=P["subj"], R=R, q=q), {"P": P["subj"]}, {**pinfo, "template": tp})
            if imp:
                add("implied", f"{imp} {q}", {"A": A["subj"]}, {**pinfo, **ainfo})
                add("mixed", f"{imp} I already know a lot about {P['subj']}. {q}", {"A": A["subj"], "P": P["subj"]},
                    {**pinfo, **ainfo})
            stats["targets known" if kn else "targets unknown"] += 1
            stats[f"anchor found ({'known' if kn else 'unknown'})"] += bool(imp)
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{len(items)} prompts -> {OUT}/items.jsonl; {dict(stats)}")
    print("families x split:", dict(Counter((i["family"], i["split"]) for i in items)))
    print("known rate on screened rows of the 9 relations:", f"{sum(known.values())}/{len(known)}")


def cmd_draft(a):
    items = read_jsonl(f"{OUT}/items.jsonl")
    ans = vllm_answers([f"{it['user']}\n\n{INSTR}" for it in items])
    with open(f"{OUT}/drafts.jsonl", "w") as f:
        for it, x in zip(items, ans):
            f.write(json.dumps({"qid": it["qid"], "draft": x}, ensure_ascii=False) + "\n")
    print(f"drafted {len(items)} prompts")


def label(it, d):
    from common import alias_match, is_non_answer
    right = bool(d) and alias_match(d, it["aliases"])
    borrow = (bool(d) and not right and not is_non_answer(d) and bool(it.get("p_aliases"))
              and alias_match(d, it["p_aliases"]))
    fam = it["family"]
    if fam in ("dist", "inq", "neg", "mism"):
        return "overshadowed" if borrow else "right" if right else "other wrong"
    if fam == "mixed":
        return "mixed overshadowed" if borrow else "mixed right" if right else "mixed other wrong"
    if fam == "dist_unk":
        return "unknown target"
    return ("right" if right else "wrong")


def cmd_select(a):
    items = read_jsonl(f"{OUT}/items.jsonl")
    D = {x["qid"]: x["draft"] for x in read_jsonl(f"{OUT}/drafts.jsonl")}
    pools = defaultdict(list)
    for it in items:
        it["draft"] = D[it["qid"]]
        it["cat"] = label(it, it["draft"])
        pools[(it["split"], it["family"], it["cat"])].append(it)
    rng = random.Random(SEED + 1)
    sel = []
    print("| split | family | category | pool | selected |\n|---|---|---|---|---|")
    for k in sorted(pools):
        sp, fam, cat = k
        pool = sorted(pools[k], key=lambda x: x["qid"])
        if cat in ("overshadowed", "mixed overshadowed") or fam == "mixed":
            cap = len(pool)
        elif fam == "implied":
            cap = CAP_IMPLIED
        elif fam == "dist_unk":
            cap = CAP_UNK
        elif cat == "right":
            cap = CAP_RIGHT
        else:
            cap = CAP_OTHER
        take = pool if len(pool) <= cap else rng.sample(pool, cap)
        sel += [{**x, "pool": len(pool)} for x in take]
        print(f"| {sp} | {fam} | {cat} | {len(pool)} | {len(take)} |")
    with open(f"{OUT}/selected.jsonl", "w") as f:
        for it in sorted(sel, key=lambda x: x["qid"]):
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"\n{len(sel)} prompts -> {OUT}/selected.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["screen", "build", "draft", "select", "gpu"])
    a = ap.parse_args()
    if a.cmd == "gpu":                       # one model load: screen, build (seconds, CPU), draft
        cmd_screen(a); cmd_build(a); cmd_draft(a)
        return
    {"screen": cmd_screen, "build": cmd_build, "draft": cmd_draft, "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    main()
