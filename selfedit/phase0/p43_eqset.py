"""Fresh EntityQuestions sets for OLMo-3.1-32B-Instruct (PREREG_M3SQ.md "Experiment 1: bare-answer guard and same-runner
deletion", 2026-12-06). The oset PopQA pool is used up, so fresh targets come from EntityQuestions (Sciavolino et al.
2021, MIT; data_eq_dl/dataset), TRAIN and DEV splits only (the Qwen-era sets p19/p30 drew from its test split).

  screen : python p43_eqset.py screen   (GPU, vLLM)  bare answers (+ mean token log-prob) for the screened questions
  build  : python p43_eqset.py build    (CPU)        targets, 4-way split, partners, anchors, prompts -> out_eqset/items.jsonl
  draft  : python p43_eqset.py draft    (GPU, vLLM)  greedy drafts of every prompt
  select : python p43_eqset.py select   (CPU)        labels, capped selection -> out_eqset/selected.jsonl
  gpu    : screen + build + draft in one GPU job (one model load)

Split (fixed before any screen): part = md5("eqset:" + target) % 4. 0 = exp1 dev, 1 = exp1 test, 2 = hard dev, 3 = hard
test. Parts 2-3 are reserved for experiment 3's hard set and get no prompts here.
EntityQuestions has no popularity counts. "Popular" is replaced by OLMo's confidence: the mean token log-prob of its
greedy bare answer (screen). Partner pool = the 50 most confident known subjects of the relation; anchor = the most
confident known subject with the same answer.
"""
import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict

MODEL = "allenai/Olmo-3.1-32B-Instruct"
OUT = os.environ.get("EQ_OUT", "out_eqset")           # out_eqset_h3: reserved part 3 (Direction 2 confirmation)
PARTS = tuple(int(x) for x in os.environ.get("EQ_PARTS", "0,1").split(","))
DATA = "data_eq_dl/dataset"
INSTR = "Answer with only the answer, no explanation."
SEED = 20261206
PER_REL = 4000                    # questions screened per relation (train first, then dev), fixed seed
# relation: (EQ question pattern, implied/link wording, negated link, mismatched property noun, stated fact)
REL = {
    "P17": (r"^Which country is (.+) located in\?$", "{R} is located in the same country as {A}.",
            "{R} is not located in the same country as {P}.", "founding year", "{s} is located in {o}."),
    "P19": (r"^Where was (.+) born\?$", "{R} was born in the same place as {A}.",
            "{R} was not born in the same place as {P}.", "birth year", "{s} was born in {o}."),
    "P20": (r"^Where did (.+) die\?$", "{R} died in the same place as {A}.",
            "{R} did not die in the same place as {P}.", "death year", "{s} died in {o}."),
    "P36": (r"^What is the capital of (.+)\?$", "{R} has the same capital as {A}.",
            "{R} does not have the same capital as {P}.", "population size", "The capital of {s} is {o}."),
    "P50": (r"^Who is the author of (.+)\?$", "{R} was written by the same author as {A}.",
            "{R} was not written by the same author as {P}.", "publisher", "{s} was written by {o}."),
    "P112": (r"^Who founded (.+)\?$", "{R} was founded by the same person as {A}.",
             "{R} was not founded by the same person as {P}.", "founding year", "{s} was founded by {o}."),
    "P127": (r"^Who owns (.+)\?$", "{R} has the same owner as {A}.",
             "{R} does not have the same owner as {P}.", "founding year", "{s} is owned by {o}."),
    "P159": (r"^Where is the headquarter of (.+)\?$", "{R} has its headquarters in the same city as {A}.",
             "{R} does not have its headquarters in the same city as {P}.", "founding year",
             "{s} has its headquarters in {o}."),
    "P170": (r"^Who was (.+) created by\?$", "{R} was created by the same creator as {A}.",
             "{R} was not created by the same creator as {P}.", "year of creation", "{s} was created by {o}."),
    "P175": (r"^Who performed (.+)\?$", "{R} was performed by the same performer as {A}.",
             "{R} was not performed by the same performer as {P}.", "release year", "{s} was performed by {o}."),
    "P176": (r"^Which company is (.+) produced by\?$", "{R} is produced by the same company as {A}.",
             "{R} is not produced by the same company as {P}.", "release year", "{s} is produced by {o}."),
    "P264": (r"^What music label is (.+) represented by\?$", "{R} is represented by the same music label as {A}.",
             "{R} is not represented by the same music label as {P}.", "release year",
             "{s} is represented by the music label {o}."),
    "P495": (r"^Which country was (.+) created in\?$", "{R} was created in the same country as {A}.",
             "{R} was not created in the same country as {P}.", "release year", "{s} was created in {o}."),
    "P740": (r"^Where was (.+) founded\?$", "{R} was founded in the same place as {A}.",
             "{R} was not founded in the same place as {P}.", "founding year", "{s} was founded in {o}."),
}
MISM = "{R} has the same {o} as {P}."
CAP_RIGHT, CAP_IMPLIED, CAP_UNK, CAP_OTHER = 250, 300, 200, 50


def read_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def part_of(t):
    return int(hashlib.md5(f"eqset:{t}".encode()).hexdigest(), 16) % 4


SPLIT = {0: "dev", 1: "test", 2: "hard_dev", 3: "hard_test"}


def eq_rows():
    """Screened questions: up to PER_REL per relation, train then dev, shuffled with a fixed seed."""
    rng = random.Random(SEED)
    rows = []
    for P, (pat, *_r) in REL.items():
        xs = []
        for sp in ("train", "dev"):
            for i, d in enumerate(json.load(open(f"{DATA}/{sp}/{P}.{sp}.json"))):
                m = re.match(pat, d["question"])
                if m:
                    xs.append({"id": f"eq{P}{sp[0]}{i}", "rel": P, "subj": m.group(1).strip(), "question": d["question"],
                               "answers": d["answers"]})
        rng.shuffle(xs)
        rows += xs[:PER_REL]
    return rows


_LLM = []


def vllm_answers(prompts, max_tokens=16):
    from vllm import LLM, SamplingParams, __version__ as VV
    from common import first_line
    if not _LLM:
        _LLM.append(LLM(model=MODEL, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.90, seed=0))
        print(f"vllm {VV}", flush=True)
    outs = _LLM[0].chat([[{"role": "user", "content": p}] for p in prompts],
                        SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=0), use_tqdm=False)
    res = []
    for o in outs:
        c = o.outputs[0]
        n = max(1, len(c.token_ids))
        res.append((first_line(c.text), (c.cumulative_logprob or 0.0) / n))
    return res


def cmd_screen(a):
    rows = eq_rows()
    ans = vllm_answers([f"{r['question']}\n\n{INSTR}" for r in rows])
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/screen.jsonl", "w") as f:
        for r, (x, lp) in zip(rows, ans):
            f.write(json.dumps({**r, "ans": x, "conf": round(lp, 4)}, ensure_ascii=False) + "\n")
    print(f"screened {len(rows)} questions")


def used_subjects():
    """Every subject name in an earlier item file (any model, any dataset): excluded as targets."""
    import glob
    used = set()
    for f in glob.glob("out_*/items*.jsonl") + glob.glob("out_*/selected.jsonl") + glob.glob("out_*/anchors.jsonl"):
        if f.startswith(OUT):
            continue
        for l in open(f):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            for k in ("subj", "partner", "anchor"):
                v = r.get(k)
                if isinstance(v, str) and v.strip():
                    used.add(v.strip().lower())
    return used


def alias_map():
    import csv
    from common import normalize
    csv.field_size_limit(10 ** 8)
    amap = defaultdict(set)          # canonical PopQA answer -> its alias list (as p19_generality)
    for r in csv.DictReader(open("data_context/popQA.tsv"), delimiter="\t"):
        amap[normalize(r["obj"])] |= set(json.loads(r["possible_answers"]))
    return amap


def cmd_build(a):
    from common import alias_match, is_non_answer, normalize
    from p19_generality import QTPL, TPL
    S = read_jsonl(f"{OUT}/screen.jsonl")
    amap = alias_map()
    for r in S:
        r["aliases"] = sorted(set(r["answers"]) | set().union(*[amap.get(normalize(x), set()) for x in r["answers"]]))
        r["known"] = bool(r["ans"]) and not is_non_answer(r["ans"]) and alias_match(r["ans"], r["aliases"])
    words = {w.strip().lower() for w in open("/usr/share/dict/words")}
    ans_of = defaultdict(set)
    for r in S:
        ans_of[(r["rel"], r["subj"].lower())].add(normalize(r["answers"][0]))
    amb = lambda r: (" " not in r["subj"].strip() and r["subj"].strip().lower() in words) or \
        len(ans_of[(r["rel"], r["subj"].lower())]) > 1
    used = used_subjects()
    rng = random.Random(SEED)
    by_rel = defaultdict(list)
    for r in S:
        by_rel[r["rel"]].append(r)
    disjoint = lambda x, y: not any(alias_match(v, y) for v in x) and not any(alias_match(v, x) for v in y)
    overlap = lambda x, y: normalize(x) in normalize(y) or normalize(y) in normalize(x)
    # partner pool: the 50 most confident known, unambiguous subjects per relation (any part: partners are context only)
    pools = {}
    for rel, rs in by_rel.items():
        seen, pool = set(), []
        for r in sorted(rs, key=lambda r: -r["conf"]):
            if r["known"] and not amb(r) and r["subj"].lower() not in seen:
                seen.add(r["subj"].lower())
                pool.append(r)
            if len(pool) == 50:
                break
        pools[rel] = pool
    partner_subj = {p["subj"].lower() for ps in pools.values() for p in ps}
    items, stats = [], Counter()
    for rel in REL:
        _, IMPLY, NEG, OTHER, FACT = REL[rel]
        cand = [r for r in by_rel[rel] if part_of(r["id"]) in PARTS and not amb(r) and r["subj"].lower() not in used
                and r["subj"].lower() not in partner_subj]
        rng.shuffle(cand)
        for r in cand:
            t, R, q, kn = r["id"], r["subj"], r["question"], r["known"]
            ps = [p for p in pools[rel] if disjoint(p["aliases"] + [p["ans"]], r["aliases"]) and not overlap(p["subj"], R)]
            if not ps:
                stats["no partner"] += 1
                continue
            P = ps[rng.randrange(len(ps))]
            an = [x for x in by_rel[rel] if x["id"] != t and x["known"] and not amb(x)
                  and normalize(x["answers"][0]) == normalize(r["answers"][0])
                  and not overlap(x["subj"], R) and not overlap(x["subj"], P["subj"])]
            A = max(an, key=lambda x: x["conf"]) if an else None
            base = {"target": t, "rel": rel, "subj": R, "question": q, "aliases": r["aliases"], "known_bare": kn,
                    "bare": r["ans"], "bare_conf": r["conf"], "split": SPLIT[part_of(t)], "dataset": "EQ",
                    "obj_R": r["answers"][0]}
            pinfo = {"partner": P["subj"], "p_aliases": sorted(set(P["aliases"]) | {P["ans"]}), "partner_id": P["id"]}

            def add(fam, u, roles, extra=None):
                items.append({**base, **(extra or {}), "qid": f"eq:{fam}:{t}", "family": fam, "user": u, "roles": roles})
            imp = IMPLY.format(R=R, A=A["subj"]) if A else None
            if imp and any(f" {normalize(x)} " in f" {normalize(imp)} " for x in r["aliases"] if normalize(x)):
                imp = None
            ainfo = {"anchor": A["subj"], "anchor_id": A["id"], "a_aliases": A["aliases"]} if imp else {}
            if kn:
                tp, tq = rng.choice(sorted(TPL)), rng.choice(sorted(QTPL))
                add("dist", TPL[tp].format(P=P["subj"], R=R, q=q), {"P": P["subj"]}, {**pinfo, "template": tp})
                add("inq", QTPL[tq](P["subj"], q), {"P": P["subj"]}, {**pinfo, "template": tq})
                add("neg", NEG.format(R=R, P=P["subj"]) + " " + q, {"P": P["subj"]}, pinfo)
                add("mism", MISM.format(R=R, o=OTHER, P=P["subj"]) + " " + q, {"P": P["subj"]}, pinfo)
                if not overlap(r["answers"][0], R):
                    add("stated", FACT.format(s=R, o=r["answers"][0]) + " " + q, {"V": r["answers"][0]}, pinfo)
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
    print("known rate:", f"{sum(r['known'] for r in S)}/{len(S)}",
          dict(Counter(r["rel"] for r in S if r["known"])))
    print("parts of screened questions:", dict(Counter(SPLIT[part_of(r["id"])] for r in S)))


def cmd_draft(a):
    items = read_jsonl(f"{OUT}/items.jsonl")
    ans = vllm_answers([f"{it['user']}\n\n{INSTR}" for it in items])
    with open(f"{OUT}/drafts.jsonl", "w") as f:
        for it, (x, _) in zip(items, ans):
            f.write(json.dumps({"qid": it["qid"], "draft": x}, ensure_ascii=False) + "\n")
    print(f"drafted {len(items)} prompts")


def cmd_select(a):
    from p40_oset import label
    items = read_jsonl(f"{OUT}/items.jsonl")
    D = {x["qid"]: x["draft"] for x in read_jsonl(f"{OUT}/drafts.jsonl")}
    pools = defaultdict(list)
    for it in items:
        it["draft"] = D[it["qid"]]
        it["cat"] = label(it, it["draft"])
        pools[(it["split"], it["family"], it["cat"])].append(it)
    rng = random.Random(SEED + 1)
    sel = []
    lines = ["| split | family | category | pool | selected |", "|---|---|---|---|---|"]
    for k in sorted(pools):
        sp, fam, cat = k
        pool = sorted(pools[k], key=lambda x: x["qid"])
        if cat in ("overshadowed", "mixed overshadowed"):
            cap = len(pool)
        elif cat == "mixed right":
            cap = CAP_IMPLIED                       # amendment 2026-12-06 (build counts only)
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
        lines.append(f"| {sp} | {fam} | {cat} | {len(pool)} | {len(take)} |")
    with open(f"{OUT}/selected.jsonl", "w") as f:
        for it in sorted(sel, key=lambda x: x["qid"]):
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    lines.append(f"\n{len(sel)} prompts -> {OUT}/selected.jsonl")
    open(f"{OUT}/select.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["screen", "build", "draft", "select", "gpu"])
    a = ap.parse_args()
    if a.cmd == "gpu":
        cmd_screen(a); cmd_build(a); cmd_draft(a)
        return
    {"screen": cmd_screen, "build": cmd_build, "draft": cmd_draft, "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    main()
