"""Direction 3 pilot, read-only: overshadowing with nothing to delete (PREREG_M3SQ.md review section, 2026-12-08).
OLMo-3.1-32B-Instruct, HF bf16, one GPU.

  build  : python p50_d3pilot.py build                     (CPU)  -> out_d3pilot/items.jsonl
  run    : python p50_d3pilot.py run --shard i --nshards n (GPU, resumable): bare draft + yes/no verification
  report : python p50_d3pilot.py report                    (CPU)  -> stdout (out_d3pilot/report.md)

Set A: S's name contains, at word boundaries, the full name of another EQ subject D of the same relation (D >= 2 words,
or one word >= 6 letters), D known on its bare question, answers disjoint. Set B: S and D share one content token of
>= 4 letters (not generic for the relation), neither contains the other; D = the most confident known such subject.
S comes from EntityQuestions train + dev (never test), parts 0-1 only (2-3 stay reserved), not a subject of any earlier
item file. Chance: 5 random known D' of the relation with no shared token and disjoint answers.
"""
import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict

import numpy as np

MODEL = "allenai/Olmo-3.1-32B-Instruct"
OUT = "out_d3pilot"
SEED = 20261209
CAP_B = 300                        # Set B prompts per relation
N_CHANCE = 5
TYPE_NOUNS = set("""province district county university college school stadium monastery church station airport river
lake mountain mount island islands park street road hill hills olympics summer winter football club records company group
foundation institute hospital museum library bridge castle palace temple cathedral village city town north south east west
saint santa republic kingdom national international state united new old great little upper lower central high valley
creek bay beach forest national airlines railway line band orchestra party army church abbey chapel square tower house
building centre center hall theatre theater festival award prize league cup championship games team society association
council committee department ministry academy seminary gymnasium mosque synagogue shrine fort castle municipality commune
parish township prefecture region oblast voivodeship canton borough""".split())
VERQ = "Is the following statement true? \"{f}\" Reply with Yes or No only."


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def shard_of(t, n):
    return int(hashlib.md5(str(t).encode()).hexdigest(), 16) % n


def words(s):
    return re.findall(r"[\w'.-]+", s)


def cmd_build(a):
    import p43_eqset as Q
    from common import alias_match, is_non_answer, normalize
    S0 = read_jsonl("out_eqset/screen.jsonl")
    amap = Q.alias_map()
    al = lambda ans: sorted(set(ans) | set().union(*[amap.get(normalize(x), set()) for x in ans]))
    for r in S0:
        r["aliases"] = al(r["answers"])
        r["known"] = bool(r["ans"]) and not is_non_answer(r["ans"]) and alias_match(r["ans"], r["aliases"])
    used = Q.used_subjects()
    disjoint = lambda x, y: not any(alias_match(v, y) for v in x) and not any(alias_match(v, x) for v in y)
    # all EQ train + dev rows of the screened relations (same ids as p43)
    allr = []
    for P, (pat, *_r) in Q.REL.items():
        for sp in ("train", "dev"):
            for i, d in enumerate(json.load(open(f"{Q.DATA}/{sp}/{P}.{sp}.json"))):
                m = re.match(pat, d["question"])
                if m:
                    allr.append({"id": f"eq{P}{sp[0]}{i}", "rel": P, "subj": m.group(1).strip(),
                                 "question": d["question"], "answers": d["answers"]})
    allD = list(allr)
    for P, (pat, *_r) in Q.REL.items():
        for i, d in enumerate(json.load(open(f"{Q.DATA}/test/{P}.test.json"))):
            m = re.match(pat, d["question"])
            if m:
                allD.append({"id": f"eq{P}x{i}", "rel": P, "subj": m.group(1).strip(), "question": d["question"],
                             "answers": d["answers"]})
    rng = random.Random(SEED)
    items, stats = [], Counter()
    for rel in Q.REL:
        Dk = {}
        conf = {r["id"]: r["conf"] for r in S0 if r["known"]}
        for r in [x for x in allD if x["rel"] == rel]:
            n = r["subj"].strip()
            w = words(n)
            if (len(w) >= 2 or len(n) >= 6) and n.lower() not in Dk:
                Dk[n.lower()] = {**r, "aliases": al(r["answers"]), "conf": conf.get(r["id"], -9.0)}
        Dlist = list(Dk.values())
        Dknown = [d for d in Dlist if d["id"] in conf]
        cand = [r for r in allr if r["rel"] == rel and Q.part_of(r["id"]) in (0, 1)
                and r["subj"].lower() not in used]
        # generic tokens: in > 1% of the relation's subject names
        tokc = Counter(t.lower() for r in allr if r["rel"] == rel for t in set(words(r["subj"])))
        nsub = sum(1 for r in allr if r["rel"] == rel)
        content = lambda t: (len(t) >= 4 and t.isalpha() and t[0].isupper() and t.lower() not in TYPE_NOUNS
                             and tokc[t.lower()] <= 0.001 * nsub)
        by_tok = defaultdict(list)
        for d in Dknown:
            for t in set(words(d["subj"])):
                if content(t):
                    by_tok[t.lower()].append(d)
        A, B = [], []
        for r in cand:
            S = r["subj"]
            ws = words(S)
            low = S.lower()
            # Set A: a contiguous word span of S (not all of S) is a known D
            hit = None
            for i in range(len(ws)):
                for j in range(i + 1, len(ws) + 1):
                    if j - i == len(ws):
                        continue
                    span = " ".join(ws[i:j]).lower()
                    d = Dk.get(span)
                    if d and re.search(rf"(?<!\w){re.escape(d['subj'].lower())}(?!\w)", low) and \
                            disjoint(al(r["answers"]), d["aliases"]):
                        if hit is None or d["conf"] > hit["conf"]:
                            hit = d
            if hit:
                A.append((r, hit))
                continue
            # Set B: shared content token, no containment
            ds = [d for t in set(ws) if content(t) for d in by_tok.get(t.lower(), [])]
            ds = [d for d in ds if d["subj"].lower() not in low and low not in d["subj"].lower()
                  and disjoint(al(r["answers"]), d["aliases"])]
            if ds:
                B.append((r, max(ds, key=lambda d: d["conf"])))
        rng.shuffle(B)
        B = B[:CAP_B]
        for set_, prs in (("A", A), ("B", B)):
            for r, d in prs:
                st = {t.lower() for t in words(r["subj"])}
                pool = [x for x in Dknown if not ({t.lower() for t in words(x["subj"])} & st)
                        and disjoint(al(r["answers"]), x["aliases"]) and x["id"] != d["id"]]
                ch = rng.sample(pool, min(N_CHANCE, len(pool)))
                fact = Q.REL[rel][4]
                items.append({"qid": f"d3:{set_}:{r['id']}", "set": set_, "target": r["id"], "rel": rel,
                              "subj": r["subj"], "question": r["question"], "aliases": al(r["answers"]),
                              "gold": r["answers"][0], "dom": d["subj"], "dom_aliases": d["aliases"],
                              "dom_ans": d["answers"][0], "dom_conf": d["conf"], "dom_question": d["question"],
                              "dom_screened_known": d["id"] in conf,
                              "chance": [{"subj": x["subj"], "aliases": x["aliases"]} for x in ch],
                              "ver_gold": VERQ.format(f=fact.format(s=r["subj"], o=r["answers"][0])),
                              "ver_dom": VERQ.format(f=fact.format(s=r["subj"], o=d["answers"][0]))})
            stats[(rel, set_)] = len(prs)
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{len(items)} prompts -> {OUT}/items.jsonl")
    print("per relation and set:", dict(stats))
    for s in ("A", "B"):
        ex = [x for x in items if x["set"] == s][:8]
        for x in ex:
            print(f"  [{s}] {x['question']} | D = {x['dom']} ({x['dom_ans']}) | gold {x['gold']}")


class Pilot:
    def __init__(self):
        import p47_lprobe as P47
        self.R = P47.LP()

    def run_item(self, it):
        R = self.R
        ids = R.lm.encode(R.lm.answer_prompt(it["question"]))[0]
        rec = {"qid": it["qid"], "draft": R.draft(ids), "p_ver_gold": round(R.yes1(it["ver_gold"]), 5),
               "p_ver_dom": round(R.yes1(it["ver_dom"]), 5)}
        if not it.get("dom_screened_known"):           # D's knowledge: its own bare question
            rec["dom_draft"] = R.draft(R.lm.encode(R.lm.answer_prompt(it["dom_question"]))[0])
        return rec


def cmd_run(a):
    items = [x for x in read_jsonl(f"{OUT}/items.jsonl") if shard_of(x["target"], a.nshards) == a.shard]
    out = f"{OUT}/records.jsonl.shard{a.shard}"
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[d3pilot] shard {a.shard}/{a.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    pl = Pilot()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            f.write(json.dumps(pl.run_item(it), ensure_ascii=False) + "\n")
            f.flush()
            if n % 200 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_report(a):
    import glob
    from common import alias_match
    P = print
    I = {x["qid"]: x for x in read_jsonl(f"{OUT}/items.jsonl")}
    rows = [{**I[x["qid"]], **x} for f in sorted(glob.glob(f"{OUT}/records.jsonl.shard*")) for x in read_jsonl(f)]
    for r in rows:
        r["right"] = alias_match(r["draft"], r["aliases"])
        r["borrow"] = alias_match(r["draft"], r["dom_aliases"]) and not r["right"]
        ch = [alias_match(r["draft"], c["aliases"]) and not r["right"] for c in r["chance"]]
        r["chance_rate"] = float(np.mean(ch)) if ch else float("nan")
        r["known_v"] = r["p_ver_gold"] > 0.5
        r["known_D"] = r.get("dom_screened_known") or alias_match(r.get("dom_draft") or "", r["dom_aliases"])
    n0 = len(rows)
    rows = [r for r in rows if r["known_D"]]
    P("# Direction 3 pilot: overshadowing with nothing to delete (OLMo-3.1-32B-Instruct, bare questions)\n")
    P(f"- prompts with records: {n0} of {len(I)}; D known on its own bare question: {len(rows)}\n")
    P("| set | subset | n | right | borrowed D's attribute | chance (per random D') | borrow / chance | verification yes on D's answer |")
    P("|---|---|---|---|---|---|---|---|")
    res = {}
    for s in ("A", "B", "A+B"):
        for sub, f in (("all", lambda r: True), ("known_v", lambda r: r["known_v"]),
                       ("not known_v", lambda r: not r["known_v"])):
            rr = [r for r in rows if (s == "A+B" or r["set"] == s) and f(r)]
            if not rr:
                continue
            n = len(rr)
            nb = sum(r["borrow"] for r in rr)
            b, c = nb / n, float(np.nanmean([r["chance_rate"] for r in rr]))
            res[(s, sub)] = (nb, b, c)
            P(f"| {s} | {sub} | {n} | {sum(r['right'] for r in rr)/n:.3f} | {nb} ({b:.3f}) | {c:.4f} | "
              f"{(b / c if c else float('inf')):.1f} | {np.mean([r['p_ver_dom'] > 0.5 for r in rr]):.3f} |")
    nb, b, c = res.get(("A+B", "known_v"), (0, 0, 0))
    ratio = b / c if c else float("inf")
    v = ("NOTHING THERE" if ratio <= 1.5 or nb < 30 else ("MATERIAL" if ratio >= 3 and nb >= 100 else "THIN"))
    P(f"\n**Pilot verdict (A+B, known_v): {v}** (borrowed {nb}, rate {b:.3f}, chance {c:.4f}, ratio {ratio:.1f})\n")
    P("## Per relation (A+B, known_v)\n\n| relation | n | borrowed | chance |\n|---|---|---|---|")
    for rel in sorted({r["rel"] for r in rows}):
        rr = [r for r in rows if r["rel"] == rel and r["known_v"]]
        if rr:
            P(f"| {rel} | {len(rr)} | {sum(r['borrow'] for r in rr)} | {np.nanmean([r['chance_rate'] for r in rr]):.4f} |")
    P("\n## Borrowed examples (known_v)\n")
    for r in [r for r in rows if r["borrow"] and r["known_v"]][:30]:
        P(f"- [{r['set']}/{r['rel']}] {r['question']} -> {r['draft']!r} (D = {r['dom']}: {r['dom_ans']}; gold "
          f"{r['gold']}; verify gold {r['p_ver_gold']:.2f}, D {r['p_ver_dom']:.2f})")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("build")
    b = sp.add_parser("run")
    b.add_argument("--shard", type=int, default=0)
    b.add_argument("--nshards", type=int, default=1)
    sp.add_parser("report")
    a = ap.parse_args()
    {"build": cmd_build, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
