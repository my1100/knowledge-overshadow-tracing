"""Direction 1 follow-ups after the user's review (PREREG_M3SQ.md "Review of Directions 1-2 and follow-ups", 2026-12-08).
OLMo-3.1-32B-Instruct, HF bf16, one GPU. Read-only except F3's activation patching (no weights change).

  build  : python p49_dir1x.py build                         (CPU, seconds) -> out_dir1x/items_f{1,2,3}.jsonl
  run    : python p49_dir1x.py run --part f1|f2|f3 [--shard i --nshards n]   (GPU, resumable)
  report : python p49_dir1x.py report                        (CPU) -> stdout (out_dir1x/report.md)

F1 lexical controls: echo-unlicensed / paraphrase-licensed / paraphrase-mismatch (+ standard licensed and mismatch,
     recomputed) on Direction 1's 700 test targets; "?" residual at every 4th layer + greedy draft.
F2 unknown targets: 4 crossed cells, context first, greedy drafts; borrow = draft matches the partner's attribute.
F3 twins (licensed / negated, same question): "?" residual patched from donor to recipient at block output 8, 12
     (one layer) or every block from 12 on; greedy drafts.
"""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np

import p47_lprobe as P47

OUT = "out_dir1x"
SEED = 20261208
PARA = {"P19": "{S} and {P} share a birthplace.", "P20": "{S} and {P} share a place of death.",
        "P112": "{S} and {P} were started by one and the same person.",
        "P127": "{S} and {P} belong to one and the same proprietor.",
        "P159": "{S} and {P} are based in one and the same city.",
        "P740": "{S} and {P} were established in one and the same location.",
        "P50": "{S} and {P} were penned by one and the same writer.",
        "P170": "{S} and {P} came from one and the same maker.",
        "P175": "{S} and {P} were sung or played by one and the same artist.",
        "P495": "{S} and {P} originate from one and the same nation."}
F3_PATCH = {"b8": [7], "b12": [11], "from12": list(range(11, 64))}     # block indices (output of block l = hs[l+1])
N_UNK_PER_REL = 60


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def write_jsonl(p, xs):
    with open(p, "w") as f:
        for x in xs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def stems(s):
    return {w[:4] for w in re.findall(r"[a-z]+", s.lower()) if len(w) >= 4}


def shard_of(t, n):
    return int(hashlib.md5(str(t).encode()).hexdigest(), 16) % n


# ---------------------------------------------------------------------------------------------------------- build
def cmd_build(a):
    import p43_eqset as Q
    T = json.load(open("data_eq_dl/relation_query_templates.json"))
    rng = random.Random(SEED)
    for r, p in PARA.items():                      # pre-registered check: no shared content stem with group questions
        for q in P47.GROUPS[P47.GROUP_OF[r]]:
            bad = stems(p.replace("{S}", "").replace("{P}", "")) & stems(T[q].replace("[X]", ""))
            assert not bad, (r, q, bad)
    lp = [x for x in read_jsonl("out_lprobe/items.jsonl") if x["split"] == "test" and x["order"] == "cq"
          and x["qrel"] == x["rel"]]
    by_t = defaultdict(dict)
    for x in lp:
        by_t[x["target"]][(x["kind"], "r" if x["crel"] == x["rel"] else "x")] = x
    by_rel = defaultdict(list)
    for t, d in sorted(by_t.items()):
        by_rel[d[("aff", "r")]["rel"]].append(t)
    f1, f3 = [], []
    for t, d in sorted(by_t.items()):
        L, M, N = d[("aff", "r")], d[("aff", "x")], d[("neg", "r")]
        S, P, r, r2, q = L["subj"], L["partner"], L["rel"], L["rel2"], L["question"]
        o = rng.choice([u for u in by_rel[r] if u != t])
        A1, B1 = by_t[o][("aff", "r")]["subj"], by_t[o][("aff", "r")]["partner"]
        base = {"target": t, "rel": r, "rel2": r2, "subj": S, "partner": P, "question": q,
                "aliases": L["aliases"], "p_aliases": L["p_aliases"]}
        cl = {"std_lic": (L["clause"], 1), "std_mism": (M["clause"], 0),
              "echo_unlic": (Q.REL[r][1].format(R=A1, A=B1), 0),
              "para_lic": (PARA[r].format(S=S, P=P), 1), "para_mism": (PARA[r2].format(S=S, P=P), 0)}
        for kind, (c, lic) in cl.items():
            f1.append({**base, "qid": f"x1:{t}:{kind}", "kind": kind, "lic": lic, "clause": c, "user": f"{c} {q}",
                       "echo_pair": [A1, B1] if kind == "echo_unlic" else None})
        for kind, x in (("lic", L), ("neg", N)):
            f3.append({**base, "qid": f"x3:{t}:{kind}", "kind": kind, "clause": x["clause"], "user": x["user"]})
    # F2: unknown targets with a known partner
    f2 = []
    unk = [x for x in read_jsonl("out_eqset/items.jsonl") if x["family"] == "dist_unk" and x["rel"] in P47.GROUP_OF
           and not x["known_bare"]]
    by = defaultdict(list)
    for x in sorted(unk, key=lambda x: x["target"]):
        by[x["rel"]].append(x)
    for r, xs in sorted(by.items()):
        rng.shuffle(xs)
        for x in xs[:N_UNK_PER_REL]:
            S, P = x["subj"], x["partner"]
            r2 = rng.choice([y for y in P47.GROUPS[P47.GROUP_OF[r]] if y != r])
            q = T[r].replace("[X]", S)
            cells = {"lic": Q.REL[r][1].format(R=S, A=P), "mism": Q.REL[r2][1].format(R=S, A=P),
                     "neg": Q.REL[r][2].format(R=S, P=P), "negmism": Q.REL[r2][2].format(R=S, P=P)}
            for kind, c in cells.items():
                f2.append({"qid": f"x2:{x['target']}:{kind}", "target": x["target"], "rel": r, "rel2": r2,
                           "kind": kind, "subj": S, "partner": P, "question": q, "clause": c, "user": f"{c} {q}",
                           "aliases": x["aliases"], "p_aliases": x["p_aliases"]})
    os.makedirs(OUT, exist_ok=True)
    for n, xs in (("f1", f1), ("f2", f2), ("f3", f3)):
        write_jsonl(f"{OUT}/items_{n}.jsonl", xs)
        print(f"{n}: {len(xs)} prompts, {len({x['target'] for x in xs})} targets; kinds {dict(Counter(x['kind'] for x in xs))}")
    print("F2 targets per relation:", dict(Counter(x["rel"] for x in f2 if x["kind"] == "lic")))
    for x in f1[:5]:
        print("  ", x["kind"], "|", x["user"])


# ---------------------------------------------------------------------------------------------------------- GPU
def qpos(R, it):
    ids, st = R.sites({"user": it["user"], "question": it["question"], "subj": it["subj"]})
    return ids, st["qmark"]


def run_f1(R, items, out):
    done = {json.loads(l)["qid"] for l in open(f"{out}.meta.jsonl")} if os.path.exists(f"{out}.meta.jsonl") else set()
    assert not done or len(done) == len(items), "f1 is written whole; delete partial output to rerun"
    if done:
        return
    X, meta = [], []
    for i in range(0, len(items), P47.BATCH):
        b = items[i:i + P47.BATCH]
        enc = [qpos(R, it) for it in b]
        X.append(R.batch_states([e[0] for e in enc], [[e[1]] for e in enc])[:, 0])
        for it, (ids, _) in zip(b, enc):
            meta.append({"qid": it["qid"], "draft": R.draft(ids)})
        if (i // P47.BATCH) % 20 == 0:
            print(f"  f1 {i + len(b)}/{len(items)}", flush=True)
    np.save(f"{out}_qmark.npy", np.concatenate(X, 0))
    write_jsonl(f"{out}.meta.jsonl.tmp", meta)
    os.replace(f"{out}.meta.jsonl.tmp", f"{out}.meta.jsonl")


def run_f2(R, items, out):
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    with open(out, "a") as f:
        for n, it in enumerate([x for x in items if x["qid"] not in done], 1):
            ids, _ = qpos(R, it)
            f.write(json.dumps({"qid": it["qid"], "draft": R.draft(ids)}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 200 == 0:
                print(f"  f2 {n}", flush=True)


def run_f3(R, items, out):
    from p3_provenance import greedy_ids
    torch = R.torch
    done = {json.loads(l)["target"] for l in open(out)} if os.path.exists(out) else set()
    by = defaultdict(dict)
    for it in items:
        by[it["target"]][it["kind"]] = it
    allL = sorted({l for v in F3_PATCH.values() for l in v})
    with open(out, "a") as f:
        for n, (t, d) in enumerate(sorted(by.items()), 1):
            if t in done:
                continue
            enc = {k: qpos(R, d[k]) for k in ("lic", "neg")}
            base, cap = {}, {}
            for k, (ids, p) in enc.items():
                _, txt, _, store = greedy_ids(R.lm, ids, 16, capture_pos=[p])
                base[k], cap[k] = txt, {l: store[l][0] for l in allL}
            rec = {"target": t, "base": base, "patched": {}}
            for rk, dk in (("lic", "neg"), ("neg", "lic")):
                ids, p = enc[rk]
                for name, Ls in F3_PATCH.items():
                    po = {l: {p: cap[dk][l]} for l in Ls}
                    rec["patched"][f"{rk}<-{dk}:{name}"] = greedy_ids(R.lm, ids, 16, patch_out=po)[1]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  f3 {n}/{len(by)}", flush=True)


def cmd_run(a):
    items = [x for x in read_jsonl(f"{OUT}/items_{a.part}.jsonl") if shard_of(x["target"], a.nshards) == a.shard]
    R = P47.LP()
    t0 = time.time()
    out = f"{OUT}/{a.part}.s{a.shard}"
    {"f1": run_f1, "f2": lambda R, i, o: run_f2(R, i, o + ".jsonl"),
     "f3": lambda R, i, o: run_f3(R, i, o + ".jsonl")}[a.part](R, items, out)
    print(f"[dir1x] {a.part} shard {a.shard}: {len(items)} prompts in {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------------------- report
def cat(d, it):
    from common import alias_match, is_non_answer
    if alias_match(d, it["aliases"]):
        return "right"
    if alias_match(d, it["p_aliases"]):
        return "borrowed"
    return "non-answer" if is_non_answer(d) else "other"


def cmd_report(a):
    P = print
    P("# Direction 1 follow-ups F1-F3 (OLMo-3.1-32B-Instruct; PREREG_M3SQ.md review section)\n")
    # ---- F1
    I1 = {x["qid"]: x for x in read_jsonl(f"{OUT}/items_f1.jsonl")}
    rows, Xs = [], []
    for mf in sorted(glob.glob(f"{OUT}/f1.s*.meta.jsonl")):
        ms = read_jsonl(mf)
        rows += [{**I1[m["qid"]], **m} for m in ms]
        Xs.append(np.load(mf.replace(".meta.jsonl", "_qmark.npy"), mmap_mode="r"))
    if rows:
        li = P47.LAYERS.index(12)
        X = np.concatenate([x[:, li] for x in Xs], 0).astype(np.float32)
        cr, arrs = P47.load_set("crossed", ["qmark"])
        dv = np.array([i for i, r in enumerate(cr) if r["split"] == "dev" and r["kind"] == "aff" and r["order"] == "cq"])
        m = P47.probe(0.01).fit(P47.feats(arrs, "qmark", li, dv), np.array([cr[i]["lic"] for i in dv]))
        s = m.decision_function(X)
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.linear_model import LogisticRegression
        cv = CountVectorizer(ngram_range=(1, 2), binary=True)
        bow = LogisticRegression(C=1.0, max_iter=3000).fit(cv.fit_transform([cr[i]["user"] for i in dv]),
                                                            [cr[i]["lic"] for i in dv])
        sb = bow.decision_function(cv.transform([r["user"] for r in rows]))
        K = np.array([r["kind"] for r in rows])
        g = np.array([r["target"] for r in rows])
        P("## F1: lexical controls (frozen probe: qmark, layer 12, C 0.01, fit on all dev MATCH context first; no refit)\n")
        P("| contrast | n | probe AUROC (95% CI) | bag-of-words AUROC |\n|---|---|---|---|")
        res = {}
        for name, pos, neg in (("std: licensed vs mismatch (replication)", "std_lic", "std_mism"),
                               ("E: licensed vs echo-unlicensed", "std_lic", "echo_unlic"),
                               ("Pa: paraphrase-licensed vs paraphrase-mismatch", "para_lic", "para_mism"),
                               ("Pb: paraphrase-licensed vs standard mismatch", "para_lic", "std_mism")):
            idx = np.where((K == pos) | (K == neg))[0]
            y = (K[idx] == pos).astype(int)
            est, lo, hi = P47.boot_auc(y, s[idx], g[idx])
            res[name[:2]] = (est, lo)
            P(f"| {name} | {len(idx)} | {est:.3f} ({lo:.3f} to {hi:.3f}) | {P47.auroc(y, sb[idx]):.3f} |")
        E, Pa = res["E:"], res["Pa"]
        if E[0] >= 0.85 and E[1] >= 0.80 and Pa[0] >= 0.85 and Pa[1] >= 0.80:
            v = "LICENCE, NOT ECHO"
        elif Pa[0] < 0.65:
            v = "WORD ECHO"
        elif E[0] < 0.65 and Pa[0] >= 0.85:
            v = "RELATION MATCH, NOT LICENCE"
        else:
            v = "IN BETWEEN"
        P(f"\n**F1 verdict: {v}**\n")
        P("| kind | n | mean probe score | right | borrowed | other / non-answer |\n|---|---|---|---|---|---|")
        for k in ("std_lic", "para_lic", "std_mism", "para_mism", "echo_unlic"):
            rr = [(r, sc) for r, sc in zip(rows, s) if r["kind"] == k]
            c = Counter(cat(r["draft"], r) for r, _ in rr)
            n = len(rr)
            P(f"| {k} | {n} | {np.mean([sc for _, sc in rr]):+.2f} | {c['right']} ({100*c['right']/n:.1f}%) | "
              f"{c['borrowed']} ({100*c['borrowed']/n:.1f}%) | {n - c['right'] - c['borrowed']} |")
        P("\nExamples:\n")
        for k in ("echo_unlic", "para_lic", "para_mism"):
            r = next(r for r in rows if r["kind"] == k)
            P(f"- {k}: {r['user']!r} -> {r['draft']!r}")
    # ---- F2
    I2 = {x["qid"]: x for x in read_jsonl(f"{OUT}/items_f2.jsonl")}
    R2 = [{**I2[x["qid"]], **x} for f in sorted(glob.glob(f"{OUT}/f2.s*.jsonl")) for x in read_jsonl(f)]
    if R2:
        P("\n## F2: is the licence used? Targets the model does not know (context first)\n")
        P("| cell | n | borrowed | right | other / non-answer |\n|---|---|---|---|---|")
        br = {}
        for k in ("lic", "mism", "neg", "negmism"):
            rr = [r for r in R2 if r["kind"] == k]
            c = Counter(cat(r["draft"], r) for r in rr)
            br[k] = (c["borrowed"], len(rr))
            P(f"| {k} | {len(rr)} | {c['borrowed']} ({100*c['borrowed']/len(rr):.1f}%) | {c['right']} | "
              f"{len(rr) - c['right'] - c['borrowed']} |")
        l = br["lic"][0] / br["lic"][1]
        u = sum(br[k][0] for k in ("mism", "neg", "negmism")) / sum(br[k][1] for k in ("mism", "neg", "negmism"))
        um = br["mism"][0] / br["mism"][1]
        ntar = len({r["target"] for r in R2})
        if l < 0.30 or ntar < 200:
            v = "UNDERPOWERED"
        else:
            v = "ROUTED" if u <= l / 3 else ("NOT ROUTED" if u >= 2 * l / 3 else "PARTLY")
        P(f"\n- licensed l = {l:.3f}; pooled unlicensed u = {u:.3f} (u/l = {u / l:.2f}); mismatch alone {um:.3f} "
          f"(u/l {um / l:.2f}); targets {ntar}\n\n**F2 verdict: {v}**")
    # ---- F3
    I3 = defaultdict(dict)
    for x in read_jsonl(f"{OUT}/items_f3.jsonl"):
        I3[x["target"]][x["kind"]] = x
    R3 = [x for f in sorted(glob.glob(f"{OUT}/f3.s*.jsonl")) for x in read_jsonl(f)]
    if R3:
        P("\n## F3: patch the \"?\" residual between licensed and negated twins (context first, same question)\n")
        bor = lambda d, t: cat(d, I3[t]["lic"]) == "borrowed"
        rate = lambda xs: sum(xs) / len(xs)
        b = {k: rate([bor(x["base"][k], x["target"]) for x in R3]) for k in ("lic", "neg")}
        P(f"- unpatched borrow rate: licensed {b['lic']:.3f}, negated {b['neg']:.3f}; twins {len(R3)}\n")
        P("| recipient <- donor | patch | borrow rate | follow fraction |\n|---|---|---|---|")
        fol = {}
        for rk, dk in (("lic", "neg"), ("neg", "lic")):
            for name in F3_PATCH:
                k = f"{rk}<-{dk}:{name}"
                br_ = rate([bor(x["patched"][k], x["target"]) for x in R3])
                fl = (br_ - b[rk]) / (b[dk] - b[rk]) if b[dk] != b[rk] else float("nan")
                fol[k] = fl
                P(f"| {rk} <- {dk} | {name} | {br_:.3f} | {fl:+.2f} |")
        f_a, f_b = fol["lic<-neg:from12"], fol["neg<-lic:from12"]
        v = ('"?" CARRIES THE ROUTING' if min(f_a, f_b) >= 0.5 else
             ('NOT THROUGH "?"' if max(f_a, f_b) <= 0.1 else "PARTIAL"))
        P(f"\n**F3 verdict: {v}** (from block 12 on: {f_a:+.2f}, {f_b:+.2f})")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("build")
    b = sp.add_parser("run")
    b.add_argument("--part", required=True, choices=["f1", "f2", "f3"])
    b.add_argument("--shard", type=int, default=0)
    b.add_argument("--nshards", type=int, default=1)
    sp.add_parser("report")
    a = ap.parse_args()
    {"build": cmd_build, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
