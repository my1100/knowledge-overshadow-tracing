"""Direction 4 step 0: finish the localisation, read-only (PREREG_M3SQ.md "Direction 4, step 0", 2026-12-08).
OLMo-3.1-32B-Instruct, HF bf16, one GPU. Activation patching only; no weights change.

  build  : python p51_dir1loc.py build                                  (CPU, seconds) -> out_dir1loc/items_*.jsonl
  run    : python p51_dir1loc.py run --part f5|f6 [--shard i --nshards n]   (GPU, resumable)
  report : python p51_dir1loc.py report                                 (CPU) -> stdout (out_dir1loc/report.md)

F5 twin patching. Pairs from Direction 1's 700 test targets (context first) where the licensed prompt borrows the
   partner's attribute and its twin does not: licensed/negated (F3's twins) and licensed/mismatch (F1's std_mism). Both
   clauses start with S and end with "as {P}.", so the clause subject is start-aligned and everything from the partner
   span to the end of the prompt is end-aligned. Position groups x layer bands; donor state written into the
   recipient's block outputs; greedy draft; follow = recipient's borrow flips to the donor's behaviour.
F6 echo control that names S: "{S} aside, {O} <relation> as {P}." / "In a list that also includes {S}, {O} <relation>
   as {P}." (O = another test target's subject, P = this target's partner). Frozen Direction 1 probe ("?", layer 12)
   vs F1's standard licensed states; borrow rate of P's attribute.
"""
import argparse
import glob
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

import numpy as np

import p47_lprobe as P47
import p49_dir1x as X

OUT = "out_dir1loc"
SEED = 20261208
BANDS = {"b0-7": range(0, 8), "b8-15": range(8, 16), "b16-23": range(16, 24), "b24-31": range(24, 32),
         "b32-47": range(32, 48), "b48-63": range(48, 64)}        # block indices (output of block l = hs[l+1])
GROUPS = ["clause_S", "partner", "clause_end", "q_subj", "q_other", "qmark", "tail", "last", "QSIDE", "CSIDE"]
TRIVIAL = {("last", "b48-63"), ("tail", "b48-63"), ("QSIDE", "b48-63")}   # last position's final residual = logits
ECHO_S = ["{S} aside, {E}", "In a list that also includes {S}, {E}"]
MAX_NEW = 16


def shard_of(t, n):
    return int(hashlib.md5(str(t).encode()).hexdigest(), 16) % n


# ---------------------------------------------------------------------------------------------------------- build
def cmd_build(a):
    import p43_eqset as Q
    rng = random.Random(SEED)
    I1 = {x["qid"]: x for x in X.read_jsonl(f"{X.OUT}/items_f1.jsonl")}
    D1 = {m["qid"]: m["draft"] for f in glob.glob(f"{X.OUT}/f1.s*.meta.jsonl") for m in X.read_jsonl(f)}
    I3 = defaultdict(dict)
    for x in X.read_jsonl(f"{X.OUT}/items_f3.jsonl"):
        I3[x["target"]][x["kind"]] = x
    B3 = {x["target"]: x["base"] for f in glob.glob(f"{X.OUT}/f3.s*.jsonl") for x in X.read_jsonl(f)}
    bor = lambda d, it: X.cat(d, it) == "borrowed"
    pairs = []
    for t, d in sorted(I3.items()):                                   # licensed / negated
        if t in B3 and bor(B3[t]["lic"], d["lic"]) and not bor(B3[t]["neg"], d["lic"]):
            pairs.append({"pid": f"{t}:neg", "target": t, "twin": "neg", "lic": d["lic"], "oth": d["neg"]})
    for t in sorted(I3):                                              # licensed / mismatch
        L, M = I1.get(f"x1:{t}:std_lic"), I1.get(f"x1:{t}:std_mism")
        if L and M and bor(D1[L["qid"]], L) and not bor(D1[M["qid"]], L):
            pairs.append({"pid": f"{t}:mism", "target": t, "twin": "mism", "lic": L, "oth": M})
    # F6: echo naming S, same partner P
    by_rel = defaultdict(list)
    for t, d in I3.items():
        by_rel[d["lic"]["rel"]].append(t)
    f6 = []
    for t, d in sorted(I3.items()):
        L = d["lic"]
        o = rng.choice([u for u in sorted(by_rel[L["rel"]]) if u != t])
        O = I3[o]["lic"]["subj"]
        echo = Q.REL[L["rel"]][1].format(R=O, A=L["partner"])
        c = ECHO_S[shard_of(t, 2)].format(S=L["subj"], E=echo)
        f6.append({**{k: L[k] for k in ("target", "rel", "rel2", "subj", "partner", "question", "aliases",
                                        "p_aliases")},
                   "qid": f"x6:{t}:echoS", "kind": "echoS", "lic": 0, "clause": c, "user": f"{c} {L['question']}",
                   "other": O})
    os.makedirs(OUT, exist_ok=True)
    X.write_jsonl(f"{OUT}/items_f5.jsonl", pairs)
    X.write_jsonl(f"{OUT}/items_f6.jsonl", f6)
    print(f"f5 pairs: {dict(Counter(p['twin'] for p in pairs))}; f6: {len(f6)} prompts")
    for p in pairs[:1] + [p for p in pairs if p["twin"] == "mism"][:1]:
        print("  ", p["twin"], "|", p["lic"]["user"], "||", p["oth"]["user"])
    for x in f6[:3]:
        print("  ", x["user"])


# ---------------------------------------------------------------------------------------------------------- GPU
def groups(R, it):
    """ids and {group: [positions]} for one prompt; also the end-aligned suffix start and clause-subject token span."""
    lm, u = R.lm, it["user"]
    prompt = lm.answer_prompt(u)
    ids, offs = lm.encode(prompt)
    r0 = prompt.find(u)
    c, q, S, P = it["clause"], it["question"], it["subj"], it["partner"]
    assert u.startswith(c) and u.endswith(q) and c.startswith(S), it["qid"]
    cov = lambda a0, a1: [i for i, (a, b) in enumerate(offs) if a < a1 and b > a0 and b > a]
    qa = r0 + u.rindex(q)
    pa = r0 + c.rindex(P)
    g = {"clause_S": cov(r0, r0 + len(S)), "partner": cov(pa, pa + len(P)),
         "clause_end": cov(r0 + len(c) - 1, r0 + len(c))}
    qs = qa + q.rindex(S)
    g["q_subj"] = cov(qs, qs + len(S))
    g["qmark"] = cov(qa + len(q) - 1, qa + len(q))
    qall = cov(qa, qa + len(q))
    g["q_other"] = [i for i in qall if i not in g["q_subj"] and i not in g["qmark"]]
    g["tail"] = list(range(max(g["qmark"]) + 1, len(ids)))
    g["last"] = [len(ids) - 1]
    g["QSIDE"] = sorted(set(g["q_subj"] + g["q_other"] + g["qmark"] + g["tail"]))
    g["CSIDE"] = sorted(set(g["partner"] + g["clause_end"]))
    return ids, g, min(g["partner"])


def align(R, rec_it, don_it):
    """recipient ids, donor ids, and {group: [(recipient pos, donor pos)]}; None if the twins do not align."""
    ir, gr, sr = groups(R, rec_it)
    idn, gd, sd = groups(R, don_it)
    if ir[len(ir) - (len(ir) - sr):] != idn[len(idn) - (len(ir) - sr):] or len(ir) - sr != len(idn) - sd:
        return None
    cs = gr["clause_S"]
    if cs != gd["clause_S"] or [ir[i] for i in cs] != [idn[i] for i in cs]:
        return None
    m = {"clause_S": [(i, i) for i in cs]}
    sh = len(idn) - len(ir)                                           # end-aligned: donor pos = recipient pos + sh
    for k in GROUPS[1:]:
        m[k] = [(i, i + sh) for i in gr[k]]
        assert all(ir[i] == idn[j] for i, j in m[k]), (rec_it["qid"], k)
    return ir, idn, m


def run_f5(R, items, out):
    from p3_provenance import greedy_ids
    done = {json.loads(l)["pid"] for l in open(out)} if os.path.exists(out) else set()
    with open(out, "a") as f:
        for n, p in enumerate(items, 1):
            if p["pid"] in done:
                continue
            al = align(R, p["lic"], p["oth"])
            if al is None:
                f.write(json.dumps({"pid": p["pid"], "aligned": False}) + "\n")
                f.flush()
                continue
            il, io, m = al                                            # recipient = lic, donor = oth (and reverse)
            pos_l = sorted({i for v in m.values() for i, _ in v})
            pos_o = sorted({j for v in m.values() for _, j in v})
            _, tl, _, cl = greedy_ids(R.lm, il, MAX_NEW, capture_pos=pos_l)
            _, to, _, co = greedy_ids(R.lm, io, MAX_NEW, capture_pos=pos_o)
            ix_l, ix_o = {q: k for k, q in enumerate(pos_l)}, {q: k for k, q in enumerate(pos_o)}
            rec = {"pid": p["pid"], "aligned": True, "base": {"lic": tl, "oth": to}, "patched": {},
                   "npos": {k: len(v) for k, v in m.items()}}
            plan = [(g, b, BANDS[b]) for g in GROUPS for b in BANDS] + [("qmark", "from12", range(11, 64))]
            for direc in ("lic<-oth", "oth<-lic"):
                ids, src, six = (il, co, ix_o) if direc == "lic<-oth" else (io, cl, ix_l)
                for g, b, Ls in plan:
                    pr = [(i, j) if direc == "lic<-oth" else (j, i) for i, j in m[g]]
                    po = {l: {r: src[l][six[s]] for r, s in pr} for l in Ls}
                    rec["patched"][f"{direc}:{g}:{b}"] = greedy_ids(R.lm, ids, MAX_NEW, patch_out=po)[1]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 20 == 0:
                print(f"  f5 {n}/{len(items)}", flush=True)


def cmd_run(a):
    items = [x for x in X.read_jsonl(f"{OUT}/items_{a.part}.jsonl") if shard_of(x["target"], a.nshards) == a.shard]
    R = P47.LP()
    t0 = time.time()
    if a.part == "f5":
        run_f5(R, items, f"{OUT}/f5.s{a.shard}.jsonl")
    else:
        X.run_f1(R, items, f"{OUT}/f6.s{a.shard}")
    print(f"[dir1loc] {a.part} shard {a.shard}: {len(items)} items in {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------------------- report
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cmd_report(a):
    P = print
    P("# Direction 4 step 0: localisation (OLMo-3.1-32B-Instruct; PREREG_M3SQ.md \"Direction 4, step 0\")\n")
    I5 = {p["pid"]: p for p in X.read_jsonl(f"{OUT}/items_f5.jsonl")}
    R5 = [x for f in sorted(glob.glob(f"{OUT}/f5.s*.jsonl")) for x in X.read_jsonl(f)]
    verdict_rows = {}
    if R5:
        ok = [x for x in R5 if x["aligned"]]
        P(f"- pairs run {len(R5)} of {len(I5)}; aligned {len(ok)}; per twin type "
          f"{dict(Counter(I5[x['pid']]['twin'] for x in ok))}")
        bor = lambda d, x: X.cat(d, I5[x["pid"]]["lic"]) == "borrowed"
        for tw in ("neg", "mism"):
            rr = [x for x in ok if I5[x["pid"]]["twin"] == tw]
            if not rr:
                continue
            bl = np.mean([bor(x["base"]["lic"], x) for x in rr])
            bo = np.mean([bor(x["base"]["oth"], x) for x in rr])
            P(f"\n## F5, licensed / {'negated' if tw == 'neg' else 'mismatch'} twins ({len(rr)} pairs; "
              f"re-decoded borrow: licensed {bl:.3f}, twin {bo:.3f})\n")
            P("Follow = share of pairs whose patched recipient takes the donor's behaviour (licensed <- twin: stops "
              "borrowing; twin <- licensed: starts borrowing). * = trivial (last position's final residual).\n")
            for direc, lab in (("lic<-oth", f"licensed <- {tw} (suppression)"), ("oth<-lic", f"{tw} <- licensed")):
                P(f"\n### {lab}\n")
                P("| group | positions (mean) | " + " | ".join(BANDS) + " |\n|---|---|" + "---|" * len(BANDS))
                for g in GROUPS:
                    cells = []
                    for b in BANDS:
                        k = f"{direc}:{g}:{b}"
                        fl = [bor(x["patched"][k], x) != (direc == "lic<-oth") for x in rr]
                        v = float(np.mean(fl))
                        verdict_rows[(tw, direc, g, b)] = (v, wilson(sum(fl), len(fl)))
                        cells.append(f"{v:.2f}{'*' if (g, b) in TRIVIAL else ''}")
                    P(f"| {g} | {np.mean([x['npos'][g] for x in rr]):.1f} | " + " | ".join(cells) + " |")
                k = f"{direc}:qmark:from12"
                fl = [bor(x["patched"][k], x) != (direc == "lic<-oth") for x in rr]
                P(f"\n- \"?\" every block from 12 (F3's patch, on these pairs): {np.mean(fl):.2f}")
        # verdict (pre-registered): suppression direction, non-trivial cells
        sup = {k: v for k, v in verdict_rows.items() if k[1] == "lic<-oth" and (k[2], k[3]) not in TRIVIAL}
        carry = {tw: sorted({(g, b) for (t, _, g, b), (v, _) in sup.items() if t == tw and v >= 0.5})
                 for tw in ("neg", "mism")}
        contrib = sorted({b for (t, _, g, b), (v, _) in sup.items() if v >= 0.2})
        if carry["neg"] and carry["mism"]:
            v = "LOCALISED"
        elif contrib:
            v = "SPREAD"
        else:
            v = "DIFFUSE"
        P(f"\n**F5 verdict: {v}**\n")
        P(f"- cells >= 0.5 (suppression): negated {carry['neg']}; mismatch {carry['mism']}")
        P(f"- bands with any cell >= 0.2 (restricted-arm layers if not DIFFUSE): {contrib}")
    # ---- F6
    I6 = {x["qid"]: x for x in X.read_jsonl(f"{OUT}/items_f6.jsonl")}
    M6 = [(mf, X.read_jsonl(mf)) for mf in sorted(glob.glob(f"{OUT}/f6.s*.meta.jsonl"))]
    if M6:
        li = P47.LAYERS.index(12)
        cr, arrs = P47.load_set("crossed", ["qmark"])
        dv = np.array([i for i, r in enumerate(cr) if r["split"] == "dev" and r["kind"] == "aff" and r["order"] == "cq"])
        m = P47.probe(0.01).fit(P47.feats(arrs, "qmark", li, dv), np.array([cr[i]["lic"] for i in dv]))
        I1 = {x["qid"]: x for x in X.read_jsonl(f"{X.OUT}/items_f1.jsonl")}
        rows, S = [], []
        for mf, ms in M6:
            Xa = np.load(mf.replace(".meta.jsonl", "_qmark.npy"), mmap_mode="r")[:, li].astype(np.float32)
            S.append(m.decision_function(Xa))
            rows += [{**I6[x["qid"]], **x} for x in ms]
        for mf in sorted(glob.glob(f"{X.OUT}/f1.s*.meta.jsonl")):
            ms = X.read_jsonl(mf)
            Xa = np.load(mf.replace(".meta.jsonl", "_qmark.npy"), mmap_mode="r")[:, li].astype(np.float32)
            keep = [i for i, x in enumerate(ms) if I1[x["qid"]]["kind"] == "std_lic"]
            S.append(m.decision_function(Xa[keep]))
            rows += [{**I1[ms[i]["qid"]], **ms[i]} for i in keep]
        s = np.concatenate(S)
        y = np.array([r["lic"] for r in rows])
        g = np.array([r["target"] for r in rows])
        est, lo, hi = P47.boot_auc(y, s, g)
        v = ("LICENCE, NOT S-ABSENCE" if est >= 0.85 and lo >= 0.80 else
             ("S-ABSENCE EXPLAINS ECHO" if est < 0.65 else "IN BETWEEN"))
        P(f"\n## F6: echo control that names S (frozen probe, no refit)\n")
        P(f"- licensed vs echo-naming-S: AUROC {est:.3f} ({lo:.3f} to {hi:.3f}); n {len(rows)}\n\n**F6 verdict: {v}**\n")
        P("| kind | n | mean probe score | right | borrowed | other |\n|---|---|---|---|---|---|")
        for k in ("std_lic", "echoS"):
            rr = [(r, sc) for r, sc in zip(rows, s) if r["kind"] == k]
            c = Counter(X.cat(r["draft"], r) for r, _ in rr)
            n = len(rr)
            P(f"| {k} | {n} | {np.mean([sc for _, sc in rr]):+.2f} | {c['right']} ({100*c['right']/n:.1f}%) | "
              f"{c['borrowed']} ({100*c['borrowed']/n:.1f}%) | {n - c['right'] - c['borrowed']} |")
        for t in range(2):
            rr = [(r, sc) for r, sc in zip(rows, s) if r["kind"] == "echoS" and shard_of(r["target"], 2) == t]
            P(f"\n- template {t} ({ECHO_S[t]!r}): n {len(rr)}, mean score {np.mean([sc for _, sc in rr]):+.2f}, "
              f"borrowed {sum(X.cat(r['draft'], r) == 'borrowed' for r, _ in rr)}")
        P(f"- example: {rows[0]['user']!r} -> {rows[0]['draft']!r}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("build")
    b = sp.add_parser("run")
    b.add_argument("--part", required=True, choices=["f5", "f6"])
    b.add_argument("--shard", type=int, default=0)
    b.add_argument("--nshards", type=int, default=1)
    sp.add_parser("report")
    a = ap.parse_args()
    {"build": cmd_build, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
