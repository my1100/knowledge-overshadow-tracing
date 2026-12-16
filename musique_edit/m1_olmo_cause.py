"""Cause labels for OLMo-3.1-32B-Instruct's MuSiQue dev answers (PREREG_MUSIQUE.md, "Cause labels for OLMo's MuSiQue dev
answers", pre-registered 2026-12-12 before any code or run).

  python m1_olmo_cause.py run        # GPU: T1 evidence only (272), T2 delete borrowed source + T2c control (distractor-source)
  python m1_olmo_cause.py label      # CPU: labels, report -> out_m0_olmo/cause_report.md, review sheet
  python m1_olmo_cause.py selftest   # CPU: tiny random OLMo-3 on 3 items, structure only
"""
import argparse
import collections
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m0_baseline as m0      # noqa: E402
import m0_olmo as mo          # noqa: E402

OUT = mo.OUT


def h(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def load_dev():
    import ko_suitability as K
    ids = json.load(open(os.path.join(OUT, "dev_ids.json")))
    data = {r["id"]: r for r in m0.load()}
    base = {}
    for l in open(os.path.join(OUT, "gen.jsonl")):
        g = json.loads(l)
        if g["pass"] == 0:
            base[g["id"]] = g
    rows = []
    for i in ids:
        r, g = data[i], base[i]
        a = K.analyse(r, {"final": g["final"], "analysis": "", "hop": g["hop"]})
        rows.append((r, g, a))
    return rows


def holds(p, answer):
    na = m0.norm(answer or "")
    return bool(na) and f" {na} " in f" {m0.norm(p['title'] + ' ' + p['paragraph_text'])} "


def lp_seq(rn, ids, seq):
    torch = rn.torch
    if not seq:
        return float("nan")
    x = torch.tensor([ids + seq[:-1]], device=rn.dev)
    z = rn.model(input_ids=x, use_cache=False, logits_to_keep=len(seq)).logits[0].float().log_softmax(-1)
    return float(z.gather(1, torch.tensor(seq, device=z.device)[:, None]).sum())


def ask(rn, r, paras, base_answer):
    ids = rn.encode(rn.chat(m0.build_prompt({**r, "paragraphs": paras})))[0]
    text = rn.tok.decode(mo.greedy(rn, ids, mo.MAX_NEW), skip_special_tokens=True)
    ans = mo.parse(text)
    golds = [r["answer"]] + list(r.get("answer_aliases") or [])
    lg, lb = lp_seq(rn, ids, rn.answer_ids(r["answer"])), lp_seq(rn, ids, rn.answer_ids(base_answer or " "))
    return {"answer": ans, "right": m0.correct(ans, golds)[0], "margin": lg - lb, "n_paras": len(paras),
            "prompt_tokens": len(ids)}


def run_item(rn, r, g, a):
    rec = {"id": r["id"], "cat": a["cat"]}
    sup = [p for p in r["paragraphs"] if p["is_supporting"]]
    rec["t1"] = ask(rn, r, sup, g["final"])
    if a["cat"] == "distractor-source":
        bor = [p for p in r["paragraphs"] if not p["is_supporting"] and holds(p, g["final"])]
        k = len(bor)
        others = sorted([p for p in r["paragraphs"] if not p["is_supporting"] and not holds(p, g["final"])],
                        key=lambda p: h(f"{r['id']}:{p['idx']}"))
        ctrl = others[:k]
        drop_b = {p["idx"] for p in bor}
        drop_c = {p["idx"] for p in ctrl}
        rec["borrowed_titles"] = [p["title"] for p in bor]
        rec["t2"] = ask(rn, r, [p for p in r["paragraphs"] if p["idx"] not in drop_b], g["final"])
        rec["t2c"] = ask(rn, r, [p for p in r["paragraphs"] if p["idx"] not in drop_c], g["final"])
        rec["n_deleted"], rec["n_ctrl_deleted"] = k, len(ctrl)
    return rec


def cmd_run(a, rn=None, out=None, limit=0):
    os.makedirs(OUT, exist_ok=True)
    out = out or os.path.join(OUT, "cause.jsonl")
    rows = load_dev()
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in rows if x[0]["id"] not in done][: limit or None]
    print(f"[cause] {len(todo)} to do", flush=True)
    rn = rn or mo.runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, (r, g, an) in enumerate(todo, 1):
            f.write(json.dumps(run_item(rn, r, g, an), ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def label(a, c):
    """First that applies (PREREG order); 'scoring artefact' is assigned only in the K5 review."""
    if a["cat"] == "right":
        return "right", None
    loose = None
    if a["cat"] == "distractor-source":
        t1, t2, tc = c["t1"], c["t2"], c["t2c"]
        loose = t1["right"] and t2["margin"] > 0 and t2["margin"] > tc["margin"]
        if t1["right"] and t2["right"] and not tc["right"]:
            return "overshadowing by a distractor", True
        if tc["right"]:
            return "perturbation", loose
    if a["bridge"]:
        return "stopped short", loose
    if not c["t1"]["right"]:
        return "cannot use the evidence", loose
    return "other", loose


def boot(vals, clusters, n=2000, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    cl = sorted(set(clusters))
    idx = {k: [i for i, x in enumerate(clusters) if x == k] for k in cl}
    v = np.asarray(vals, float)
    st = [v[[i for p in rng.choice(len(cl), len(cl)) for i in idx[cl[p]]]].mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))


def cmd_label(a):
    rows = {r["id"]: (r, g, an) for r, g, an in load_dev()}
    C = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(OUT, "cause.jsonl"))}
    fam = lambda i: i.split("__")[1].split("_")[-1]
    recs = []
    for i, c in C.items():
        r, g, an = rows[i]
        lab, loose = label(an, c)
        recs.append({"r": r, "g": g, "a": an, "c": c, "label": lab, "loose": bool(loose)})
    L = []
    P = L.append
    P("# Cause labels for OLMo-3.1-32B-Instruct's MuSiQue dev answers\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"Cause labels\". Items {len(recs)} of {len(rows)}. Numbers only.\n")
    R = [x for x in recs if x["a"]["cat"] == "right"]
    W = [x for x in recs if x["a"]["cat"] != "right"]
    P(f"T1 (supporting paragraphs only) right: {sum(x['c']['t1']['right'] for x in R)}/{len(R)} of right items, "
      f"{sum(x['c']['t1']['right'] for x in W)}/{len(W)} of wrong items.\n")
    P("## Labels of wrong answers\n")
    labs = ["overshadowing by a distractor", "perturbation", "stopped short", "cannot use the evidence", "other"]
    types = ["distractor-source", "relevant-source", "other-wrong"]
    P("| label | " + " | ".join(types) + " | all | near-miss flag |")
    P("|---|" + "---|" * (len(types) + 2))
    for lb in labs:
        s = [x for x in W if x["label"] == lb]
        P(f"| {lb} | " + " | ".join(str(sum(x['a']['cat'] == t for x in s)) for t in types) +
          f" | {len(s)} | {sum(x['a']['near'] for x in s)} |")
    P(f"\nLoose overshadowing (T1 right, T2 margin > 0 and > T2c margin): {sum(x['loose'] for x in W)} "
      f"(strict {sum(x['label'] == labs[0] for x in W)}).\n")
    D = [x for x in W if x["a"]["cat"] == "distractor-source"]
    if D:
        P("## Deletion (distractor-source)\n")
        P(f"T2 right {sum(x['c']['t2']['right'] for x in D)}/{len(D)}; T2c right {sum(x['c']['t2c']['right'] for x in D)}/{len(D)}; "
          f"paragraphs deleted: mean {sum(x['c']['n_deleted'] for x in D)/len(D):.1f}.")
        m, lo, hi = boot([x["c"]["t2"]["margin"] - x["c"]["t2c"]["margin"] for x in D], [fam(x["r"]["id"]) for x in D])
        P(f"Margin T2 - T2c: {m:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}; clusters = final-hop id, {len({fam(x['r']['id']) for x in D})}).\n")
    P("## By hop\n\n| hop | wrong | overshadowing | perturbation | stopped short | cannot use evidence | other |\n|---|---|---|---|---|---|---|")
    for hp in sorted({x["g"]["hop"] for x in W}):
        s = [x for x in W if x["g"]["hop"] == hp]
        P(f"| {hp} | {len(s)} | " + " | ".join(str(sum(x['label'] == lb for x in s)) for lb in labs) + " |")
    ov = [x for x in W if x["label"] == labs[0] or x["loose"]]
    P("\n## Overshadowing items (strict or loose)\n")
    P("| strict | question | gold | answer | competitor paragraph(s) | T2 answer |\n|---|---|---|---|---|---|")
    for x in sorted(ov, key=lambda x: x["label"] != labs[0]):
        P(f"| {'yes' if x['label'] == labs[0] else 'loose'} | {x['r']['question'][:80]} | {x['r']['answer'][:26]} | "
          f"{x['g']['final'][:26]} | {'; '.join(x['c'].get('borrowed_titles', []))[:40]} | {x['c']['t2']['answer'][:26]} |")
    txt = "\n".join(L)
    open(os.path.join(OUT, "cause_report.md"), "w").write(txt + "\n")
    print(txt)
    sheet = [x for x in W if x["label"] == labs[0] or x["loose"] or x["a"]["near"]]
    with open(os.path.join(OUT, "review_sheet.md"), "w") as f:
        f.write(f"# K5 review sheet ({len(sheet)} items): valid unique gold? answer really wrong?\n\n"
                "| id | label | question | gold | answer | T1 answer | T2 answer | competitor | verdict |\n"
                "|---|---|---|---|---|---|---|---|---|\n")
        for x in sheet:
            f.write(f"| {x['r']['id']} | {x['label']}{' (loose)' if x['loose'] and x['label'] != labs[0] else ''} | "
                    f"{x['r']['question']} | {x['r']['answer']} | {x['g']['final']} | {x['c']['t1']['answer']} | "
                    f"{x['c'].get('t2', {}).get('answer', '-')} | {'; '.join(x['c'].get('borrowed_titles', []))} | |\n")
    print(f"\nreview sheet: {len(sheet)} items -> {'user' if len(sheet) < 20 else 'judge model'} (rule of 2026-12-12)")


def cmd_selftest(a):
    sys.path.insert(0, mo.PHASE0)
    import p56_ascale as A
    A.register()
    m, tok = A.tiny_model()
    rn = mo.runner(m, tok)
    rows = load_dev()
    pick = [next(x for x in rows if x[2]["cat"] == "distractor-source"), next(x for x in rows if x[2]["cat"] == "right"),
            next(x for x in rows if x[2]["cat"] == "relevant-source")]
    ok = True
    for r, g, an in pick:
        c = run_item(rn, r, g, an)
        need = {"t1"} | ({"t2", "t2c"} if an["cat"] == "distractor-source" else set())
        good = need <= set(c)
        if an["cat"] == "distractor-source":
            nb = sum(1 for p in r["paragraphs"] if not p["is_supporting"] and holds(p, g["final"]))
            good &= c["n_deleted"] == nb > 0 and c["t2"]["n_paras"] == len(r["paragraphs"]) - nb
            good &= c["t2c"]["n_paras"] == len(r["paragraphs"]) - c["n_ctrl_deleted"]
        good &= c["t1"]["n_paras"] == sum(p["is_supporting"] for p in r["paragraphs"])
        lab = label(an, {**c, **({"t2": c.get("t2"), "t2c": c.get("t2c")})})
        print(("PASS" if good else "FAIL"), an["cat"], r["id"], {k: (v["n_paras"], round(v["margin"], 2)) for k, v in c.items()
                                                                 if isinstance(v, dict)}, lab)
        ok &= good
    # labels on hand-made records
    D = {"cat": "distractor-source", "bridge": False}
    t = lambda rt, mg: {"right": rt, "margin": mg}
    ok &= label(D, {"t1": t(True, 1), "t2": t(True, 2), "t2c": t(False, -1)}) == ("overshadowing by a distractor", True)
    ok &= label(D, {"t1": t(True, 1), "t2": t(True, 2), "t2c": t(True, 3)})[0] == "perturbation"
    ok &= label({"cat": "relevant-source", "bridge": True}, {"t1": t(False, 0)})[0] == "stopped short"
    ok &= label({"cat": "other-wrong", "bridge": False}, {"t1": t(False, 0)})[0] == "cannot use the evidence"
    print("[selftest] PASS" if ok else "[selftest] FAIL")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("run")
    sp.add_parser("label")
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"run": cmd_run, "label": cmd_label, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
