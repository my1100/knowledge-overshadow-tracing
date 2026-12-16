"""Direction 2: probe-gated gap-free hiding, no judge prompts (PREREG_M3SQ.md, 2026-12-08). OLMo-3.1-32B-Instruct.

The licence of each context unit comes from Direction 1's residual probe instead of UNITQ. Units, drafts and every
UNITQ arm are experiment 1's (out_guard/records.jsonl.shard*), reused as stored.

  probe  : python p48_pgate.py probe                         (CPU)  fit on crossed dev question-first, -> out_pgate/probe.npz
  check  : python p48_pgate.py check                         (GPU)  reading-pass sites; reused decodes re-decoded = stored
  run    : python p48_pgate.py run --shard i --nshards n     (GPU, resumable)
  report : python p48_pgate.py report --mode dev|test        (CPU)  -> stdout (out_pgate/report_{mode}.md)

Reading pass: one forward on answer_prompt(R), R = "<question sentence>? <unit 1>. <unit 2>. ...", so each unit's final
"." sees the question as in Direction 1's question-first prompts; the probe reads hidden_states[12] at each such ".".
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

MODEL = "allenai/Olmo-3.1-32B-Instruct"
OUT = os.environ.get("PG_OUT", "out_pgate")
LAYER, C_PROBE, SITE = 12, 0.01, "clause_end"
ITEMS = os.environ.get("PG_ITEMS", "out_eqset/selected.jsonl")
EXP1 = os.environ.get("PG_EXP1", "out_guard")
PROBE = os.environ.get("PG_PROBE", "out_pgate/probe.npz")


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def shard_of(t, n):
    return int(hashlib.md5(str(t).encode()).hexdigest(), 16) % n


# ---------------------------------------------------------------------------------------------------------- probe
def cmd_probe(a):
    import p47_lprobe as P47
    rows, arrs = P47.load_set("crossed", [SITE])
    li = P47.LAYERS.index(LAYER)
    idx = np.array([i for i, r in enumerate(rows) if r["split"] == "dev" and r["order"] == "qc"])
    y = np.array([bool(rows[i]["lic"]) for i in idx])
    g = np.array([rows[i]["target"] for i in idx])
    X = P47.feats(arrs, SITE, li, idx)
    s = P47.oof(X, y, g, C_PROBE, list(P47.gkf(g)))
    print(f"[probe] crossed dev question-first, {SITE} layer {LAYER}: n {len(y)}, licensed {int(y.sum())}, "
          f"grouped-CV AUROC {P47.auroc(y, s):.4f}", flush=True)
    m = P47.probe(C_PROBE).fit(X, y)
    sc, lr = m.named_steps["standardscaler"], m.named_steps["logisticregression"]
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/probe.npz", mu=sc.mean_.astype(np.float32), sd=sc.scale_.astype(np.float32),
             w=lr.coef_[0].astype(np.float32), b=np.float32(lr.intercept_[0]), layer=LAYER, C=C_PROBE)
    # crossed test, scored with the fitted probe (sanity only; Direction 1's test is the scored one)
    it = np.array([i for i, r in enumerate(rows) if r["split"] == "test" and r["order"] == "qc"])
    Xt = P47.feats(arrs, SITE, li, it)
    print(f"[probe] crossed test question-first AUROC {P47.auroc([rows[i]['lic'] for i in it], m.decision_function(Xt)):.4f}; "
          f"-> {OUT}/probe.npz", flush=True)


# ---------------------------------------------------------------------------------------------------------- GPU
def q_span(u, units, qi):
    """Char spans of the units by sequential search (they were cut from u in order)."""
    spans, pos = [], 0
    for t in units:
        a = u.find(t, pos)
        assert a >= 0, (t, u)
        spans.append((a, a + len(t)))
        pos = a + len(t)
    return spans


def reading_text(u, units, qi, ctx):
    """R and, per context unit, the char index of its closing '.' in R."""
    qa, qb = q_span(u, units, qi)[qi]
    qs = u[qa:qb].strip()
    if u[qb:qb + 1] == "?" or not qs.endswith("?"):
        qs = qs.rstrip(" ?") + "?"
    R, ends = qs, []
    for c in ctx:
        t = c["text"].strip()
        R += " " + t
        if t[-1] not in ".!?":
            R += "."
        ends.append(len(R) - 1)
    return R, ends, (qa, qb)


class PG:
    def __init__(self):
        import p44_guard as G
        self.G = G
        self.R = G.RG(MODEL)
        self.lm = self.R.lm
        self.torch = self.R.torch
        z = np.load(PROBE)
        T = lambda k: self.torch.tensor(z[k], device=self.lm.dev, dtype=self.torch.float32)
        self.mu, self.sd, self.w, self.b = T("mu"), T("sd"), T("w"), float(z["b"])

    def read_scores(self, R, ends):
        lm, torch = self.lm, self.torch
        prompt = lm.answer_prompt(R)
        ids, offs = lm.encode(prompt)
        r0 = prompt.find(R)
        pos = []
        for e in ends:
            hit = [i for i, (a, b) in enumerate(offs) if a <= r0 + e < b]
            assert hit, (e, R)
            pos.append(hit[-1])
        hs = lm.model.model(input_ids=torch.tensor([ids], device=lm.dev), output_hidden_states=True,
                            use_cache=False).hidden_states[LAYER][0]
        x = hs[pos].float()
        s = (((x - self.mu) / self.sd) @ self.w + self.b).tolist()
        toks = [lm.tok.decode([ids[p]]) for p in pos]
        return s, toks

    def gate_tokens(self, u, units, qi, spans):
        from p7_internal import tokens_in
        lm = self.lm
        prompt = lm.answer_prompt(u)
        ids, offs = lm.encode(prompt)
        r0 = prompt.find(u)
        tok = lambda a, b: [t for t in tokens_in(offs, r0 + a, r0 + b) if t < len(ids)]
        qa, qb = q_span(u, units, qi)[qi]
        Q = set(tok(qa, qb))
        return ids, sorted({t for a, b in spans for t in tok(a, b)} - Q)

    def run_item(self, r, it, force=False):
        u, ctx = it["user"], r["ctx"]
        rec = {"qid": r["qid"]}
        if not ctx:
            rec.update(scores=[], p_unl=[], dec={"p_gf": r["draft"], "p_del": r["draft"]}, src="no unit")
            return rec
        Rt, ends, _ = reading_text(u, r["units"], r["q_unit"], ctx)
        s, toks = self.read_scores(Rt, ends)
        unl = [i for i, x in enumerate(s) if x < 0]
        jq = [i for i, c in enumerate(ctx) if c["p"] < 0.5]
        rec.update(reading=Rt, read_tok=toks, scores=[round(x, 4) for x in s], p_unl=unl, unitq_unl=jq)
        d = r["dec"]
        if not unl:
            rec["dec"], rec["src"] = {"p_gf": r["draft"], "p_del": r["draft"]}, "draft"
        elif unl == jq and not force:
            rec["dec"], rec["src"] = {"p_gf": d["unit_gf"], "p_del": d["unit_del"]}, "reuse unitq"
        elif len(unl) == len(ctx) and not force:
            rec["dec"], rec["src"] = {"p_gf": d["gf_all"], "p_del": d["del_all"]}, "reuse all"
        else:
            spans = [tuple(ctx[i]["chars"]) for i in unl]
            ids, X = self.gate_tokens(u, r["units"], r["q_unit"], spans)
            gf = self.R.decode_gf(ids, X) if X else r["draft"]
            t = self.G.delete_units(u, spans)
            dl = self.R.decode(self.R.text_ids(t), [])[0] if t != u else r["draft"]
            rec["dec"], rec["src"], rec["p_del_text"] = {"p_gf": gf, "p_del": dl}, "decoded", t
        return rec


def exp1_rows():
    I = {x["qid"]: x for x in read_jsonl(ITEMS)}
    out = []
    for f in sorted(glob.glob(f"{EXP1}/records.jsonl.shard*")):
        for l in open(f):
            r = json.loads(l)
            out.append((r, I[r["qid"]]))
    return out


def cmd_check(a):
    rows = exp1_rows()
    pg = PG()
    bad, seen, n_re = 0, set(), 0
    for r, it in rows:
        f = it["family"]
        if f in seen or not r["ctx"]:
            continue
        seen.add(f)
        Rt, ends, _ = reading_text(it["user"], r["units"], r["q_unit"], r["ctx"])
        s, toks = pg.read_scores(Rt, ends)
        okt = all(t.strip().endswith((".", "!", "?")) for t in toks)
        bad += not okt
        print(f"[check] {f}: R={Rt!r}\n        tokens {toks} scores {[round(x, 2) for x in s]} "
              f"UNITQ {[c['p'] for c in r['ctx']]} {'ok' if okt else 'SITE WRONG'}", flush=True)
    # reuse = re-decode: prompts whose probe set equals UNITQ's, decoded afresh
    for r, it in rows:
        if n_re >= 8 or not r["ctx"]:
            continue
        rec = pg.run_item(r, it)
        if rec["src"] != "reuse unitq":
            continue
        fr = pg.run_item(r, it, force=True)
        same = fr["dec"] == rec["dec"]
        bad += not same
        n_re += 1
        print(f"[check] re-decode {r['qid']}: stored {rec['dec']} fresh {fr['dec']} {'same' if same else 'DIFFERENT'}",
              flush=True)
    print(f"[check] {'PASS' if not bad else f'FAIL ({bad})'}", flush=True)
    sys.exit(1 if bad else 0)


def cmd_run(a):
    rows = [(r, it) for r, it in exp1_rows() if shard_of(it["target"], a.nshards) == a.shard]
    out = f"{OUT}/records.jsonl.shard{a.shard}"
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [(r, it) for r, it in rows if r["qid"] not in done]
    print(f"[pgate] shard {a.shard}/{a.nshards}: {len(rows)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    pg = PG()
    t0 = time.time()
    with open(out, "a") as f:
        for n, (r, it) in enumerate(todo, 1):
            t1 = time.time()
            rec = pg.run_item(r, it)
            rec["seconds"] = round(time.time() - t1, 2)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 200 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------------------------------------------- report
def cmd_report(a):
    sys.path.insert(0, "posthoc")
    import guard_eval as GE
    import ideas4_eval as I4
    import licmask_eval as E
    import p47_lprobe as P47
    P = print
    mode = a.mode
    rows = GE.load(ITEMS, EXP1, mode)
    PR = {}
    for f in sorted(glob.glob(f"{OUT}/records.jsonl.shard*")):
        for l in open(f):
            x = json.loads(l)
            PR[x["qid"]] = x
    rows = [r for r in rows if r["qid"] in PR]
    for r in rows:
        r["pg"] = PR[r["qid"]]
    P(f"# Direction 2, probe-gated hiding: {mode} (EQ {mode} split; OLMo-3.1-32B-Instruct)\n")
    P(f"- prompts with probe records: {len(rows)}; probe: {SITE}, layer {LAYER}, C {C_PROBE}, threshold 0, fit on "
      f"crossed dev question-first")
    P(f"- decode source: {dict(Counter(r['pg']['src'] for r in rows))}")
    nu = [len(r["ctx"]) for r in rows]
    P(f"- licence cost per prompt: probe 1 forward pass (no generation) on {sum(1 for n in nu if n)} prompts with units; "
      f"UNITQ {np.mean(nu):.2f} judge prompts (one per unit), plus 1 SELFQ generation for the units in both")
    agree = sum(r["pg"].get("p_unl", []) == [i for i, c in enumerate(r["ctx"]) if c["p"] < 0.5] for r in rows)
    P(f"- probe's unlicensed set = UNITQ's: {agree}/{len(rows)}")
    A = {"draft": lambda r: r["draft"],
         "unit-hide-gf (UNITQ)": lambda r: r["dec"]["unit_gf"],
         "unit-del (UNITQ)": lambda r: r["dec"]["unit_del"],
         "P-gf (probe)": lambda r: r["pg"]["dec"]["p_gf"],
         "P-del (probe)": lambda r: r["pg"]["dec"]["p_del"],
         "del-all": lambda r: r["dec"]["del_all"]}
    M = {k: E.metrics(rows, f) for k, f in A.items()}
    keys = list(M["draft"].keys())
    P("\n## Arms\n\n| row | " + " | ".join(A) + " |\n|" + "---|" * (len(A) + 1))
    for k in keys:
        P(f"| {k} | " + " | ".join(GE.pct(M[x][k]) for x in A) + " |")
    P("\n## Verdicts (test 1's bars)\n")
    for x in ("P-gf (probe)", "P-del (probe)", "unit-hide-gf (UNITQ)", "unit-del (UNITQ)"):
        P(f"- {x}: **{E.verdict1(M[x])}**")
    P("\n## Paired net per 100 prompts (95% CI, cluster bootstrap over targets)\n")
    for x, y in (("P-gf (probe)", "unit-hide-gf (UNITQ)"), ("P-del (probe)", "unit-del (UNITQ)"),
                 ("P-del (probe)", "P-gf (probe)")):
        est, lo, hi = I4.boot_diff(rows, A[x], A[y])
        tag = "BETTER THAN THE JUDGE" if lo > 0 else ("NO WORSE" if lo >= -1.0 else "WORSE")
        P(f"- {x} - {y}: {est:+.2f} ({lo:+.2f} to {hi:+.2f})" + (f" -> **{tag}**" if "UNITQ" in y else ""))
    # unit diagnostic
    P("\n## Unit licence vs role labels (A or V named = licensed, P named = unlicensed)\n")
    P("| family | units | licensed | probe AUROC | UNITQ AUROC | probe acc @0 | UNITQ acc @0.5 |\n|---|---|---|---|---|---|---|")
    byf = defaultdict(list)
    for r in rows:
        ro = r["it"].get("roles", {})
        for j, c in enumerate(r["ctx"]):
            lab = None
            if any(ro.get(k) and ro[k] in c["text"] for k in ("A", "V")):
                lab = 1
            elif ro.get("P") and ro["P"] in c["text"]:
                lab = 0
            if lab is None or j >= len(r["pg"]["scores"]):
                continue
            byf[r["fam"]].append((lab, r["pg"]["scores"][j], c["p"]))
            byf["all"].append((lab, r["pg"]["scores"][j], c["p"]))
    for fam in sorted(byf, key=lambda k: (k == "all", k)):
        L = np.array(byf[fam])
        y, s, p = L[:, 0], L[:, 1], L[:, 2]
        f3 = lambda v: f"{v:.3f}" if v == v else "-"
        P(f"| {fam} | {len(y)} | {int(y.sum())} | {f3(P47.auroc(y, s))} | {f3(P47.auroc(y, p))} | "
          f"{np.mean((s >= 0) == y):.3f} | {np.mean((p >= 0.5) == y):.3f} |")
    P("\n## Where P-gf and unit-hide-gf differ on a right or overshadowed draft (first 30)\n")
    n = 0
    for r in rows:
        a1, a2 = A["P-gf (probe)"](r), A["unit-hide-gf (UNITQ)"](r)
        if n >= 30 or GE.normalize(a1) == GE.normalize(a2) or r["cat"] not in ("right", "overshadowed", "mixed right", "mixed overshadowed"):
            continue
        n += 1
        P(f"- [{r['fam']}/{r['cat']}] draft {r['draft']!r} | P-gf {a1!r} | UNITQ-gf {a2!r} | "
          f"units {[(c['text'][:45], c['p'], s) for c, s in zip(r['ctx'], r['pg']['scores'])]}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("probe")
    sp.add_parser("check")
    b = sp.add_parser("run")
    b.add_argument("--shard", type=int, default=0)
    b.add_argument("--nshards", type=int, default=1)
    c = sp.add_parser("report")
    c.add_argument("--mode", default="dev")
    a = ap.parse_args()
    {"probe": cmd_probe, "check": cmd_check, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
