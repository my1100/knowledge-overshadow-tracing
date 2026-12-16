"""OLMo-3.1-32B-Instruct baseline on the 300 MuSiQue step-0 pilot items, no edits (PREREG_MUSIQUE.md, "OLMo-3.1-32B-Instruct
baseline", pre-registered 2026-12-12 before any code or run).

  python m0_olmo.py gen   [--limit N]   # GPU: two greedy passes -> out_m0_olmo/gen.jsonl (resumes)
  python m0_olmo.py score                # CPU: out_m0_olmo/report.md
  python m0_olmo.py selftest             # CPU: tiny random OLMo-3, 2 items, structure only
"""
import argparse
import collections
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE0 = os.environ.get("SELFEDIT_PHASE0", "/blue/schroedern/mariey.upenn/selfedit/phase0")   # override on another cluster
sys.path.insert(0, HERE)
import m0_baseline as m0           # noqa: E402

OUT = os.path.join(HERE, "out_m0_olmo")
MAX_NEW = 64
PASSES = 2


def items():
    ids = json.load(open(os.path.join(HERE, "pilot_ids.json")))
    data = {r["id"]: r for r in m0.load()}
    return [data[i] for i in ids]


def parse(text):
    """First non-empty line, a leading 'Answer:' removed."""
    for line in (text or "").splitlines():
        s = line.strip()
        if s:
            return s[7:].strip() if s.lower().startswith("answer:") else s
    return ""


def greedy(rn, ids, max_new):
    from transformers import DynamicCache
    cache = DynamicCache()
    z = rn._fwd(ids, cache)[-1]
    out = []
    while len(out) < max_new:
        t = int(z.argmax())
        if t in rn.eos:
            break
        out.append(t)
        z = rn._fwd([t], cache)[-1]
    return out


def runner(model=None, tok=None):
    sys.path.insert(0, PHASE0)
    import p56_ascale as A
    if model is None:
        return A.Runner()
    A.register()
    return A.Runner(model=model, tok=tok)


def run(rn, rows, out, limit=0):
    done = set()
    if os.path.exists(out):
        done = {(json.loads(l)["id"], json.loads(l)["pass"]) for l in open(out)}
    todo = [(p, r) for p in range(PASSES) for r in rows if (r["id"], p) not in done][: limit or None]
    print(f"[gen] {len(todo)} to do", flush=True)
    t0 = time.time()
    with open(out, "a") as f:
        for n, (p, r) in enumerate(todo, 1):
            ids = rn.encode(rn.chat(m0.build_prompt(r)))[0]
            gen = greedy(rn, ids, MAX_NEW)
            text = rn.tok.decode(gen, skip_special_tokens=True)
            f.write(json.dumps({"id": r["id"], "pass": p, "hop": m0.hop(r), "prompt_tokens": len(ids), "gen_tokens": len(gen),
                                "text": text, "final": parse(text)}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_gen(a):
    os.makedirs(OUT, exist_ok=True)
    run(runner(), items(), os.path.join(OUT, "gen.jsonl"), a.limit)


def cmd_score(a):
    import ko_suitability as K
    rows = items()
    G = collections.defaultdict(dict)
    for l in open(os.path.join(OUT, "gen.jsonl")):
        g = json.loads(l)
        G[g["id"]][g["pass"]] = g
    L = []
    P = L.append
    P("# OLMo-3.1-32B-Instruct baseline on the MuSiQue step-0 pilot (300 items, no edits)\n")
    P("Pre-registration: PREREG_MUSIQUE.md, \"OLMo-3.1-32B-Instruct baseline\". HF bf16 runner (p56), greedy, 64 tokens.\n")
    rec = []
    for r in rows:
        g0 = G[r["id"]].get(0)
        if g0 is None:
            continue
        golds = K.golds(r)
        ok, inside = m0.correct(g0["final"], golds)
        g1 = G[r["id"]].get(1)
        rec.append({"r": r, "g": g0, "ok": ok, "inside": inside, "contains": ok and not inside,
                    "em": max(float(m0.norm(g0["final"]) == m0.norm(x)) for x in golds),
                    "f1": max(m0.f1(g0["final"], x) for x in golds),
                    "stable": g1 is not None and m0.norm(g1["final"]) == m0.norm(g0["final"]),
                    "multiline": len([s for s in g0["text"].splitlines() if s.strip()]) > 1,
                    "hit_max": g0["gen_tokens"] >= MAX_NEW})
    n = len(rec)
    acc = sum(x["contains"] for x in rec) / n
    verdict = "IN RANGE: MuSiQue stays for OLMo" if 0.40 <= acc <= 0.75 else "OUT OF RANGE: report and propose options"
    P(f"Items {n}. Contains {acc:.3f} -> **{verdict}** (pre-registered range 0.40-0.75).\n")
    P("| group | n | Contains | correct (Contains or inside gold) | EM | F1 | unstable | multi-line | 64 tokens |")
    P("|---|---|---|---|---|---|---|---|---|")
    for hp in ["all"] + sorted({x["g"]["hop"] for x in rec}):
        s = [x for x in rec if hp == "all" or x["g"]["hop"] == hp]
        P(f"| {hp} | {len(s)} | {sum(x['contains'] for x in s)/len(s):.3f} | {sum(x['ok'] for x in s)/len(s):.3f} | "
          f"{sum(x['em'] for x in s)/len(s):.3f} | {sum(x['f1'] for x in s)/len(s):.3f} | {sum(not x['stable'] for x in s)} | "
          f"{sum(x['multiline'] for x in s)} | {sum(x['hit_max'] for x in s)} |")
    pt = sorted(x["g"]["prompt_tokens"] for x in rec)
    P(f"\nPrompt tokens: min {pt[0]}, median {pt[len(pt)//2]}, max {pt[-1]}.\n")
    dev = [x for x in rec if not x["inside"]]
    gdev = set(json.load(open(os.path.join(HERE, "dev_ids.json"))))
    P(f"Drop rule (correct only by the inside-gold clause): {sum(x['inside'] for x in rec)} dropped; OLMo dev = {len(dev)} "
      f"items; overlap with the gpt-oss dev (281): {len({x['r']['id'] for x in dev} & gdev)}.\n")
    with open(os.path.join(OUT, "dev_ids.json"), "w") as f:
        json.dump([x["r"]["id"] for x in dev], f, indent=0)
    # answer types, as ko_suitability on OLMo's dev
    an = [K.analyse(x["r"], {"final": x["g"]["final"], "analysis": "", "hop": x["g"]["hop"]}) for x in dev]
    c = collections.Counter(a["cat"] for a in an)
    P("## Answer types (OLMo dev)\n")
    P(", ".join(f"{k} {c[k]}" for k in ("right", "distractor-source", "relevant-source", "other-wrong")) + ".\n")
    P("| type | n | near miss (F1 >= 0.5 or shared content word) | answer = an earlier hop's answer | distractor names a question / hop entity |")
    P("|---|---|---|---|---|")
    for k in ("distractor-source", "relevant-source", "other-wrong"):
        s = [a for a in an if a["cat"] == k]
        P(f"| {k} | {len(s)} | {sum(a['near'] for a in s)} | {sum(a['bridge'] for a in s)} | "
          f"{sum(a['similar_entity_distractor'] for a in s) if k == 'distractor-source' else '-'} |")
    fam = lambda i: i.split("__")[1].split("_")[-1]
    f = collections.Counter(fam(a["id"]) for a in an)
    P(f"\nFinal-hop families: {len(f)}; items in families of 3 or more: {sum(v for v in f.values() if v >= 3)}.\n")
    P("## The three gpt-oss overshadowing-like items\n")
    keys = ("first mosque", "Olivera Markovi", "Lady Godiva")
    for x in rec:
        if any(k in x["r"]["question"] for k in keys):
            P(f"- {x['r']['question'][:90]} | gold {x['r']['answer']} | OLMo: {x['g']['final']!r} ({'right' if x['ok'] else 'wrong'})")
    P("\n## distractor-source items (for manual reading)\n")
    P("| hop | question | gold | answer | similar-entity distractor | near miss |\n|---|---|---|---|---|---|")
    for a in sorted([a for a in an if a["cat"] == "distractor-source"], key=lambda a: (a["near"], a["hop"])):
        P(f"| {a['hop']} | {a['q'][:80]} | {a['gold'][:28]} | {a['pred'][:28]} | {'; '.join(a['sim_titles'])[:40] or '-'} | "
          f"{'yes' if a['near'] else 'no'} |")
    txt = "\n".join(L)
    open(os.path.join(OUT, "report.md"), "w").write(txt + "\n")
    print(txt)


def cmd_selftest(a):
    sys.path.insert(0, PHASE0)
    import p56_ascale as A
    A.register()
    m, tok = A.tiny_model()
    rn = runner(m, tok)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "selftest.jsonl")
    if os.path.exists(out):
        os.remove(out)
    rows = items()[:2]
    run(rn, rows, out)
    recs = [json.loads(l) for l in open(out)]
    ok = len(recs) == 2 * PASSES and all(r["gen_tokens"] <= MAX_NEW and r["prompt_tokens"] > 500 for r in recs)
    ok &= parse("\n\nAnswer: Paris\nmore") == "Paris" and parse("Rome") == "Rome" and parse("") == ""
    ok &= recs[0]["text"] == recs[2]["text"]                         # pass 0 = pass 1 for the same item (greedy)
    for r in recs:
        print(r["id"], r["pass"], r["prompt_tokens"], r["gen_tokens"], repr(r["final"][:40]))
    print("[selftest] PASS" if ok else "[selftest] FAIL")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen")
    g.add_argument("--limit", type=int, default=0)
    sp.add_parser("score")
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"gen": cmd_gen, "score": cmd_score, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
