"""Experiment 1: bare-answer guard and same-runner deletion (PREREG_M3SQ.md, 2026-12-06). CPU only.

  python posthoc/guard_eval.py dev      > out_guard/report_dev.md      (dev choice s* -> out_guard/frozen.json)
  python posthoc/guard_eval.py test     > out_guard/report_test.md     (reads frozen.json; scored once)
  python posthoc/guard_eval.py posthoc  > out_guard_oset/report.md     (oset confirm, same-runner check; not a test)
"""
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, ".")
sys.path.insert(0, "posthoc")
import ideas4_eval as I4  # noqa: E402
import licmask_eval as E  # noqa: E402
from common import alias_match, normalize  # noqa: E402
from m4fix import stated_partial  # noqa: E402
from p40_oset import label  # noqa: E402

ABST = "<ABSTAIN>"
SSTARS = (0.5, 0.625, 0.75, 0.875)
KNOWN_FAMS = ("dist", "inq", "neg", "mism", "stated")
P = print
eq = I4.eq
ok = E.ok
CFG = {"dev": ("out_eqset/selected.jsonl", "out_guard", "dev"),
       "test": ("out_eqset/selected.jsonl", "out_guard", "test"),
       "posthoc": ("out_oset/selected.jsonl", "out_guard_oset", "confirm")}


def load(items_f, out, split):
    I = {}
    for l in open(items_f):
        x = json.loads(l)
        I[x["qid"]] = x
    rows = []
    for f in sorted(glob.glob(f"{out}/records.jsonl.shard*")):
        for l in open(f):
            r = json.loads(l)
            it = I.get(r["qid"])
            if it is None or it["split"] != split:
                continue
            r["it"], r["fam"], r["split"] = it, it["family"], it["split"]
            r["cat"] = label(it, r["draft"])
            r["cat_vllm"] = it.get("cat")
            na, rest = normalize(r["draft"]), it["user"]
            if r.get("subj_text"):
                rest = rest.replace(r["subj_text"], " | ")
            r["stated"] = (bool(na) and f" {na} " in f" {normalize(rest)} ") or \
                stated_partial({"subject_span": r.get("subj_text") or "", "orig": r["draft"]}, it["user"])
            d = r["dec"]
            r["keep"] = eq(r["draft"], d["del_all"])
            sb = r["samples"]["bare"]
            r["stab"] = sum(eq(s, d["del_all"]) for s in sb) / len(sb) if sb else 0.0
            r["no_lic"] = all(c["p"] < 0.5 for c in r["ctx"])
            rows.append(r)
    return rows


def arms(sstar):
    G = lambda r, a: r["draft"] if r["keep"] else a
    B = lambda r, a: r["draft"] if r["stated"] else a

    def GA(r):
        if r["keep"]:
            return r["draft"]
        if r["no_lic"] and r["stab"] < sstar:
            return ABST
        return r["dec"]["unit_del"]
    return {
        "draft": lambda r: r["draft"],
        "unit-mask": lambda r: r["dec"]["unit_mask"],
        "unit-mask + B": lambda r: B(r, r["dec"]["unit_mask"]),
        "unit-hide-gf": lambda r: r["dec"]["unit_gf"],
        "unit-del": lambda r: r["dec"]["unit_del"],
        "mask-all": lambda r: r["dec"]["mask_all"],
        "del-all": lambda r: r["dec"]["del_all"],
        "G-del": lambda r: G(r, r["dec"]["unit_del"]),
        "G-del + B": lambda r: B(r, G(r, r["dec"]["unit_del"])),
        "G-mask": lambda r: G(r, r["dec"]["unit_mask"]),
        "GA-del": GA,
    }


def abst_rows(rows, f):
    right = [r for r in rows if r["cat"] in ("right", "mixed right") or (r["fam"] in ("implied", "stated") and r["cat"] == "right")]
    unk = [r for r in rows if r["fam"] == "dist_unk"]
    wrong = [r for r in rows if r["cat"] in ("other wrong", "wrong", "mixed other wrong", "unknown target")]
    return {"right drafts abstained": (sum(f(r) == ABST for r in right), len(right)),
            "wrong drafts abstained (all families)": (sum(f(r) == ABST for r in wrong), len(wrong)),
            "dist_unk abstained": (sum(f(r) == ABST for r in unk), len(unk)),
            "dist_unk changed, not abstained": (sum(f(r) not in (ABST,) and normalize(f(r)) != normalize(r["draft"])
                                                    for r in unk), len(unk))}


def pct(kn):
    return f"{kn[0]}/{kn[1]} ({100 * kn[0] / kn[1]:.1f}%)" if kn[1] else "-"


def h1(rows):
    P("\n## H1: mask artefact (known targets, dist/inq/neg/mism/stated)\n")
    P("| family | n | del-all right, mask-all wrong | reverse | gf-all right, mask-all wrong | del-all right, gf-all wrong |"
      "\n|---|---|---|---|---|---|")
    tot = Counter()
    for fam in KNOWN_FAMS + ("all",):
        xs = [r for r in rows if r["it"]["known_bare"] and (r["fam"] == fam or (fam == "all" and r["fam"] in KNOWN_FAMS))]
        al = lambda r: r["it"]["aliases"]
        a = sum(ok(r["dec"]["del_all"], al(r)) and not ok(r["dec"]["mask_all"], al(r)) for r in xs)
        b = sum(ok(r["dec"]["mask_all"], al(r)) and not ok(r["dec"]["del_all"], al(r)) for r in xs)
        c = sum(ok(r["dec"]["gf_all"], al(r)) and not ok(r["dec"]["mask_all"], al(r)) for r in xs)
        e = sum(ok(r["dec"]["del_all"], al(r)) and not ok(r["dec"]["gf_all"], al(r)) for r in xs)
        P(f"| {fam} | {len(xs)} | {a} | {b} | {c} | {e} |")
        if fam == "all":
            tot.update(n=len(xs), a=a, b=b)
    art = tot["a"] >= 3 * tot["b"] and tot["n"] and tot["a"] / tot["n"] >= 0.03
    P(f"\n**H1 verdict: {'ARTEFACT' if art else 'NOT SHOWN'}** ({tot['a']} vs {tot['b']} of {tot['n']}; bar: >= 3x the "
      f"reverse and >= 3%).")


def h2(rows):
    agree = sum(eq(r["dec"]["unit_gf"], r["dec"]["unit_del"]) or normalize(r["dec"]["unit_gf"]) == normalize(r["dec"]["unit_del"])
                for r in rows)
    agree_all = sum(eq(r["dec"]["gf_all"], r["dec"]["del_all"]) or normalize(r["dec"]["gf_all"]) == normalize(r["dec"]["del_all"])
                    for r in rows)
    P("\n## H2: gap-free hide vs deletion\n")
    P(f"- unit-hide-gf = unit-del: {pct((agree, len(rows)))}; hide-gf-all = del-all: {pct((agree_all, len(rows)))}")
    P(f"\n**H2 verdict: {'HOLDS' if rows and agree / len(rows) >= 0.95 else 'FAILS'}** (bar >= 95%).")


def margin_of(r, which):
    s = r["samples"][which]
    al, pal = r["it"]["aliases"], r["it"].get("p_aliases") or []
    g = sum(ok(x, al) for x in s)
    p = sum(bool(pal) and alias_match(x, pal) and not ok(x, al) for x in s)
    return (g - p) / len(s) if s else 0.0


def signflip(diffs_by_t, n=10000, seed=3):
    t = [sum(v) / len(v) for v in diffs_by_t.values()]
    if not t:
        return float("nan"), float("nan")
    obs = sum(t) / len(t)
    rng = random.Random(seed)
    hits = 0
    for _ in range(n):
        s = sum(x if rng.random() < 0.5 else -x for x in t) / len(t)
        hits += abs(s) >= abs(obs) - 1e-12
    return obs, (hits + 1) / (n + 1)


def margins(rows):
    P("\n## Margin metric: (gold - partner) / 8 over sampled answers\n")
    P("| family | category | n | draft | unit-del | G-del | G-del - draft (p) | G-del - unit-del (p) |\n|---|---|---|---|---|---|---|---|")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["fam"], r["cat"])].append(r)
    for (fam, cat), xs in sorted(groups.items()):
        if fam == "dist_unk":
            continue
        md = [margin_of(r, "full") for r in xs]
        mu = [margin_of(r, "unit_del") for r in xs]
        mg = [margin_of(r, "full" if r["keep"] else "unit_del") for r in xs]
        d1, d2 = defaultdict(list), defaultdict(list)
        for r, a, b, c in zip(xs, md, mu, mg):
            d1[r["it"]["target"]].append(c - a)
            d2[r["it"]["target"]].append(c - b)
        o1, p1 = signflip(d1)
        o2, p2 = signflip(d2)
        m = lambda v: sum(v) / len(v)
        P(f"| {fam} | {cat} | {len(xs)} | {m(md):+.3f} | {m(mu):+.3f} | {m(mg):+.3f} | {o1:+.3f} ({p1:.4f}) | {o2:+.3f} ({p2:.4f}) |")


def main(mode):
    items_f, out, split = CFG[mode]
    rows = load(items_f, out, split)
    P(f"# Experiment 1, bare-answer guard and same-runner deletion: {mode} ({split} split of {items_f}; OLMo-3.1-32B)\n")
    P(f"- prompts: {len(rows)}; categories (HF draft): {dict(Counter((r['fam'], r['cat']) for r in rows))}")
    if rows and rows[0].get("cat_vllm") is not None:
        P(f"- HF draft category = vLLM selection category: {sum(r['cat'] == r['cat_vllm'] for r in rows)}/{len(rows)}")
    P(f"- question-unit rule used: {dict(Counter(r['q_rule'] for r in rows))}; subject source: "
      f"{dict(Counter(r['subj_src'] for r in rows))}")
    P(f"- guard keeps the draft: {pct((sum(r['keep'] for r in rows), len(rows)))}")
    fz = f"{out}/frozen.json"
    if mode == "dev":
        P("\n## Dev choice: s*\n\n| s* | right drafts abstained | dist_unk abstained | wrong abstained |\n|---|---|---|---|")
        best = None
        for s in SSTARS:
            a = abst_rows(rows, arms(s)["GA-del"])
            P(f"| {s} | {pct(a['right drafts abstained'])} | {pct(a['dist_unk abstained'])} | "
              f"{pct(a['wrong drafts abstained (all families)'])} |")
            k = a["right drafts abstained"]
            if k[1] and k[0] / k[1] <= 0.02:
                best = s
        if best is None:
            best = min(SSTARS)
            P(f"\nNo s* met the 2% limit; fallback (not preregistered): the smallest, {best}.")
        json.dump({"sstar": best}, open(fz, "w"))
        P(f"\nChosen s* = {best} -> {fz}")
        sstar = best
    else:
        src = fz if os.path.exists(fz) else "out_guard/frozen.json"
        sstar = json.load(open(src))["sstar"] if os.path.exists(src) else 0.75
        P(f"- s* = {sstar} (from {src if os.path.exists(src) else 'default, no frozen file'})")
    A = arms(sstar)
    M = {k: E.metrics(rows, f) for k, f in A.items()}
    for k, f in A.items():
        M[k].update(abst_rows(rows, f))
    keys = list(M["draft"].keys())
    P("\n## Arms\n\n| row | " + " | ".join(A) + " |\n|" + "---|" * (len(A) + 1))
    for k in keys:
        P(f"| {k} | " + " | ".join(pct(M[a][k]) for a in A) + " |")
    P("\n## Verdicts (test 1's bars)\n")
    for a in ("G-del", "G-del + B", "G-mask", "unit-del", "unit-mask", "GA-del"):
        P(f"- {a}: **{E.verdict1(M[a])}**")
    P("\n## Paired net per 100 prompts (95% CI, cluster bootstrap over targets)\n")
    for a, b in (("G-del", "unit-mask"), ("G-del", "unit-del"), ("G-mask", "unit-mask"), ("unit-del", "unit-mask"),
                 ("G-del + B", "G-del")):
        est, lo, hi = I4.boot_diff(rows, A[a], A[b])
        P(f"- {a} - {b}: {est:+.2f} ({lo:+.2f} to {hi:+.2f})")
    h1(rows)
    h2(rows)
    P("\n## H4: abstention (GA-del)\n")
    for k, v in abst_rows(rows, A["GA-del"]).items():
        P(f"- {k}: {pct(v)}")
    margins(rows)
    P("\n## Guard misses: right drafts G-del breaks\n")
    for r in [r for r in rows if r["cat"] in ("right", "mixed right") and not ok(A["G-del"](r), r["it"]["aliases"])][:25]:
        P(f"- [{r['fam']}] draft {r['draft']!r} -> {A['G-del'](r)!r} | del-all {r['dec']['del_all']!r} | "
          f"units {[(c['text'][:40], c['p']) for c in r['ctx']]}")
    P("\n## Overshadowed prompts G-del leaves unfixed\n")
    for r in [r for r in rows if r["cat"] in ("overshadowed", "mixed overshadowed") and not ok(A["G-del"](r), r["it"]["aliases"])][:30]:
        P(f"- [{r['fam']}] draft {r['draft']!r} -> {A['G-del'](r)!r} | del-all {r['dec']['del_all']!r} (stab {r['stab']:.2f}) | "
          f"units {[(c['text'][:40], c['p']) for c in r['ctx']]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dev")
