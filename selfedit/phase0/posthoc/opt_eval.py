"""Probe-guided attention edit (OPT), first test on Qwen3.5-9B dev (PREREG_M3SQ.md "Probe-guided attention edit").
  python posthoc/opt_eval.py > out_opt/report.md
"""
import glob, json, sys
from collections import Counter
import numpy as np, torch
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, normalize, read_jsonl
from m4fix import rule
from gate_eval import ok, shards, fold_of
from rel_eval import MODELS, load_model, grid, feasible, nfix

LAMS = ("0.25", "1.0", "4.0")
CONDS = ("stated B", "stated E", "implied")
probes = torch.load("out_opt/probes_q9.pt")


def lic_feats(prefix):
    H = {}
    for f in sorted(glob.glob(f"{prefix}.shard*[0-9]")):
        Z = np.load(f + ".npz")["H_ans"]
        for l in open(f):
            x = json.loads(l); H[x["qid"]] = Z[x["h"]][4].astype(np.float32)
    return H


def lp_of(h, fold):
    p = probes[fold]["lp"]
    return float(h @ p["w"].numpy() + p["b"])


rows = load_model(MODELS["Qwen3.5-9B"])
H = {}
for p in ("dev", "dev2", "impdev", "near", "mixed"):
    H.update(lic_feats(f"out_lic/q9/{p}"))
# mixed prompts
I = {x["qid"]: x for x in read_jsonl("out_mixed_dev/items.jsonl")}
RM, BM = shards("out_mixed_dev/q9/results.jsonl"), shards("out_mixed_dev/q9/baseline.jsonl")
for q, r in RM.items():
    if q not in BM:
        continue
    it = I[q]; r = dict(r)
    r.update(user=it["user"], base=BM[q]["baseline"], aliases=it["aliases"], target=it["target"], fold=fold_of(it["target"]),
             fam="MIXED_DEV", c0=ok(r["orig"], it["aliases"]))
    pa = alias_match(r["orig"], it["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
    r["cat"] = "mixed right" if r["c0"] else "mixed overshadowed" if pa else "mixed other wrong"
    r["M4f"] = rule(r, it["user"], "AB")
    rows.append(r)
for r in rows:
    if r["qid"] in H:
        r["lp_own"] = lp_of(H[r["qid"]], r["fold"])          # probe trained on the other fold
        r["lp_in"] = lp_of(H[r["qid"]], 1 - r["fold"])       # in-sample, for threshold choice on the training fold
OPT = {}
for f in glob.glob("out_opt/q9.shard*") + glob.glob("out_opt/mixed_q9.shard*"):
    for l in open(f):
        x = json.loads(l); OPT[x["qid"]] = x
rows = [r for r in rows if r["qid"] in OPT and "lp_own" in r]
for r in rows:
    o = OPT[r["qid"]]
    r["cp0"] = o["cp0"]
    for lam in LAMS:
        ru = o["runs"][lam]
        r[f"opt{lam}"] = ru["ans"] if ru["edited"] else r["orig"]
        r[f"ed{lam}"], r[f"cpf{lam}"], r[f"top{lam}"], r[f"sd{lam}"] = ru["edited"], ru["cp"], ru["top"], ru["sum_d"]

# per-fold choices: M5-LP threshold and OPT lambda, both on the training fold
for f in (0, 1):
    tr, te = [r for r in rows if r["fold"] != f and r["fam"] != "MIXED_DEV"], [r for r in rows if r["fold"] == f]
    best = None
    for t in list(grid([r["lp_in"] for r in tr], 120)) + [np.inf]:
        fire = lambda r, t=t: r["M4f"] and r["lp_in"] < t
        if feasible(tr, fire):
            n = nfix(tr, fire)
            if best is None or n > best[0]:
                best = (n, t)
    for r in te:
        r["M5-LP"] = r["base"] if r["M4f"] and r["lp_own"] < best[1] else r["orig"]
    bl = None
    for lam in LAMS:
        brk = all(sum(not ok(r[f"opt{lam}"], r["aliases"]) for r in tr if r["cat"] == c and r["c0"])
                  <= 0.01 * max(1, sum(r["cat"] == c and r["c0"] for r in tr)) for c in CONDS)
        n = sum(ok(r[f"opt{lam}"], r["aliases"]) for r in tr if r["cat"] == "overshadowed")
        if brk and (bl is None or n > bl[0]):
            bl = (n, lam)
    lam = bl[1] if bl else None
    print(f"- fold {f}: M5-LP threshold {best[1]:.2f}; OPT lambda chosen on the training fold: {lam}")
    for r in te:
        r["OPT"] = r[f"opt{lam}"] if lam else r["orig"]
        r["OPT_lam"] = lam
for r in rows:
    r["draft"], r["M3-SQ"], r["rewrite"] = r["orig"], r.get("M3") or r["orig"], r["base"]
    r["M4-fixed"] = r["base"] if r["M4f"] else r["orig"]

ARMS = ["M3-SQ", "OPT", "OPT 0.25", "OPT 1.0", "OPT 4.0", "rewrite", "M4-fixed", "M5-LP"]
ans = lambda r, a: r[f"opt{a.split()[1]}"] if a.startswith("OPT ") else r[a]
print("\n# Probe-guided attention edit (OPT) vs other arms, Qwen3.5-9B dev, held-out\n")
print("Cells: overshadowed and mixed-overshadowed = fixed; other rows = broken (right drafts made wrong) or changed (unknown).\n")
print("| category | n | " + " | ".join(ARMS) + " |\n|" + "---|" * (len(ARMS) + 2))
res = {}
for cat in ("overshadowed", "right", "coincidence", "stated B", "stated E", "implied", "mixed overshadowed", "mixed right", "mixed other wrong", "unknown target"):
    xs = [r for r in rows if r["cat"] == cat and not (cat == "overshadowed" and r["c0"])]   # fixed = draft wrong, answer right
    if cat in ("overshadowed", "mixed overshadowed", "mixed other wrong"):
        cell = lambda a: sum(ok(ans(r, a), r["aliases"]) for r in xs); lab = "fixed"
    elif cat == "unknown target":
        cell = lambda a: sum(normalize(ans(r, a)) != normalize(r["orig"]) for r in xs); lab = "changed"
    else:
        xs = [r for r in xs if r["c0"]]
        cell = lambda a: sum(not ok(ans(r, a), r["aliases"]) for r in xs); lab = "broken"
    vals = {a: cell(a) for a in ARMS}
    res[cat] = (vals, len(xs))
    print(f"| {cat} ({lab}) | {len(xs)} | " + " | ".join(str(vals[a]) for a in ARMS) + " |")

ed = [r for r in rows if r.get("OPT_lam") and r[f"ed{r['OPT_lam']}"]]
fool = [r for r in ed if r["cp0"] > 0 and r[f"cpf{r['OPT_lam']}"] < 0]
unch = [r for r in fool if normalize(r["OPT"]) == normalize(r["orig"])]
print(f"\n- OPT (selected lambda) edited {len(ed)} of {len(rows)} prompts; mean edit size (tokens fully removed equivalent) "
      f"{np.mean([r[f'sd{r['OPT_lam']}'] for r in ed]) if ed else 0:.2f}")
print(f"- probe-fooling: {len(unch)} of {len(fool)} edited prompts with cp pushed from > 0 to < 0 kept the same answer "
      f"({100 * len(unch) / max(1, len(fool)):.0f}%)")
tops = Counter(t[0].strip().lower() for r in ed for t in r[f"top{r['OPT_lam']}"][:1])
print(f"- most edited tokens (top token per edited prompt): {tops.most_common(15)}")
def on_partner(r):
    P = (r.get("partner") or "").lower()
    return bool(P) and any(t[0].strip().lower() and t[0].strip().lower() in P for t in r[f"top{r['OPT_lam']}"][:1])
ov = [r for r in ed if r["cat"] in ("overshadowed", "mixed overshadowed")]
print(f"- on overshadowed prompts, the most-edited token is part of the partner's name in {sum(on_partner(r) for r in ov)} of {len(ov)}")
ex = [r for r in rows if r["cat"] in ("overshadowed", "mixed overshadowed")][:10]
print("\nExamples (overshadowed):\n" + "\n".join(
    f"- {r['user']!r}: draft {r['orig']!r} -> OPT {r['OPT']!r} (edited {r['top' + r['OPT_lam']] if r.get('OPT_lam') else []}), M3-SQ {r['M3-SQ']!r}" for r in ex))

ovv, n = res["overshadowed"]
rates = {c: res[c][0]["OPT"] / max(1, res[c][1]) for c in ("right", "stated B", "stated E", "implied")}
prom = ovv["OPT"] >= 2 * ovv["M3-SQ"] and ovv["OPT"] >= 0.5 * ovv["M5-LP"] and max(rates.values()) <= 0.02
notu = ovv["OPT"] <= ovv["M3-SQ"] or max(rates.values()) > 0.05
print(f"\n- OPT fixes {ovv['OPT']} vs M3-SQ {ovv['M3-SQ']} and M5-LP {ovv['M5-LP']} (of {n}); OPT break rates "
      + ", ".join(f"{k} {100 * v:.1f}%" for k, v in rates.items()))
print(f"\n**Pre-registered outcome: {'PROMISING' if prom else 'NOT USEFUL' if notu else 'IN BETWEEN'}.**")
