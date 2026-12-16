"""Result check (anchor split) of the fresh-set-4 transfer test of M5-LP (licensing probe frozen on all dev; PREREG_M3SQ.md part 2 outcome).
  python posthoc/fresh4_lp.py > out_fresh4/report_lp.md
"""
import glob, hashlib, json, sys
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, read_jsonl, normalize
DEV_ANCH = set()
for _f in ('out_implied_dev/items_all.jsonl', 'out_implied_dev/items.jsonl', 'out_nearmiss_dev/items.jsonl'):
    try: DEV_ANCH |= {normalize(x['partner']) for x in read_jsonl(_f) if x.get('partner')}
    except FileNotFoundError: pass
from m4fix import rule
from gate_eval import auroc, fit_lr
from rel_eval import MODELS, load_model, grid, feasible, nfix
from license_eval import attach, X
from fresh4_eval import shards, boot

CFG = {"Qwen3.5-27B": ("ans", 3, 0.01, "out_fresh4/q27", 0.8933), "Qwen3.5-9B": ("ans", 4, 0.01, "out_fresh4/q9", 0.0676)}
ok = lambda t, al: bool(t) and alias_match(t, al)
items = {x["qid"]: x for x in read_jsonl("out_fresh4/items_all.jsonl")}
print("# Fresh set 4: transfer test of the licensing probe (M5-LP), new wordings\n")
verd = []
for mdl, sets in MODELS.items():
    pos, j, lam, d, trc = CFG[mdl]
    dev = attach(load_model(sets), sets)
    y = np.array([r["lab"] for r in dev], float); Xd = X(dev, pos, j)
    inner = np.array([int(hashlib.md5(f"inner:{r['target']}".encode()).hexdigest()[:8], 16) % 3 for r in dev])
    for k in range(3):
        m = fit_lr(Xd[inner != k], y[inner != k], lam)
        for r, s in zip([r for r, i in zip(dev, inner) if i == k], m(Xd[inner == k])): r["lp"] = float(s)
    best = None
    for t in list(grid([r["lp"] for r in dev], 200)) + [np.inf]:
        fire = lambda r, t=t: r["M4f"] and r["lp"] < t
        if feasible(dev, fire):
            n = nfix(dev, fire)
            if best is None or n > best[0]: best = (n, t)
    tau = best[1]
    probe = fit_lr(Xd, y, lam)
    R, B, RC = shards(f"{d}/results.jsonl"), shards(f"{d}/baseline.jsonl"), shards(f"{d}/rel")
    H = {}
    for f in sorted(glob.glob(d.replace("/q", "/lic/q") + ".shard*[0-9]")):
        A = np.load(f + ".npz")["H_ans"]
        for l in open(f):
            x = json.loads(l); H[x["qid"]] = A[x["h"]][j].astype(np.float32)
    rows = []
    for q, r in R.items():
        if q not in B or q not in H: continue
        it = items[q]
        r = dict(r, user=it["user"], aliases=it["aliases"], target=it["target"], fam=it["family"], rc=RC[q]["rc"], base=B[q]["baseline"])
        r["c0"] = ok(r["orig"], it["aliases"]); r["lp"] = float(probe(H[q][None])[0])
        m4 = rule(r, it["user"], "AB")
        r["ans"] = {"M4-fixed": r["base"] if m4 else r["orig"], "M5": r["base"] if m4 and r["rc"] < trc else r["orig"],
                    "M5-LP": r["base"] if m4 and r["lp"] < tau else r["orig"]}
        solo = r.get("solo") or B[q].get("solo_q")
        over = it["kind"] != "context" and alias_match(r["orig"], it["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
        r["ov"] = over and ok(solo, it["aliases"])
        rows.append(r)
    rng = np.random.default_rng(0)
    fam = lambda f: [r for r in rows if r["fam"] == f]
    imp, nm = fam("F4_implied"), fam("F4_near")
    au = auroc([r["lp"] for r in imp + nm], [1] * len(imp) + [0] * len(nm))
    print(f"## {mdl}\n\n- probe: {pos} prompt, layer #{j}; tau_lp {tau:.3f}; AUROC implied vs near-miss on fresh set 4: {au:.3f} (dev 1.000)")
    print("- flagged as licensed (lp >= tau): " + ", ".join(f"{f} {np.mean([r['lp'] >= tau for r in fam(f)]):.0%}" for f in
          ("F4_implied", "F4_near", "F4_distractor", "F4_inq", "F4_ctx", "F4_eqctx")))
    for k in (0, 1, 2):
        xs = [r for r in imp if items[r["qid"]]["template"] == f"imp{k}"]
        print(f"  - implied wording {k}: flagged {np.mean([r['lp'] >= tau for r in xs]):.0%} of {len(xs)}")
    for lab, sel in (("anchor also a dev anchor", True), ("anchor new", False)):
        seen = lambda r: normalize(items[r["qid"]]["partner"]) in DEV_ANCH
        xi, xn = [r for r in imp if seen(r) == sel], [r for r in nm if seen(r) == sel]
        xc = [r for r in xi if r["c0"]]
        print(f"- SPLIT {lab}: implied n={len(xi)} flagged {np.mean([r['lp'] >= tau for r in xi]):.0%}; near-miss n={len(xn)} flagged "
              f"{np.mean([r['lp'] >= tau for r in xn]):.0%}; AUROC {auroc([r['lp'] for r in xi + xn], [1] * len(xi) + [0] * len(xn)):.3f}; "
              f"M5-LP implied right drafts broken {sum(not ok(r['ans']['M5-LP'], r['aliases']) for r in xc)}/{len(xc)}, "
              f"M4-fixed {sum(not ok(r['ans']['M4-fixed'], r['aliases']) for r in xc)}/{len(xc)}")
    print("\n| method | implied right drafts broken (upper bound) | stated broken | fixes: distractor / in-question / near-miss |\n|---|---|---|---|")
    res = {}
    for m in ("M4-fixed", "M5", "M5-LP"):
        xi = [r for r in imp if r["c0"]]
        bi = sum(not ok(r["ans"][m], r["aliases"]) for r in xi); ub = boot(xi, lambda r: int(not ok(r["ans"][m], r["aliases"])), rng)[1]
        xs = [r for r in fam("F4_ctx") + fam("F4_eqctx") if r["c0"]]
        fx = [sum(ok(r["ans"][m], r["aliases"]) for r in fam(f) if r["ov"]) for f in ("F4_distractor", "F4_inq", "F4_near")]
        print(f"| {m} | {bi}/{len(xi)} ({100 * ub:.1f}%) | {sum(not ok(r['ans'][m], r['aliases']) for r in xs)}/{len(xs)} | {fx[0]} / {fx[1]} / {fx[2]} |")
        res[m] = (bi / max(1, len(xi)), ub, sum(fx))
    v = ("TRANSFERS" if res["M5-LP"][1] < 0.03 and res["M5-LP"][2] >= res["M5"][2] else
         "DOES NOT TRANSFER" if res["M5-LP"][0] >= 0.10 or au < 0.80 else "IN BETWEEN")
    verd.append(v); print(f"\n{mdl}: {v}\n")
print(f"**Pre-registered outcome: {'TRANSFERS' if all(v == 'TRANSFERS' for v in verd) else 'DOES NOT TRANSFER' if 'DOES NOT TRANSFER' in verd else 'IN BETWEEN'}.**")
