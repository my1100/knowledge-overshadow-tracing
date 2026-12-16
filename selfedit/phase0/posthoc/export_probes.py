"""Export the 9B contamination and licensing probes per training fold as raw-feature weights, and draw the OPT prompt
sample (PREREG_M3SQ.md "Probe-guided attention edit").  -> out_opt/probes_q9.pt, out_opt/items_q9.jsonl"""
import json, random, sys
import numpy as np, torch
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, read_jsonl
from rel_eval import MODELS, load_model
from license_eval import attach, X
from gate_eval import auroc

LAYERS = [4, 8, 12, 16, 20, 24, 28]
CFG = {"cp": (3, 0.1), "lp": (4, 0.01)}


def fit(Xn, y, lam):
    Xt = torch.tensor(Xn, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-4
    Xs = (Xt - mu) / sd
    w = torch.zeros(Xt.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")
    def clo():
        opt.zero_grad()
        l = torch.nn.functional.binary_cross_entropy_with_logits(Xs @ w + b, yt) + lam * (w ** 2).sum(); l.backward(); return l
    opt.step(clo)
    we = (w.detach() / sd); be = float(b.detach() - (mu * we).sum())
    return we, be


pal = {}
for f in ("out_9b_dev/items.jsonl", "out_9b_dev2/items.jsonl", "out_nearmiss_dev/items.jsonl", "out_implied_dev/items_all.jsonl"):
    for x in read_jsonl(f):
        pal[x["qid"]] = (x.get("p_aliases") or [], x.get("kind"))
sets = MODELS["Qwen3.5-9B"]
rows = attach(load_model(sets), sets)
for r in rows:
    pa, kind = pal.get(r["qid"], ([], None))
    r["con"] = 1 if (kind != "context" and alias_match(r["orig"], pa) and not r["c0"] and not is_non_answer(r["orig"])) else (0 if r["c0"] else None)
out = {}
for f in (0, 1):
    tr, te = [r for r in rows if r["fold"] != f], [r for r in rows if r["fold"] == f]
    out[f] = {}
    for key, (j, lam) in CFG.items():
        lab = "con" if key == "cp" else "lab"
        trk = [r for r in tr if r[lab] is not None]; tek = [r for r in te if r[lab] is not None]
        w, b = fit(X(trk, "ans", j), np.array([r[lab] for r in trk], float), lam)
        s = X(tek, "ans", j) @ w.numpy() + b
        print(f"fold {f} {key}: hidden_states[{LAYERS[j]}], held-out AUROC {auroc(s, [r[lab] for r in tek]):.3f}, "
              f"mean held-out logit pos {s[np.array([r[lab] for r in tek]) == 1].mean():.2f} neg {s[np.array([r[lab] for r in tek]) == 0].mean():.2f}")
        out[f][key] = {"w": w, "b": b, "layer": LAYERS[j]}
torch.save(out, "out_opt/probes_q9.pt")
rng = random.Random(5)
pick = []
for cat, n in (("overshadowed", None), ("right", 300), ("coincidence", None), ("stated B", 200), ("stated E", 200), ("implied", None), ("unknown target", 300)):
    xs = sorted([r for r in rows if r["cat"] == cat], key=lambda r: r["qid"])
    pick += xs if n is None or len(xs) <= n else rng.sample(xs, n)
with open("out_opt/items_q9.jsonl", "w") as fo:
    for r in pick:
        fo.write(json.dumps({"qid": r["qid"], "user": r["user"], "target": r["target"], "fold": r["fold"], "cat": r["cat"],
                             "fam": r["fam"], "subject_span": r.get("subject_span") or ""}, ensure_ascii=False) + "\n")
print(f"sample: {len(pick)} prompts", {c: sum(r['cat'] == c for r in pick) for c in sorted({r['cat'] for r in pick})})
