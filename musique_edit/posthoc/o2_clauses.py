"""GPU: option 2's per-token alpha (lambda 0.3, 1) mapped onto the clause units of the outlier rule. No generation.
  python posthoc/o2_clauses.py run --part i --nparts n ; python posthoc/o2_clauses.py report"""
import argparse, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import m9_olmo_o2heads as M9
import m8_olmo_combo as C8
import m5_olmo_amp as M5
import m3_olmo_e2e as E
OUT = os.path.join(HERE, "out_o2heads", "clauses")
LAMS = (0.3, 1.0)

def run(a):
    os.makedirs(OUT, exist_ok=True)
    items = [x for i, x in enumerate(E.load_items()) if i % a.nparts == a.part]
    out = os.path.join(OUT, f"part{a.part}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    rn = C8.make_runner()
    with open(out, "a") as f:
        for it in items:
            if it["r"]["id"] in done:
                continue
            try:
                M5.units_of(it["r"]["id"])
            except KeyError:          # clause units exist only for the wrong items (and a few others)
                continue
            user, offs, r0, ids, z, reg, regs, cap, subj, src = M9.weights(rn, it)
            UN = M5.unit_tokens(user, it["r"], offs, r0)
            rec = {"id": it["r"]["id"], "base_right": it["base_right"], "n_units": len(UN), "units_tok": [len(u["tok"]) for u in UN], "lam": {}}
            for lam in LAMS:
                al = np.ones(len(ids))
                if len(regs):
                    al[regs] = np.exp(-lam * np.clip(z[regs] - 1, 0, None))
                lg = np.log(np.maximum(al, 1e-300))
                rec["lam"][f"{lam:g}"] = {"tok_edited": int((al < 1).sum()),
                                          "unit_min_logit": [round(float(lg[u["tok"]].min()), 3) for u in UN],
                                          "unit_mean_logit": [round(float(lg[u["tok"]].mean()), 3) for u in UN],
                                          "outside_units_tok_edited": int(sum(1 for t in np.nonzero(al < 1)[0] if all(t not in u["tok"] for u in UN)))}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(it["r"]["id"], flush=True)

def report(a):
    R = [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "part*.jsonl"))) for l in open(f)]
    W = [r for r in R if not r["base_right"]]
    print(f"items {len(R)} ({len(W)} wrong); clauses per item mean {np.mean([r['n_units'] for r in W]):.0f}\n")
    print("Clauses per item (128 wrong), by how strongly option 2 suppresses the clause's most-suppressed token / its average token:\n")
    print("| λ | any token touched | strongest token ≤ −2.3 nats (α ≤ 0.1) | strongest ≤ −10 nats | clause average ≤ −2.3 nats | clause average ≤ −0.5 nats | edited tokens outside clauses |")
    print("|---|---|---|---|---|---|---|")
    for lam in ("0.3", "1"):
        g = lambda fn: np.mean([fn(r["lam"][lam]) for r in W])
        print(f"| {lam} | {g(lambda x: sum(v < 0 for v in x['unit_min_logit'])):.1f} | {g(lambda x: sum(v <= -2.3026 for v in x['unit_min_logit'])):.1f} | "
              f"{g(lambda x: sum(v <= -10 for v in x['unit_min_logit'])):.1f} | {g(lambda x: sum(v <= -2.3026 for v in x['unit_mean_logit'])):.1f} | "
              f"{g(lambda x: sum(v <= -0.5 for v in x['unit_mean_logit'])):.1f} | {g(lambda x: x['outside_units_tok_edited']):.0f} of {g(lambda x: x['tok_edited']):.0f} |")

ap = argparse.ArgumentParser()
sp = ap.add_subparsers(dest="cmd", required=True)
r = sp.add_parser("run"); r.add_argument("--part", type=int, default=0); r.add_argument("--nparts", type=int, default=1)
sp.add_parser("report")
a = ap.parse_args()
{"run": run, "report": report}[a.cmd](a)
