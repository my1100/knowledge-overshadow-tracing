"""Does the M2 edit raise the log-probability of the correct answer? (analysis of p9_icp.py results; no new decisions)

For every flagged prompt (M2 edited it), teacher-force each gold alias (up to MAXA, each also with its first letter
capitalized, since PopQA aliases are often lowercase while answers start with a capital) and the model's draft answer
as the assistant's answer, with and without the M2 edit (the chosen span S^ removed from layer 0 for every later
token, exactly as Stage 2 decodes). Unflagged prompts are not edited, so their change is 0 by construction.
S^ is rebuilt by its recorded text and checked against the recorded log p(t* | S^ removed).
Recorded per prompt: log p of the best gold alias (sequence and first token), gold first-token logit and rank,
draft answer log p, and the first-token logit margin gold - draft.

  run    : python p9_lp.py run --results out_icp/results.jsonl --out out_icp/lp.jsonl --shard i --nshards n
  report : python p9_lp.py report --results out_icp_dev/results.jsonl out_icp/results.jsonl --lp out_icp_dev/lp.jsonl out_icp/lp.jsonl --out out_icp/lp.md
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

MAXA = 10


def load(paths):
    rs, seen = [], set()
    for res in paths:
        for i in range(16):
            p = f"{res}.shard{i}"
            if os.path.exists(p):
                for l in open(p):
                    r = json.loads(l)
                    if r["qid"] not in seen:
                        seen.add(r["qid"]); rs.append(r)
    return rs


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from common import normalize, alias_match
    from p7_internal import Tracer, tokens_in
    from p9_icp import build_items, L_REM
    torch.set_grad_enabled(False)
    items = {x["qid"]: x for x in build_items()}
    rs = [r for r in load(args.results) if r["flag"]]
    rs = [r for i, r in enumerate(sorted(rs, key=lambda r: r["qid"])) if i % args.nshards == args.shard]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [r for r in rs if r["qid"] not in done]
    print(f"[lp] shard {args.shard}/{args.nshards}: {len(rs)} flagged prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    tr = Tracer(lm)

    def forward(xx, X):
        if X:
            X = sorted(X)
            tr.mode, tr.blk_src, tr.blk_from, tr.blk_full = "block", X, L_REM, True
            tr.blk_q = [p for p in range(X[0] + 1, len(xx)) if p not in set(X)]
        try:
            return lm.model(input_ids=torch.tensor([xx], device=lm.dev), use_cache=False).logits[0].float()
        finally:
            tr.mode = None

    def score(ids, cont, X):
        lg = forward(ids + cont, X)[len(ids) - 1: len(ids) - 1 + len(cont)]
        lp = lg.log_softmax(-1)
        tok = torch.tensor(cont, device=lg.device)
        return {"seq": float(lp.gather(1, tok[:, None]).sum()), "first": float(lp[0, cont[0]]),
                "logit": float(lg[0, cont[0]]), "rank": int((lg[0] > lg[0, cont[0]]).sum()) + 1}

    with open(out, "a") as f:
        for n, r in enumerate(todo, 1):
            it = items[r["qid"]]
            prompt = lm.answer_prompt(it["user"])
            ids, offs = lm.encode(prompt)
            r0 = prompt.find(it["user"])
            qend = tokens_in(offs, r0 + it["user"].rindex("?"), r0 + it["user"].rindex("?") + 1)[-1]
            reg = [i for i, (s, e) in enumerate(offs) if s >= r0 and i < qend and e > s]
            z0 = forward(ids, None)[-1]
            t_star = int(z0.argmax())
            trial = next(x for x in r["trials"] if x["span"] == r["S"])
            # S^ by its text: every contiguous user window that decodes to it; keep the one reproducing log p(t*|S^ removed)
            wins = [list(range(a, b)) for a in reg for b in range(a + 1, min(a + 25, qend) + 1)
                    if all(x in reg for x in range(a, b)) and lm.tok.decode([ids[x] for x in range(a, b)]) == r["S"]]
            best, err = None, float("inf")
            for w in wins:
                e = abs(float(forward(ids, w)[-1].log_softmax(-1)[t_star]) - trial["lpS"])
                if e < err:
                    best, err = w, e
            rec = {"qid": r["qid"], "t_star_ok": lm.tok.decode([t_star]) == r["t_star"], "n_windows": len(wins),
                   "S_err": err, "S_tok": best}
            if best is not None:
                al, seen = [], set()
                for a in sorted(it["aliases"], key=lambda a: (not alias_match(r["M2"], [a]), not alias_match(r["orig"], [a]), len(a))):
                    na = normalize(a)
                    if na and na not in seen:
                        seen.add(na); al.append(a)
                al = al[:MAXA]
                al = list(dict.fromkeys(v for a in al for v in (a, a[0].upper() + a[1:])))  # PopQA aliases are often lowercase
                gold = {}
                for a in al:
                    cont = lm.tok(a, add_special_tokens=False)["input_ids"]
                    if cont:
                        gold[a] = {"orig": score(ids, cont, None), "edit": score(ids, cont, best)}
                dcont = lm.tok(r["orig"], add_special_tokens=False)["input_ids"]
                rec.update(gold=gold, draft={"orig": score(ids, dcont, None), "edit": score(ids, dcont, best)} if dcont else None)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            if n % 20 == 0:
                print(f"  {n}/{len(todo)}", flush=True)


def cmd_report(args):
    from common import alias_match, is_non_answer
    rs = {r["qid"]: r for r in load(args.results)}
    lp = {x["qid"]: x for x in load(args.lp)}
    ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
    for r in rs.values():
        r["c0"], r["c1"] = ok(r["orig"], r), ok(r["M2"], r)
        if r["kind"] == "natural":
            known = ok(r["solo"], r)
            over = alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
            r["cat"] = "unknown target" if not known else "overshadowed" if over else "right" if r["c0"] else "other wrong"
        elif r["kind"] == "context":
            r["cat"] = f"context {r['cond']}"
        else:
            r["cat"] = {"enriched": "overshadowed"}.get(r["cond"], r["cond"])
        r["out"] = "fixed" if r["c1"] and not r["c0"] else "broken" if r["c0"] and not r["c1"] else "same"
    L = ["# Does the M2 edit raise the log-probability of the correct answer?\n",
         "Teacher-forced log p of the gold answer (best of up to 10 aliases, each also capitalized) and of the model's draft answer, before and "
         "after the M2 edit (S^ removed from layer 0 for all later tokens), on every prompt M2 edited (p9_lp.py). "
         "Unflagged prompts are not edited (change 0). Δ = after − before; medians with [IQR].\n"]
    bad = [x for x in lp.values() if x.get("S_tok") is None or x["S_err"] > 0.05 or not x["t_star_ok"]]
    L.append(f"S^ rebuilt for {len(lp) - len(bad)}/{len(lp)} edited prompts (|Δ log p(t*|S^ removed)| ≤ 0.05 vs the run); "
             f"the rest are excluded.\n")
    q = lambda v: f"{np.median(v):+.2f} [{np.percentile(v, 25):+.2f}, {np.percentile(v, 75):+.2f}]" if len(v) else "–"
    for split in ("dev", "test"):
        L += [f"## {split}\n",
              "| group | outcome | n edited | Δ log p(gold answer) | gold up | Δ log p(gold first token) | gold first-token rank before → after (median) | Δ log p(draft answer) | first-token logit margin gold − draft, before → after (median) |",
              "|---|---|---|---|---|---|---|---|---|"]
        rows = defaultdict(list)
        for x in lp.values():
            if x in bad or not x.get("gold"):
                continue
            r = rs[x["qid"]]
            if r["set"] != split:
                continue
            rows[(r["cat"], r["out"])].append((r, x))
        for (c, o), xs in sorted(rows.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            g0 = [max(v["orig"]["seq"] for v in x["gold"].values()) for _, x in xs]
            g1 = [max(v["edit"]["seq"] for v in x["gold"].values()) for _, x in xs]
            f0 = [max(v["orig"]["first"] for v in x["gold"].values()) for _, x in xs]
            f1 = [max(v["edit"]["first"] for v in x["gold"].values()) for _, x in xs]
            k0 = [min(v["orig"]["rank"] for v in x["gold"].values()) for _, x in xs]
            k1 = [min(v["edit"]["rank"] for v in x["gold"].values()) for _, x in xs]
            dd = [x["draft"]["edit"]["seq"] - x["draft"]["orig"]["seq"] for _, x in xs if x["draft"]]
            m0 = [max(v["orig"]["logit"] for v in x["gold"].values()) - x["draft"]["orig"]["logit"] for _, x in xs if x["draft"]]
            m1 = [max(v["edit"]["logit"] for v in x["gold"].values()) - x["draft"]["edit"]["logit"] for _, x in xs if x["draft"]]
            dg = np.array(g1) - np.array(g0)
            L.append(f"| {c} | {o} | {len(xs)} | {q(dg)} | {int((dg > 0).sum())}/{len(xs)} | {q(np.array(f1) - np.array(f0))} | "
                     f"{np.median(k0):.0f} → {np.median(k1):.0f} | {q(dd)} | {np.median(m0):+.2f} → {np.median(m1):+.2f} |")
        L.append("")
        for c in ("overshadowed", "right", "context B", "context E", "context F"):
            n = sum(r["set"] == split and r["cat"] == c for r in rs.values())
            xs = [(r, x) for (cc, _), v in rows.items() if cc == c for r, x in v]
            if n:
                dg = [max(v["edit"]["seq"] for v in x["gold"].values()) - max(v["orig"]["seq"] for v in x["gold"].values()) for _, x in xs]
                L.append(f"- {c}: {len(xs)}/{n} edited; mean Δ log p(gold) over all {n} = {np.sum(dg) / n:+.3f} nats "
                         f"(edited only: mean {np.mean(dg) if dg else float('nan'):+.2f}).")
        L.append("")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print(f"[lp] wrote {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--results", nargs="+", required=True); a.add_argument("--out", required=True)
    a.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct"); a.add_argument("--device", default="auto")
    a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    a = sp.add_parser("report")
    a.add_argument("--results", nargs="+", required=True); a.add_argument("--lp", nargs="+", required=True)
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
