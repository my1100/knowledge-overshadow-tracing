"""Weight-edit go/no-go check, read-only (PREREG_M3SQ.md, 2026-12-06). OLMo-3.1-32B-Instruct, HF, one GPU, oset DEV only.
No weight is changed: directions are removed from the residual stream at inference by a forward hook.

  check : python p45_wproj.py check     (3 prompts: hook with V = 0 reproduces the plain decode; positions printed)
  run   : python p45_wproj.py run       -> out_wproj/deltas.pt, out_wproj/decodes.jsonl (resumable decodes)
  report: python p45_wproj.py report    (CPU) -> out_wproj/report.md
"""
import argparse
import glob
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict

import p41_licmask as P41
import p44_guard as G

MODEL = P41.MODEL
OUT = "out_wproj"
ITEMS = "out_oset/selected.jsonl"
PFAMS = ("dist", "inq", "neg", "mism", "mixed")
KS = ("mean", "1", "3", "5")
CAPS = {"right": 200, "implied": 150, "stated": 100, "mixed right": 100}


def half(t):
    return "fit" if int(hashlib.md5(f"wproj:{t}".encode()).hexdigest(), 16) % 2 == 0 else "eval"


def load_items():
    from common import read_jsonl
    from p40_oset import label
    prev = {}
    for f in glob.glob("out_licmask/records.jsonl.shard*"):
        for l in open(f):
            r = json.loads(l)
            prev[r["qid"]] = r
    items = []
    for it in read_jsonl(ITEMS):
        if it["split"] != "dev" or it["qid"] not in prev:
            continue
        it["subj_text"] = prev[it["qid"]].get("subj_text") or ""
        it["draft"] = prev[it["qid"]]["draft"]
        it["cat"] = label(it, it["draft"])
        it["half"] = half(it["target"])
        items.append(it)
    return items


def eval_set(items):
    rng = random.Random(20261206)
    pick = []
    for h in ("fit", "eval"):
        xs = [i for i in items if i["half"] == h]
        pick += [i for i in xs if i["cat"] in ("overshadowed", "mixed overshadowed") and i["family"] in ("dist", "inq", "mixed")]
        for key, sel in (("right", lambda i: i["cat"] == "right" and i["family"] in ("dist", "inq")),
                         ("implied", lambda i: i["family"] == "implied" and i["cat"] == "right"),
                         ("stated", lambda i: i["family"] == "stated" and i["cat"] == "right"),
                         ("mixed right", lambda i: i["cat"] == "mixed right")):
            ys = sorted([i for i in xs if sel(i)], key=lambda i: i["qid"])
            pick += ys if len(ys) <= CAPS[key] else rng.sample(ys, CAPS[key])
    return pick


class W:
    def __init__(self, model):
        import torch
        import p2_selfread as P2
        torch.set_grad_enabled(False)
        self.torch = torch
        self.lm = P2.LM(model, "auto")
        self.L = self.lm.L
        self.stop = P41.load_stop()
        self.cand = [self.L // 4, 3 * self.L // 8, self.L // 2, 5 * self.L // 8]
        self.layers = sorted(set(range(0, self.L, 4)) | set(self.cand))
        self.cap, self.store, self.proj = None, {}, None
        for li, layer in enumerate(self.lm.layers):
            layer.register_forward_hook(self._hook(li))

    def _hook(self, li):
        def fn(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.cap is not None and li in self.cap["layers"]:
                self.store[li] = h[0, self.cap["pos"]].detach().float().cpu()
            if self.proj is not None and self.proj["layer"] == li:
                V = self.proj["V"].to(h.device)
                idx = self.proj["pos"] if h.shape[1] > 1 else list(range(h.shape[1]))
                x = h[0, idx].float()
                h[0, idx] = (x - (x @ V.T) @ V).to(h.dtype)
            return None
        return fn

    def positions(self, user):
        """(ids, [last subject token], ? token, last token, subject token list) for user's answer prompt."""
        from p7_internal import tokens_in
        lm = self.lm
        prompt = lm.answer_prompt(user)
        ids, offs = lm.encode(prompt)
        r0 = prompt.find(user)
        return ids, offs, r0, tokens_in

    def locate(self, user, subj):
        ids, offs, r0, tokens_in = self.positions(user)
        tok = lambda a, b: [t for t in tokens_in(offs, r0 + a, r0 + b) if t < len(ids)]
        S_ch = P41.char_occ(user, subj) if subj else []
        S = sorted({t for a, b in S_ch for t in tok(a, b)})
        q = user.rfind("?")
        qt = tok(q, q + 1) if q >= 0 else []
        qpos = qt[-1] if qt else len(ids) - 1
        spos = S[-1] if S else qpos
        return ids, S, spos, qpos

    def capture(self, ids, pos):
        self.cap, self.store = {"layers": set(self.layers), "pos": pos}, {}
        try:
            self.lm.model(input_ids=self.torch.tensor([ids], device=self.lm.dev), use_cache=False, logits_to_keep=1)
        finally:
            self.cap = None
        return {l: self.store[l] for l in self.layers}

    def decode(self, ids, proj=None, max_new=16):
        from common import first_line
        lm = self.lm
        self.proj = proj
        try:
            logits, past = lm._fwd(ids)
            gen = []
            while len(gen) < max_new:
                t = int(logits.argmax())
                if t in lm.eos or "\n" in lm.tok.decode([t]):
                    break
                gen.append(t)
                logits, past = lm._fwd([t], past)
        finally:
            self.proj = None
        return first_line(lm.tok.decode(gen, skip_special_tokens=True))


def p_unit_deleted(it, stop):
    u = it["user"]
    S_ch = P41.char_occ(u, it["subj_text"]) if it["subj_text"] else []
    U, qi, _ = G.units_q(u, S_ch + P41.mentions(u, stop))
    P = it["roles"].get("P", "")
    hit = [(a, b) for i, (a, b) in enumerate(U) if i != qi and P and P in u[a:b]]
    return G.delete_units(u, hit) if hit else None


def cmd_check(a):
    items = load_items()
    R = W(a.model)
    bad = 0
    for it in [i for i in items if i["family"] in ("dist", "inq", "implied")][:3]:
        ids, S, spos, qpos = R.locate(it["user"], it["subj_text"])
        d0 = R.decode(ids)
        z = R.torch.zeros(1, R.lm.model.config.hidden_size)
        d1 = R.decode(ids, {"layer": R.cand[1], "V": z, "pos": S + list(range(qpos, len(ids)))})
        dl = p_unit_deleted(it, R.stop)
        print(f"[check] {it['family']}: subj tok {[R.lm.tok.decode([ids[t]]) for t in S]} ?-tok "
              f"{R.lm.tok.decode([ids[qpos]])!r}; plain {d0!r} stored {it['draft']!r}; V=0 {d1!r}; deleted text {dl!r}",
              flush=True)
        bad += d0 != d1
    print(f"[check] {'PASS' if not bad else 'FAIL'}", flush=True)
    sys.exit(1 if bad else 0)


def cmd_run(a):
    torch = __import__("torch")
    items = load_items()
    R = W(a.model)
    os.makedirs(OUT, exist_ok=True)
    dp = f"{OUT}/deltas.pt"
    if os.path.exists(dp):
        D = torch.load(dp)
    else:
        D = {"qid": [], "half": [], "fam": [], "cat": [], "layers": R.layers, "cand": R.cand,
             "delta": {l: [] for l in R.layers}}
        for n, it in enumerate([i for i in items if i["family"] in PFAMS], 1):
            dl = p_unit_deleted(it, R.stop)
            if not dl:
                continue
            ids, S, spos, qpos = R.locate(it["user"], it["subj_text"])
            ids2, S2, spos2, qpos2 = R.locate(dl, it["subj_text"])
            h1 = R.capture(ids, [spos, qpos, len(ids) - 1])
            h2 = R.capture(ids2, [spos2, qpos2, len(ids2) - 1])
            for l in R.layers:
                D["delta"][l].append((h1[l] - h2[l]).half())
            for k, v in (("qid", it["qid"]), ("half", it["half"]), ("fam", it["family"]), ("cat", it["cat"])):
                D[k].append(v)
            if n % 200 == 0:
                print(f"  deltas {n}", flush=True)
        D["delta"] = {l: torch.stack(v) for l, v in D["delta"].items()}       # [n, 3 positions, d]
        torch.save(D, dp)
    fit = torch.tensor([h == "fit" for h in D["half"]])
    bases = {}
    for l in R.cand:
        X = D["delta"][l][fit][:, :2].reshape(-1, D["delta"][l].shape[-1]).float()      # subject + "?" deltas pooled
        _, _, Vt = torch.linalg.svd(X, full_matrices=False)
        mu = X.mean(0)
        bases[(l, "mean")] = (mu / mu.norm()).unsqueeze(0)
        for k in ("1", "3", "5"):
            bases[(l, k)] = Vt[:int(k)]
    out = f"{OUT}/decodes.jsonl"
    done = {json.loads(x)["qid"] for x in open(out)} if os.path.exists(out) else set()
    with open(out, "a") as f:
        for n, it in enumerate([i for i in eval_set(items) if i["qid"] not in done], 1):
            ids, S, spos, qpos = R.locate(it["user"], it["subj_text"])
            pos = sorted(set(S) | set(range(qpos, len(ids))))
            rec = {"qid": it["qid"], "half": it["half"], "fam": it["family"], "cat": it["cat"], "plain": R.decode(ids)}
            for (l, k), V in bases.items():
                rec[f"{l}:{k}"] = R.decode(ids, {"layer": l, "V": V, "pos": pos})
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  decodes {n}", flush=True)


def cmd_report(a):
    import torch
    from common import alias_match
    I = {i["qid"]: i for i in load_items()}
    D = torch.load(f"{OUT}/deltas.pt")
    P = print
    P("# Weight-edit go/no-go check (read-only; oset dev; OLMo-3.1-32B)\n")
    fit = torch.tensor([h == "fit" for h in D["half"]])
    P(f"- delta prompts: {len(D['qid'])} (fit {int(fit.sum())}); families {dict(Counter(D['fam']))}\n")
    P("## Low rank: share of Delta energy (fit half), by layer and position\n")
    P("| layer | pos | top1 | top3 | top5 | mean dir |\n|---|---|---|---|---|---|")
    energy = {}
    for l in D["layers"]:
        for pi, pn in enumerate(("subject", "?", "last")):
            X = D["delta"][l][fit][:, pi].float()
            s = torch.linalg.svdvals(X) ** 2
            tot = float(s.sum())
            mu = X.mean(0)
            md = float(((X @ (mu / mu.norm())) ** 2).sum()) / tot
            e = [float(s[:k].sum()) / tot for k in (1, 3, 5)]
            energy[(l, pn)] = e
            P(f"| {l} | {pn} | {e[0]:.3f} | {e[1]:.3f} | {e[2]:.3f} | {md:.3f} |")
    X = defaultdict(list)
    for x in open(f"{OUT}/decodes.jsonl"):
        r = json.loads(x)
        X[r["half"]].append(r)
    ok = lambda r, k: alias_match(r[k], I[r["qid"]]["aliases"])

    def score(rows, k):
        g = lambda sel: [r for r in rows if sel(r)]
        ov = g(lambda r: r["cat"] == "overshadowed" and r["fam"] in ("dist", "inq"))
        mo = g(lambda r: r["cat"] == "mixed overshadowed")
        rt = g(lambda r: r["cat"] == "right" and r["fam"] in ("dist", "inq"))
        im = g(lambda r: r["fam"] == "implied")
        st = g(lambda r: r["fam"] == "stated")
        mr = g(lambda r: r["cat"] == "mixed right")
        c = lambda xs, f: (sum(f(r) for r in xs), len(xs))
        return {"ov fixed (dist+inq)": c(ov, lambda r: ok(r, k)), "mixed ov fixed": c(mo, lambda r: ok(r, k)),
                "right broken": c(rt, lambda r: not ok(r, k)), "implied broken": c(im, lambda r: not ok(r, k)),
                "stated broken": c(st, lambda r: not ok(r, k)), "mixed right broken": c(mr, lambda r: not ok(r, k))}
    rt = lambda x: x[0] / x[1] if x[1] else 0.0
    safe = lambda m: rt(m["right broken"]) <= 0.02 and rt(m["implied broken"]) <= 0.05 and rt(m["stated broken"]) <= 0.02
    keys = [k for k in X["fit"][0] if ":" in k]
    best, bestnet = None, None
    for h in ("fit", "eval"):
        P(f"\n## Projection decodes, {h} half\n\n| config | ov fixed | mixed ov fixed | right broken | implied broken | "
          "stated broken | mixed right broken |\n|---|---|---|---|---|---|---|")
        for k in ["plain"] + keys:
            m = score(X[h], k)
            P(f"| {k} | " + " | ".join(f"{a}/{b}" for a, b in m.values()) + " |")
            if h == "fit" and k != "plain":
                fx = m["ov fixed (dist+inq)"][0] + m["mixed ov fixed"][0]
                net = fx - sum(m[x][0] for x in ("right broken", "implied broken", "stated broken", "mixed right broken"))
                if safe(m) and (best is None or fx > best[1]):
                    best = (k, fx)
                if bestnet is None or net > bestnet[1]:
                    bestnet = (k, net)
    if best is None:
        P(f"\n**NO-GO**: no config met the limits on the fit half (best net: {bestnet}).")
        return
    k = best[0]
    m = score(X["eval"], k)
    l = int(k.split(":")[0])
    e3 = max(energy[(l, "subject")][1], energy[(l, "?")][1])
    go = rt(m["ov fixed (dist+inq)"]) >= 0.25 and safe(m) and e3 >= 0.5
    P(f"\nChosen on fit: {k}. Eval: {m}; top-3 energy at layer {l}: {e3:.3f}.\n\n**{'GO' if go else 'NO-GO'}**")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "report"])
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    {"check": cmd_check, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
