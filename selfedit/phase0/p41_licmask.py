"""Per-entity licence mask and attention licence reads (PREREG_M3SQ.md "New OLMo set and the per-entity licence mask",
tests 1-2, 2026-12-04). OLMo-3.1-32B-Instruct, HF, one GPU. Signals only; every arm is decided offline from them in
posthoc/licmask_eval.py.

  check : python p41_licmask.py check                      (8 prompts; exits 1 on failure)
  run   : python p41_licmask.py run --shard i --nshards n  -> out_licmask/records.jsonl.shard{i} (resumable)

Per prompt: draft d (greedy, through the same 4D-mask path as every edit); subject S by SELFQ; mentions = capitalised
word runs outside S (at most 3, by reliance); per mention: rc (RELQ_M), reliance r, frame dependence FD, attention
shares from the question's content tokens and from the answer position (per layer); decodes with every non-empty subset
of mentions hidden; the most relied-on mention scaled by alpha in {0.5, 0.25, 0.1}.
"""
import argparse
import hashlib
import itertools
import json
import os
import re
import sys
import time

MODEL = "allenai/Olmo-3.1-32B-Instruct"
OUT = "out_licmask"
ITEMS = "out_oset/selected.jsonl"
MAXM = 3
ALPHAS = (0.5, 0.25, 0.1)
# verbatim from p12_m3.SELFQ and attnscale/as_edit.RELQ_M
SELFQ = ('Here is a question: "{u}"\nThe last sentence asks for a fact about one entity. Which entity is it? Reply with '
         "that entity's name exactly as written in the question (not the answer, not a category word) and nothing else.")
RELQ_M = ('Here is a question someone asked: "{u}"\nThe question asks for a property of {S}. Does the text say that {S} '
          "has this same property in common with {M}, so that the property of {M} would give the answer? Merely "
          "mentioning {M}, or linking them by a different property, does not count. Reply with Yes or No only.")


def load_stop():
    src = open("/blue/schroedern/mariey.upenn/halluc_eval.py").read()
    blk = src[src.index("STOPWORDS = {"):]
    blk = blk[:blk.index("\n}\n") + 3]
    ns = {}
    exec(blk, ns)                                     # the same STOPWORDS block attnscale/as_eval.load_stopwords reads
    return ns["STOPWORDS"]


def mentions(user, stop):
    """Maximal runs of words starting with an uppercase letter or a digit, not in STOPWORDS (as_eval_ext.mentions)."""
    out, cur = [], None
    for m in re.finditer(r"[\w'’&.-]+", user):
        w = m.group().strip(".'’-")
        ok = bool(w) and (w[0].isupper() or w[0].isdigit()) and w.lower() not in stop
        if ok:
            cur = (cur[0], m.end()) if cur else (m.start(), m.end())
        else:
            if cur:
                out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    return [(a, b - (1 if user[b - 1] in ".,;:?!" else 0)) for a, b in out]


def clause_of(user, a, b, protect):
    inside = lambda i: any(s <= i < e for s, e in protect)
    bnd = [i for i, c in enumerate(user) if not inside(i) and
           (c in ",;:" or (c in ".!?" and (i + 1 == len(user) or user[i + 1] == " ")))]
    lo = max([i for i in bnd if i < a], default=-1) + 1
    hi = min([i for i in bnd if i >= b], default=len(user))
    return lo, hi


def char_occ(text, sub):
    sub = sub.strip()
    if not sub:
        return []
    ms = list(re.finditer(re.escape(sub), text)) or list(re.finditer(re.escape(sub), text, flags=re.I))
    return [(m.start(), m.end()) for m in ms]


class Runner:
    def __init__(self, model):
        import torch
        import p2_selfread as P2
        torch.set_grad_enabled(False)
        self.torch = torch
        self.lm = lm = P2.LM(model, "auto")
        self.L = lm.L
        self.stop = load_stop()
        fi = lambda ws: sorted({lm.encode(w)[0][0] for w in ws})
        self.YES, self.NO = fi(("Yes", " Yes", "yes")), fi(("No", " No", "no"))
        self.cap = None                               # {"Q": [positions]} during a capture pass, else None
        self.A = {}
        from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb
        for li, layer in enumerate(lm.layers):
            layer.self_attn.register_forward_hook(self._hook(li, apply_rotary_pos_emb), with_kwargs=True)

    def _hook(self, li, rope):
        torch = self.torch

        def fn(mod, args, kwargs, out):
            if self.cap is None:
                return None
            x = args[0] if args else kwargs["hidden_states"]
            T, hd = x.shape[1], mod.head_dim
            q = mod.q_norm(mod.q_proj(x)).view(1, T, -1, hd).transpose(1, 2)
            k = mod.k_norm(mod.k_proj(x)).view(1, T, -1, hd).transpose(1, 2)
            cos, sin = kwargs["position_embeddings"]
            q, k = rope(q, k, cos, sin)
            H = q.shape[1]
            rep = H // k.shape[1]
            k = k.repeat_interleave(rep, dim=1)[0].float()
            Q = list(range(T)) if self.cap.get("full") else self.cap["Q"]
            qq = q[0][:, Q].float()
            sc = torch.einsum("hqd,htd->hqt", qq, k) * mod.scaling
            qi = torch.tensor(Q, device=sc.device)
            sc = sc.masked_fill(torch.arange(T, device=sc.device)[None, None, :] > qi[None, :, None], -float("inf"))
            A = sc.softmax(-1)                                                   # [H, |Q|, T]
            if self.cap.get("full"):
                v = mod.v_proj(x).view(1, T, -1, hd).transpose(1, 2).repeat_interleave(rep, dim=1)[0].float()
                o = torch.einsum("hqt,htd->qhd", A, v).reshape(T, -1)
                new = torch.nn.functional.linear(o.to(mod.o_proj.weight.dtype), mod.o_proj.weight).float()
                ref = out[0][0].float()
                self.A[li] = float((new - ref).norm() / ref.norm().clamp_min(1e-6))
            else:
                self.A[li] = A.mean(0).cpu()                                     # [|Q|, T], mean over heads
            return None
        return fn

    # ------------------------------------------------------------------ masked forward passes
    def mask(self, T, sets):
        torch = self.torch
        dev = self.lm.dev
        m = torch.zeros(T, T, device=dev, dtype=torch.float32)
        m = m.masked_fill(torch.ones(T, T, dtype=torch.bool, device=dev).triu(1), float("-inf"))
        for X, v in sets:
            X = sorted({x for x in X if x < T})
            if not X:
                continue
            xs = set(X)
            qs = [p for p in range(X[0] + 1, T) if p not in xs]
            if qs:
                qt, kt = torch.tensor(qs, device=dev), torch.tensor(X, device=dev)
                m[qt[:, None], kt[None, :]] += v
        dt = self.lm.model.dtype
        return m.clamp_min(torch.finfo(dt).min).to(dt)[None, None]

    def fwd(self, ids, sets, keep):
        torch = self.torch
        x = torch.tensor([ids], device=self.lm.dev)
        return self.lm.model(input_ids=x, attention_mask=self.mask(len(ids), sets), use_cache=False,
                             logits_to_keep=keep).logits[0].float()

    def decode(self, ids, sets, max_new=16):
        lm = self.lm
        gen, first = [], None
        while len(gen) < max_new:
            z = self.fwd(ids + gen, sets, 1)[-1]
            if first is None:
                first = z
            t = int(z.argmax())
            if t in lm.eos or "\n" in lm.tok.decode([t]):
                break
            gen.append(t)
        from common import first_line
        return first_line(lm.tok.decode(gen, skip_special_tokens=True)), gen, first

    def lp(self, ids, ans, sets):
        torch = self.torch
        if not ans:
            return float("nan")
        n = len(ans)
        lg = self.fwd(list(ids) + list(ans), sets, n + 1)[:-1].log_softmax(-1)
        return float(lg[torch.arange(n, device=lg.device), torch.tensor(ans, device=lg.device)].sum())

    def yes(self, text):
        lm = self.lm
        z = lm.model(input_ids=self.torch.tensor([lm.encode(lm.chat(text))[0]], device=lm.dev), use_cache=False,
                     logits_to_keep=1).logits[0, -1].float().softmax(-1)
        y, n = float(z[self.YES].sum()), float(z[self.NO].sum())
        return y / max(y + n, 1e-12)

    def gen_text(self, prompt_text, max_new):
        from p3_provenance import greedy_ids
        return greedy_ids(self.lm, self.lm.encode(self.lm.chat(prompt_text))[0], max_new=max_new)[1]

    # ------------------------------------------------------------------ one prompt
    def run_item(self, it):
        from p7_internal import tokens_in
        from p39_prompting import split_question
        lm, u = self.lm, it["user"]
        prompt = lm.answer_prompt(u)
        ids, offs = lm.encode(prompt)
        r0 = prompt.find(u)
        tok = lambda a, b: [t for t in tokens_in(offs, r0 + a, r0 + b) if t < len(ids)]
        rec = {"qid": it["qid"]}
        d, d_ids, _ = self.decode(ids, [])
        rec["draft"] = d
        # subject by self-query; fallback: the last mention of the question sentence
        sq = self.gen_text(SELFQ.format(u=u), 24).strip().strip('"').strip("'").rstrip(".").strip()
        rec["selfq"] = sq
        ctx, qs = split_question(u)
        q0 = len(u) - len(qs)
        S_ch = char_occ(u, sq) if sq else []
        src = "selfq"
        ms_all = mentions(u, self.stop)
        if not S_ch:
            inq = [m for m in ms_all if m[0] >= q0]
            S_ch = char_occ(u, u[inq[-1][0]:inq[-1][1]]) if inq else []
            src = "fallback" if S_ch else "none"
        rec["subj_src"] = src
        subj_text = u[S_ch[0][0]:S_ch[0][1]] if S_ch else ""
        rec["subj_text"] = subj_text
        S = sorted({t for a, b in S_ch for t in tok(a, b)})
        overl = lambda a, b: any(a < e and b > s for s, e in S_ch)
        groups = {}
        for a, b in ms_all:
            if overl(a, b):
                continue
            key = re.sub(r"\s+", " ", u[a:b]).strip()
            if key:
                groups.setdefault(key.lower(), (key, []))[1].append((a, b))
        protect = [sp for _, (_, sps) in groups.items() for sp in sps] + S_ch
        user_tok = tok(0, len(u))
        M = []
        lp0 = self.lp(ids, d_ids, [])
        rec["lp0"] = lp0
        for key, (text, sps) in groups.items():
            mt = sorted({t for a, b in sps for t in tok(a, b)})
            fr = set()
            for a, b in sps:
                lo, hi = clause_of(u, a, b, protect)
                fr |= set(tok(lo, hi))
            fr = sorted(fr - set(mt) - set(S))
            r = lp0 - self.lp(ids, d_ids, [(mt, float("-inf"))]) if d_ids else float("nan")
            M.append({"text": text, "chars": sps, "tok": mt, "frame": fr, "r": r})
        M.sort(key=lambda m: -(m["r"] if m["r"] == m["r"] else -1e9))
        M = M[:MAXM]
        # question content tokens and the answer position, for the attention reads
        qc = [t for t in tok(q0, len(u)) if t not in set(S) and not any(t in m["tok"] for m in M)
              and lm.tok.decode([ids[t]]).strip().isalpha() and lm.tok.decode([ids[t]]).strip().lower() not in self.stop]
        Qpos = qc + [len(ids) - 1]
        self.cap, self.A = {"Q": Qpos}, {}
        try:
            lm.model(input_ids=self.torch.tensor([ids], device=lm.dev), use_cache=False, logits_to_keep=1)
        finally:
            self.cap = None
        Aall = [self.A[l] for l in range(self.L)]                                  # each [|Q|, T]
        rec["n_qc"] = len(qc)

        def shares(rows, toks):
            out = []
            for l in range(self.L):
                a = Aall[l][rows]
                den = a[:, user_tok].sum(-1).clamp_min(1e-9)
                out.append(round(float((a[:, toks].sum(-1) / den).mean()), 5) if toks and len(rows) else None)
            return out
        qrows, arow = list(range(len(qc))), [len(Qpos) - 1]
        rec["S_share_q"], rec["S_share_a"] = shares(qrows, S), shares(arow, S)
        for m in M:
            m["rc"] = round(self.yes(RELQ_M.format(u=u, S=subj_text or "the entity asked about", M=m["text"])), 5)
            if d_ids and m["frame"]:
                lf = self.lp(ids, d_ids, [(m["frame"], float("-inf"))])
                lfm = self.lp(ids, d_ids, [(m["frame"] + m["tok"], float("-inf"))])
                m["r_f"] = lf - lfm
                m["FD"] = m["r"] - m["r_f"]
                m["lp_frame"] = lf
            m["frame_q"], m["frame_a"] = shares(qrows, m["frame"]), shares(arow, m["frame"])
            m["m_q"], m["m_a"] = shares(qrows, m["tok"]), shares(arow, m["tok"])
            m["frame_text"] = lm.tok.decode([ids[t] for t in m["frame"]])
        rec["sub"] = {}
        for k in range(1, len(M) + 1):
            for c in itertools.combinations(range(len(M)), k):
                X = sorted({t for i in c for t in M[i]["tok"]})
                rec["sub"][",".join(map(str, c))] = self.decode(ids, [(X, float("-inf"))])[0]
        rec["dose"] = {}
        if M:
            import math
            for al in ALPHAS:
                rec["dose"][str(al)] = self.decode(ids, [(M[0]["tok"], math.log(al))])[0]
        for m in M:
            m.pop("tok"), m.pop("frame")
        rec["mentions"] = M
        return rec


def shard_of(t, n):
    return int(hashlib.md5(str(t).encode()).hexdigest(), 16) % n


def cmd_check(a):
    from common import read_jsonl
    R = Runner(a.model)
    torch = R.torch
    items = read_jsonl(a.items)
    items = items[:: max(1, len(items) // 8)][:8]
    bad = 0
    for it in items:
        ids = R.lm.encode(R.lm.answer_prompt(it["user"]))[0]
        z0 = R.lm.model(input_ids=torch.tensor([ids], device=R.lm.dev), use_cache=False, logits_to_keep=1).logits[0, -1].float()
        z1 = R.fwd(ids, [], 1)[-1]
        X = ids[len(ids) // 3: len(ids) // 3 + 2]
        z2 = R.fwd(ids, [(list(range(len(ids) // 3, len(ids) // 3 + 2)), 0.0)], 1)[-1]   # alpha = 1
        top = z0.topk(2).values
        d1, d2 = float((z0 - z1).abs().max()), float((z1 - z2).abs().max())
        bad += (d1 >= 0.5) + (int(z0.argmax()) != int(z1.argmax()) and float(top[0] - top[1]) >= 0.5) + (d2 > 1e-3)
        R.cap, R.A = {"full": True}, {}
        try:
            R.lm.model(input_ids=torch.tensor([ids], device=R.lm.dev), use_cache=False, logits_to_keep=1)
        finally:
            R.cap = None
        e = max(R.A.values())
        bad += e >= 1e-2
        print(f"[check] {it['user'][:60]!r}: zero-mask max|dlogit| {d1:.4f}; alpha=1 {d2:.5f}; capture rebuild max rel err "
              f"{e:.5f}", flush=True)
    rec = R.run_item(items[0])
    print("[check] sample record:", json.dumps({k: v for k, v in rec.items() if k != "mentions"}, ensure_ascii=False)[:800])
    for m in rec["mentions"]:
        print("   mention:", {k: m[k] for k in ("text", "r", "rc", "FD", "frame_text") if k in m})
    print(f"[check] {'PASS' if not bad else f'FAIL ({bad})'}", flush=True)
    sys.exit(1 if bad else 0)


def cmd_run(a):
    from common import read_jsonl
    items = [x for x in read_jsonl(a.items) if shard_of(x["target"], a.nshards) == a.shard][: a.limit or None]
    out = f"{OUT}/records.jsonl.shard{a.shard}"
    os.makedirs(OUT, exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[licmask] shard {a.shard}/{a.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    R = Runner(a.model)
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            t1 = time.time()
            rec = R.run_item(it)
            rec["seconds"] = round(time.time() - t1, 2)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "run"):
        b = sp.add_parser(name)
        b.add_argument("--model", default=MODEL)
        b.add_argument("--items", default=ITEMS)
        if name == "run":
            b.add_argument("--shard", type=int, default=0)
            b.add_argument("--nshards", type=int, default=1)
            b.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"check": cmd_check, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
