"""Experiment 1: bare-answer guard and same-runner deletion (PREREG_M3SQ.md, 2026-12-06). OLMo-3.1-32B-Instruct, HF,
bf16, one GPU. Signals and decodes only; arms are decided offline in posthoc/guard_eval.py.

  check : python p44_guard.py check [--items F]                      (8 prompts; exits 1 on failure)
  run   : python p44_guard.py run --items F --out D --shard i --nshards n [--split S]   (resumable)

Per prompt: draft (greedy, 4D-mask path); subject by SELFQ (fallback: last mention of the question sentence); units
(p42 splitter, amended question-unit rule) and p_u (UNITQ); greedy decodes: mask-all, unit-mask (positions kept),
hide-gf-all, unit-hide-gf (gap-free: later positions shifted down), del-all, unit-del (text rebuilt without the units);
k = 8 samples (T = 1) of del-all, the full prompt and unit-del.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

import p41_licmask as P41
import p42_ideas4 as P42

MODEL = P41.MODEL
NEG = float("-inf")
K = 8
WH = re.compile(r"^\s*(?:(?:in|on|at|for)\s+)?(?:who|what|where|when|which|whose|how)\b", re.I)


def units_q(u, protect):
    """p42 units with the amended question-unit rule. Returns (segs, qi, rule)."""
    segs, _ = P42.units(u, protect)
    if not segs:
        return segs, 0, 4
    q1 = [i for i, (a, b) in enumerate(segs) if P42.QW.match(u[a:b])]
    if q1:
        return segs, q1[-1], 1
    starts = lambda a: (u[:a].rstrip() == "") or u[:a].rstrip()[-1] in ".!?"
    q2 = [i for i, (a, b) in enumerate(segs) if WH.match(u[a:b]) and starts(a)]
    if q2:
        return segs, q2[-1], 2
    q3 = [i for i, (a, b) in enumerate(segs) if WH.match(u[a:b])]
    if q3:
        return segs, q3[-1], 3
    return segs, len(segs) - 1, 4


def delete_units(u, spans):
    """Text with the char spans deleted, plus one adjacent delimiter each; spacing fixed, first letter capitalised."""
    kill = [False] * len(u)
    for a, b in spans:
        for i in range(a, b):
            kill[i] = True
        L = a - 1
        while L >= 0 and u[L].isspace():
            L -= 1
        R = b
        while R < len(u) and u[R].isspace():
            R += 1
        if L >= 0 and u[L] == "(" and R < len(u) and u[R] == ")":
            kill[L] = kill[R] = True
        elif R < len(u) and u[R] in ",;:.!":
            kill[R] = True
        elif L >= 0 and u[L] in ",;:":
            kill[L] = True
    t = "".join(c for c, k in zip(u, kill) if not k)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([?.!,;:)])", r"\1", t)
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"^[,;:.!)\s]+", "", t)
    t = re.sub(r"([,;:])\s*([?.!])", r"\2", t)
    return t[:1].upper() + t[1:] if t else t


def seed_of(*xs):
    return int(hashlib.md5("|".join(map(str, xs)).encode()).hexdigest(), 16) % (2 ** 31)


class RG(P41.Runner):
    def pos(self, T, X):
        X, out, sh = set(X), [], 0
        for p in range(T):
            out.append(p - sh)
            if p in X:
                sh += 1
        return out

    def fwd_gf(self, ids, X, keep):
        torch = self.torch
        x = torch.tensor([ids], device=self.lm.dev)
        pid = torch.tensor([self.pos(len(ids), X)], device=self.lm.dev)
        return self.lm.model(input_ids=x, attention_mask=self.mask(len(ids), [(X, NEG)] if X else []),
                             position_ids=pid, use_cache=False, logits_to_keep=keep).logits[0].float()

    def decode_gf(self, ids, X, max_new=16):
        from common import first_line
        lm, gen = self.lm, []
        while len(gen) < max_new:
            t = int(self.fwd_gf(ids + gen, X, 1)[-1].argmax())
            if t in lm.eos or "\n" in lm.tok.decode([t]):
                break
            gen.append(t)
        return first_line(lm.tok.decode(gen, skip_special_tokens=True))

    def text_ids(self, user):
        return self.lm.encode(self.lm.answer_prompt(user))[0]

    def samples(self, user, key, k=K):
        from common import first_line
        torch, lm = self.torch, self.lm
        ids = self.text_ids(user)
        torch.manual_seed(seed_of("samp", key, user))
        x = torch.tensor([ids] * k, device=lm.dev)
        out = lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=True, temperature=1.0,
                                top_p=1.0, top_k=0, max_new_tokens=16, pad_token_id=lm.tok.pad_token_id or lm.eos[0])
        return [first_line(lm.tok.decode(o[len(ids):], skip_special_tokens=True)) for o in out]

    def subject(self, u):
        from p39_prompting import split_question
        sq = self.gen_text(P41.SELFQ.format(u=u), 24).strip().strip('"').strip("'").rstrip(".").strip()
        ctx, qs = split_question(u)
        q0 = len(u) - len(qs)
        S_ch = P41.char_occ(u, sq) if sq else []
        src = "selfq"
        if not S_ch:
            inq = [m for m in P41.mentions(u, self.stop) if m[0] >= q0]
            S_ch = P41.char_occ(u, u[inq[-1][0]:inq[-1][1]]) if inq else []
            src = "fallback" if S_ch else "none"
        return sq, src, S_ch, (u[S_ch[0][0]:S_ch[0][1]] if S_ch else "")

    def setup(self, it):
        from p7_internal import tokens_in
        lm, u = self.lm, it["user"]
        prompt = lm.answer_prompt(u)
        ids, offs = lm.encode(prompt)
        r0 = prompt.find(u)
        tok = lambda a, b: [t for t in tokens_in(offs, r0 + a, r0 + b) if t < len(ids)]
        sq, src, S_ch, subj = self.subject(u)
        U, qi, rule = units_q(u, S_ch + P41.mentions(u, self.stop))
        Q_tok = set(tok(*U[qi])) if U else set()
        ctx = [{"text": u[a:b], "chars": [a, b], "tok": sorted(set(tok(a, b)) - Q_tok)}
               for i, (a, b) in enumerate(U) if i != qi]
        return ids, tok, sq, src, subj, U, qi, rule, ctx

    def run_item(self, it):
        u = it["user"]
        ids, tok, sq, src, subj, U, qi, rule, C = self.setup(it)
        Sname = subj or "the entity asked about"
        rec = {"qid": it["qid"], "selfq": sq, "subj_src": src, "subj_text": subj,
               "units": [u[a:b] for a, b in U], "q_unit": qi, "q_rule": rule}
        rec["draft"] = self.decode(ids, [])[0]
        for c in C:
            c["p"] = round(self.yes(P42.UNITQ.format(u=u, S=Sname, c=c["text"])), 5)
        allc = sorted({t for c in C for t in c["tok"]})
        unl = [c for c in C if c["p"] < 0.5]
        unl_t = sorted({t for c in unl for t in c["tok"]})
        dec = {}
        dec["mask_all"] = self.decode(ids, [(allc, NEG)])[0] if allc else rec["draft"]
        dec["unit_mask"] = self.decode(ids, [(unl_t, NEG)])[0] if unl_t else rec["draft"]
        dec["gf_all"] = self.decode_gf(ids, allc) if allc else rec["draft"]
        dec["unit_gf"] = (dec["gf_all"] if unl_t == allc else self.decode_gf(ids, unl_t)) if unl_t else rec["draft"]
        t_all = delete_units(u, [tuple(c["chars"]) for c in C]) if C else u
        t_unl = delete_units(u, [tuple(c["chars"]) for c in unl]) if unl else u
        cache = {u: rec["draft"]}
        for t in (t_all, t_unl):
            if t not in cache:
                cache[t] = self.decode(self.text_ids(t), [])[0]
        dec["del_all"], dec["unit_del"] = cache[t_all], cache[t_unl]
        rec["dec"], rec["del_all_text"], rec["unit_del_text"] = dec, t_all, t_unl
        sm = {}
        for t in dict.fromkeys([t_all, u, t_unl]):
            sm[t] = self.samples(t, it["qid"])
        rec["samples"] = {"bare": sm[t_all], "full": sm[u], "unit_del": sm[t_unl]}
        rec["n_hidden_all"], rec["n_hidden_unl"] = len(allc), len(unl_t)
        for c in C:
            c.pop("tok")
        rec["ctx"] = C
        return rec


def shard_of(t, n):
    return int(hashlib.md5(str(t).encode()).hexdigest(), 16) % n


def cmd_check(a):
    from common import read_jsonl
    items = read_jsonl(a.items)
    picks, seen = [], set()
    for x in items:
        k = (x["family"], x.get("template"))
        if x["family"] in ("dist", "inq", "neg", "implied", "mixed", "stated") and k not in seen and len(picks) < 8:
            seen.add(k)
            picks.append(x)
    R = RG(a.model)
    bad = 0
    for it in picks:
        ids, tok, sq, src, subj, U, qi, rule, C = R.setup(it)
        X = sorted({t for c in C for t in c["tok"]})
        if not X:
            print(f"[check] {it['family']}: no context unit; units {[it['user'][x:y] for x, y in U]}", flush=True)
            continue
        z_gf = R.fwd_gf(ids, X, 1)[-1]
        ids2 = [t for i, t in enumerate(ids) if i not in set(X)]
        z_del = R.fwd(ids2, [], 1)[-1]
        e = float((z_gf - z_del).abs().max())
        top2 = z_del.topk(2).values
        same = int(z_gf.argmax()) == int(z_del.argmax()) or float(top2[0] - top2[1]) < 0.5
        bad += (e >= 0.5) + (not same)
        t_all = delete_units(it["user"], [tuple(c["chars"]) for c in C])
        print(f"[check] {it['family']}/{it.get('template')}: q_rule {rule}; units {[it['user'][x:y] for x, y in U]} "
              f"q={qi}; subj {subj!r}; gap-free vs token-deleted max|dlogit| {e:.4f}, argmax same {same}\n"
              f"        del-all text: {t_all!r}", flush=True)
    rec = R.run_item(picks[0])
    if picks[0].get("draft") is not None:
        print(f"[check] draft {rec['draft']!r} vs stored {picks[0]['draft']!r}", flush=True)
    print("[check] sample record:", json.dumps(rec, ensure_ascii=False)[:2000], flush=True)
    print(f"[check] {'PASS' if not bad else f'FAIL ({bad})'}", flush=True)
    sys.exit(1 if bad else 0)


def cmd_run(a):
    from common import read_jsonl
    items = [x for x in read_jsonl(a.items) if shard_of(x["target"], a.nshards) == a.shard
             and (not a.split or x["split"] in a.split.split(","))]
    out = f"{a.out}/records.jsonl.shard{a.shard}"
    os.makedirs(a.out, exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[guard] shard {a.shard}/{a.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    R = RG(a.model)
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
        b.add_argument("--items", default="out_eqset/selected.jsonl")
        if name == "run":
            b.add_argument("--out", default="out_guard")
            b.add_argument("--split", default="")
            b.add_argument("--shard", type=int, default=0)
            b.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    {"check": cmd_check, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
