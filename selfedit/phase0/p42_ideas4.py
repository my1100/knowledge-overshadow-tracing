"""Four ideas (PREREG_M3SQ.md "Four ideas: self-named ignores (23), ghost branch (10), contribution vectors (12), swap
tracking (5)", 2026-12-04). OLMo-3.1-32B-Instruct, HF, one GPU. Signals and decodes only; every arm is decided offline in
posthoc/ideas4_eval.py. Reuses the tests 1-2 records (out_licmask): subject, mentions, rc.

  check : python p42_ideas4.py check                      (6 prompts; exits 1 on failure)
  run   : python p42_ideas4.py run --shard i --nshards n  -> out_ideas4/records.jsonl.shard{i} (resumable)

Per prompt: draft (re-decoded); units (gold-free split at punctuation) and p_u (UNITQ) per context unit; decodes: bare
(all context units hidden), unit-mask (units with p_u < 0.5 hidden), ghost and CCV-unit (branch mixing, k in KS),
CCV-entity over the tests 1-2 mentions (k in KS); S2A: the model's list of things to ignore (IGQ) hidden, and the text
rewrite (S2AT) answered; swaps: each mention replaced by NSWAP same-relation entities, answers recorded.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import defaultdict

import p41_licmask as P41

MODEL = P41.MODEL
OUT = "out_ideas4"
ITEMS = P41.ITEMS
KS = (1, 3)
NSWAP = 3
NEG = float("-inf")
NAN = float("nan")
RELS = ["country", "place of birth", "author", "director", "screenwriter", "producer", "composer", "father", "sport"]
UNITQ = ('Here is a question someone asked: "{u}"\nThe question asks for a property of {S}. Does the part "{c}" give '
         "that property of {S}, either directly or by saying that {S} has it in common with something named there? "
         "Merely mentioning something, or linking them by a different property, does not count. Reply with Yes or No only.")
IGQ = ('Here is a question someone asked: "{u}"\nThe question asks for a property of {S}. List every name or phrase in '
       "the text that should be ignored when answering, because it tells nothing about that property of {S}. Copy each "
       "one exactly as written, one per line. If nothing should be ignored, reply None.")
S2AT = ('Here is a question someone asked: "{u}"\nRewrite it so that it keeps only the information needed to answer it, '
        "and keep the question itself unchanged. Reply with the rewritten text only.")
ABBR = {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "mt", "ft", "co", "vs", "no", "op", "vol", "pt"}
QW = re.compile(r"^\s*(?:(?:in|on|at|for)\s+)?(?:who|what|where|when|which|whose|how)(?:\s+\S+){0,2}?\s+"
                r"(?:is|was|are|were|does|did|do|has|have)\b", re.I)
REL_RX = [("country", r"\bwhat country is\b"), ("place of birth", r"\bwhat city was\b"), ("author", r"\bauthor of\b"),
          ("director", r"\bdirector of\b"), ("screenwriter", r"\bscreenwriter for\b"), ("producer", r"\bproducer of\b"),
          ("composer", r"\bcomposer of\b"), ("father", r"\bfather of\b"), ("sport", r"\bwhat sport does\b")]


def sharpen(p, k):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return p ** k / (p ** k + (1 - p) ** k)


def units(u, protect):
    """Spans of u between unit boundaries (stripped, with a letter) and the index of the question unit."""
    inside = lambda i: any(s <= i < e for s, e in protect)
    cut = []
    for i, c in enumerate(u):
        if inside(i):
            continue
        if c in ",;:()":
            cut.append(i)
        elif c in ".!?" and (i + 1 == len(u) or u[i + 1] == " "):
            m = re.search(r"([^\W\d_]+)\.$", u[:i + 1]) if c == "." else None
            if m and (len(m.group(1)) == 1 or m.group(1).lower() in ABBR) and not QW.match(u[i + 1:]):
                continue
            cut.append(i)
    segs, s = [], 0
    for c in cut + [len(u)]:
        a, b = s, c
        while a < b and u[a].isspace():
            a += 1
        while b > a and u[b - 1].isspace():
            b -= 1
        if any(ch.isalpha() for ch in u[a:b]):
            segs.append((a, b))
        s = c + 1
    qs = [i for i, (a, b) in enumerate(segs) if QW.match(u[a:b])]
    return segs, (qs[-1] if qs else len(segs) - 1)


def occ_w(text, sub):
    """Whole-word occurrences of sub (exact case first, then any case)."""
    sub = sub.strip()
    if not sub:
        return []
    rx = r"(?<!\w)" + re.escape(sub) + r"(?!\w)"
    ms = list(re.finditer(rx, text)) or list(re.finditer(rx, text, flags=re.I))
    return [(m.start(), m.end()) for m in ms]


def parse_list(text, u):
    """IGQ reply -> (items, located char spans, items not found in u)."""
    items, spans, unfound = [], [], []
    for line in text.split("\n"):
        x = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip().strip('"“”‘’\'').strip().rstrip(".,;").strip()
        if not x or re.fullmatch(r"(?i)none\.?|nothing\.?|n/?a", x):
            continue
        items.append(x)
        occ = occ_w(u, x)
        if not occ and x.lower().startswith("the "):
            occ = occ_w(u, x[4:])
        (spans.extend(occ) if occ else unfound.append(x))
    return items, spans, unfound


def swap_pool():
    from common import is_non_answer
    csv.field_size_limit(10 ** 8)
    scr = {}
    for l in open("out_oset/screen.jsonl"):
        x = json.loads(l)
        scr[x["id"]] = x["ans"]
    rows = defaultdict(list)
    for r in csv.DictReader(open("data_context/popQA.tsv"), delimiter="\t"):
        a = scr.get(r["id"])
        if r["prop"] in RELS and a and not is_non_answer(a):
            rows[r["prop"]].append((int(r["s_pop"]), r["subj"], a))
    pool = {}
    for rel, xs in rows.items():
        seen, out = set(), []
        for _, s, a in sorted(xs, key=lambda z: -z[0]):
            if s.lower() not in seen:
                seen.add(s.lower())
                out.append((s, a))
            if len(out) == 200:
                break
        pool[rel] = out
    return pool


def pick_swaps(cands, u, draft, subj, qid):
    from common import alias_match
    eq = lambda x, y: bool(x) and bool(y) and (alias_match(x, [y]) or alias_match(y, [x]))
    rng = random.Random(int(hashlib.md5(f"swap:{qid}".encode()).hexdigest(), 16))
    cands = list(cands)
    rng.shuffle(cands)
    out = []
    for s, a in cands:
        if s.lower() in u.lower() or (subj and s.lower() == subj.lower()) or eq(a, draft):
            continue
        if any(eq(a, b) for _, b in out):
            continue
        out.append((s, a))
        if len(out) == NSWAP:
            break
    return out


def question_rel(qtext):
    return next((n for n, rx in REL_RX if re.search(rx, qtext, re.I)), None)


def load_prev():
    P = {}
    for f in sorted(glob.glob("out_licmask/records.jsonl.shard*")):
        for l in open(f):
            r = json.loads(l)
            P[r["qid"]] = r
    return P


class R4(P41.Runner):
    def __init__(self, model):
        super().__init__(model)
        self.mix = None                                   # (first answer position, weights over the batch) or None
        self.pool = swap_pool()
        for layer in self.lm.layers:
            layer.register_forward_hook(self._mixhook)

    def _mixhook(self, mod, args, out):
        if self.mix is None:
            return None
        h = out[0] if isinstance(out, tuple) else out
        a, w = self.mix
        m = (w.to(h.device)[:, None, None] * h[:, a:].float()).sum(0, keepdim=True)
        h[:, a:] = m.to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def fwd_b(self, ids, branches, keep):
        torch = self.torch
        x = torch.tensor([ids] * len(branches), device=self.lm.dev)
        m = torch.cat([self.mask(len(ids), s) for s in branches], 0)
        return self.lm.model(input_ids=x, attention_mask=m, use_cache=False, logits_to_keep=keep).logits[0].float()

    def logits_mix(self, ids, branches, w):
        self.mix = (len(ids) - 1, self.torch.tensor(w, dtype=self.torch.float32))
        try:
            return self.fwd_b(ids, branches, 1)[-1]
        finally:
            self.mix = None

    def decode_mix(self, ids, branches, w, max_new=16):
        from common import first_line
        lm = self.lm
        self.mix = (len(ids) - 1, self.torch.tensor(w, dtype=self.torch.float32))
        gen = []
        try:
            while len(gen) < max_new:
                t = int(self.fwd_b(ids + gen, branches, 1)[-1].argmax())
                if t in lm.eos or "\n" in lm.tok.decode([t]):
                    break
                gen.append(t)
        finally:
            self.mix = None
        return first_line(lm.tok.decode(gen, skip_special_tokens=True))

    def gen_lines(self, text, max_new):
        lm = self.lm
        logits, past = lm._fwd(lm.encode(lm.chat(text))[0])
        new = []
        while len(new) < max_new:
            t = int(logits.argmax())
            if t in lm.eos:
                break
            new.append(t)
            logits, past = lm._fwd([t], past)
        return lm.tok.decode(new, skip_special_tokens=True).strip()

    def answer(self, user):
        return self.decode(self.lm.encode(self.lm.answer_prompt(user))[0], [])[0]

    def setup(self, it, prev):
        from p7_internal import tokens_in
        lm, u = self.lm, it["user"]
        prompt = lm.answer_prompt(u)
        ids, offs = lm.encode(prompt)
        r0 = prompt.find(u)
        tok = lambda a, b: [t for t in tokens_in(offs, r0 + a, r0 + b) if t < len(ids)]
        subj = prev.get("subj_text") or ""
        S_ch = P41.char_occ(u, subj) if subj else []
        U, qi = units(u, S_ch + P41.mentions(u, self.stop))
        Q_tok = set(tok(*U[qi]))
        ctx = [{"text": u[a:b], "chars": [a, b], "tok": sorted(set(tok(a, b)) - Q_tok)}
               for i, (a, b) in enumerate(U) if i != qi]
        return ids, tok, subj, S_ch, U, qi, Q_tok, ctx

    def run_item(self, it, prev):
        lm, u = self.lm, it["user"]
        ids, tok, subj, S_ch, U, qi, Q_tok, C = self.setup(it, prev)
        S_tok = {t for a, b in S_ch for t in tok(a, b)}
        Sname = subj or "the entity asked about"
        rec = {"qid": it["qid"]}
        d, d_ids, _ = self.decode(ids, [])
        rec["draft"], rec["draft_match"] = d, d == prev["draft"]
        rec["units"], rec["q_unit"] = [u[a:b] for a, b in U], qi
        lp0 = self.lp(ids, d_ids, []) if d_ids else NAN
        cache = {(): d}

        def dec(X):
            key = tuple(sorted(set(X)))
            if key not in cache:
                cache[key] = self.decode(ids, [(list(key), NEG)])[0]
            return cache[key]
        # ---- units: licence, reliance; bare, unit-mask, ghost, CCV-unit
        for c in C:
            c["p"] = round(self.yes(UNITQ.format(u=u, S=Sname, c=c["text"])), 5)
            c["r"] = lp0 - self.lp(ids, d_ids, [(c["tok"], NEG)]) if d_ids and c["tok"] else NAN
        allc = sorted({t for c in C for t in c["tok"]})
        rec["bare"] = dec(allc)
        rec["unit_mask"] = dec([t for c in C if c["p"] < 0.5 for t in c["tok"]])
        rec["ghost"], rec["ccv_unit"] = {}, {}
        lam_g = max([c["p"] for c in C], default=1.0)
        for k in KS:
            if not allc:
                rec["ghost"][str(k)] = rec["ccv_unit"][str(k)] = d
                continue
            lg = sharpen(lam_g, k)
            rec["ghost"][str(k)] = self.decode_mix(ids, [[], [(allc, NEG)]], [lg, 1 - lg])
            cc = [c for c in C if c["tok"]]
            if len(cc) == 1:
                rec["ccv_unit"][str(k)] = rec["ghost"][str(k)]
            else:
                lams = [sharpen(c["p"], k) for c in cc]
                w = [1 - sum(1 - l for l in lams)] + [1 - l for l in lams]
                rec["ccv_unit"][str(k)] = self.decode_mix(ids, [[]] + [[(c["tok"], NEG)] for c in cc], w)
        # ---- CCV over the tests 1-2 mentions
        M = prev["mentions"]
        Mtok = [sorted({t for a, b in m["chars"] for t in tok(a, b)}) for m in M]
        rec["ccv_ent"] = {}
        for k in KS:
            if not M:
                rec["ccv_ent"][str(k)] = d
                continue
            lams = [sharpen(m["rc"], k) for m in M]
            w = [1 - sum(1 - l for l in lams)] + [1 - l for l in lams]
            rec["ccv_ent"][str(k)] = self.decode_mix(ids, [[]] + [[(t, NEG)] for t in Mtok], w)
        # ---- S2A: the model names what to ignore; masking carries it out. Text baseline: its rewrite, answered
        ig = self.gen_lines(IGQ.format(u=u, S=Sname), 48)
        items, spans, unfound = parse_list(ig, u)
        X = sorted({t for a, b in spans for t in tok(a, b)} - S_tok - Q_tok)
        rec["igq"], rec["s2a_items"], rec["s2a_spans"], rec["s2a_unfound"] = ig, items, spans, unfound
        rec["s2a_ntok"] = len(X)
        rec["s2a_mask"] = dec(X)
        rec["s2a_r"] = lp0 - self.lp(ids, d_ids, [(X, NEG)]) if X and d_ids else NAN
        rw = self.gen_lines(S2AT.format(u=u), 96).strip().strip('"“”').strip()
        rec["s2a_rewrite"] = rw
        rec["s2a_text"] = self.answer(rw) if rw else d
        # ---- swaps: each mention replaced by same-relation entities
        rel = question_rel(u[U[qi][0]:U[qi][1]])
        sw = pick_swaps(self.pool.get(rel, []), u, d, subj, it["qid"]) if rel else []
        rec["rel"], rec["swaps"], rec["swap"] = rel, sw, []
        for m in M:
            outs = []
            for s, _ in sw:
                t2 = u
                for x, y in sorted(m["chars"], reverse=True):
                    t2 = t2[:x] + s + t2[y:]
                outs.append(self.answer(t2))
            rec["swap"].append({"text": m["text"], "ans": outs})
        for c in C:
            c.pop("tok")
        rec["ctx"] = C
        return rec


def cmd_check(a):
    from common import read_jsonl
    prev = load_prev()
    items = [x for x in read_jsonl(a.items) if x["qid"] in prev]
    fams = {}
    for x in items:
        fams.setdefault(x["family"], x)
    picks = [fams[f] for f in ("mixed", "inq", "dist", "implied", "neg", "stated") if f in fams]
    R = R4(a.model)
    bad = 0
    for it in picks:
        ids, tok, subj, S_ch, U, qi, Q_tok, C = R.setup(it, prev[it["qid"]])
        allc = sorted({t for c in C for t in c["tok"]})
        z_full, z_bare = R.fwd(ids, [], 1)[-1], R.fwd(ids, [(allc, NEG)], 1)[-1]
        z10 = R.logits_mix(ids, [[], [(allc, NEG)]], [1.0, 0.0])
        z01 = R.logits_mix(ids, [[], [(allc, NEG)]], [0.0, 1.0])
        e1, e2 = float((z10 - z_full).abs().max()), float((z01 - z_bare).abs().max())
        tie = lambda z: float(z.topk(2).values[0] - z.topk(2).values[1]) < 0.5      # as in the tests 1-2 check
        same = ((int(z10.argmax()) == int(z_full.argmax()) or tie(z_full))
                and (int(z01.argmax()) == int(z_bare.argmax()) or tie(z_bare)))
        bad += (e1 >= 0.5) + (e2 >= 0.5) + (not same)
        print(f"[check] {it['family']}: units {[it['user'][x:y] for x, y in U]} q={qi}; mix(1,0) max|dlogit| {e1:.4f}; "
              f"mix(0,1) {e2:.4f}; argmax same {same}", flush=True)
    rec = R.run_item(picks[0], prev[picks[0]["qid"]])
    bad += not rec["draft_match"]
    print("[check] sample record:", json.dumps(rec, ensure_ascii=False)[:1500], flush=True)
    print(f"[check] {'PASS' if not bad else f'FAIL ({bad})'}", flush=True)
    sys.exit(1 if bad else 0)


def cmd_run(a):
    from common import read_jsonl
    prev = load_prev()
    items = [x for x in read_jsonl(a.items) if P41.shard_of(x["target"], a.nshards) == a.shard and x["qid"] in prev]
    out = f"{OUT}/records.jsonl.shard{a.shard}"
    os.makedirs(OUT, exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[ideas4] shard {a.shard}/{a.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    R = R4(a.model)
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            t1 = time.time()
            rec = R.run_item(it, prev[it["qid"]])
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
    a = ap.parse_args()
    {"check": cmd_check, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
