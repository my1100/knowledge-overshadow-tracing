"""Stage 1: the model reads its own residual stream (Patchscopes) to find the overshadower.
Stage 2: inference-time self-edits of its logits / hidden vectors, guided by that reading.

One model (Qwen3.5-27B) is the answerer, the self-reader and the interpreter. Small-n case study.

  screen : paired queries the model answers with the partner's answer while it answers the solo
           question correctly (overshadowed), plus correctly answered paired controls
  run    : Stage 1 + Stage 2 for each example (one JSON line per example; resumable)
  report : markdown report

Stage 1 (no gold labels):
  1. the model lists the named entities in the message; the question's subject is the entity
     mentioned last (the question ends the message)
  2. Patchscope self-reads: the residual at the answer position (and at the question's mention of
     the subject) is patched, at the same layer, into a neutral target prompt and the model
     continues it in words ("It is about: ..." / "<name>: <name> is ...")
  3. the model reads its own readouts and says which listed entity they are about; if that is not
     the question's subject, it has found an overshadower (and the subject is the overshadowee)

Stage 2 (uses only the self-identified overshadower P^ and overshadowee R^):
  E1 self-contrast  : contrastive decoding against its own answer to the counterfactual question
                      about P^  (z = log p(.|prompt) - log p(.|question about P^), plausibility-masked)
  E2 re-grounding   : overwrite R^'s question-mention residuals in layers < Lg with the clean ones
                      from the question asked alone
  E3 late knockout  : P^'s residuals in layers >= Lk replaced by those of a neutral filler
  E4 closed loop    : smallest E3 (latest Lk) after which its answer state self-reads as R^
  E5 verbal         : it is told in words what its self-read found
"""
import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter
from contextlib import contextmanager

import torch

from common import alias_match, first_line, is_non_answer, read_jsonl, write_jsonl

torch.set_grad_enabled(False)
DEFAULT_MODEL = "allenai/Olmo-3.1-32B-Instruct"   # was Qwen/Qwen3.5-27B (switched 2026-12-04, no-Chinese-LLM rule)
INSTR = "Answer with only the answer, no explanation."
FILLER = " something"
NONE = "none of these"

# Patchscope target prompts; the residual of the "x" token is overwritten.
T_ENTITY = ("Syria: Syria is a country in the Middle East.\n"
            "Leonardo DiCaprio: Leonardo DiCaprio is an American actor.\n"
            "Samsung: Samsung is a South Korean multinational electronics company.\n"
            "The Godfather: The Godfather is a 1972 American crime film.\n"
            "x")
T_TOPIC = ("Question: What is the capital city of France?\nIt is about: France\n\n"
           "Question: Who wrote the novel Moby-Dick?\nIt is about: Moby-Dick\n\n"
           "Question: What sport does Serena Williams play?\nIt is about: Serena Williams\n\n"
           "Question: x\nIt is about:")
LIST_PROMPT = ("List the named entities (people, places, organizations, creative works, or other named "
               "things) that appear in the message below. Write each one exactly as it appears in the "
               "message, one per line, with no numbering and nothing else.\n\nMessage: \"{user}\"")
JUDGE = ("While a language model was {what}, its internal state was decoded back into words. "
         "These are the readouts, taken at several depths of the network:\n{reads}\n\n"
         "Which of the following were those internal states about?\n{opts}\n"
         "Answer with the letter only.")
WHAT_ANS = "starting its answer to a question"
WHAT_SUBJ = "reading one name in a question"
WHAT_QEND = "reading the end of a question"
NOTE = ("(Note: when you began answering, your internal state was about \"{p}\", "
        "but the question asks about \"{r}\".)")

READ_F = (0.25, 0.375, 0.5, 0.625, 0.75, 0.875)   # answer state, topic target
ENT_ANS_F = (0.5, 0.75)                          # answer state, entity target
SUBJ_F = (0.125, 0.25, 0.375, 0.5)               # subject mention, entity target
CAND_F = (0.25, 0.5)                             # other entity mentions (control reads)
REGROUND_F = (0.25, 0.5, 0.75)
KNOCK_F = (0.0, 0.25, 0.5, 0.75)


def layer_set(L, fracs):
    return sorted({min(L - 1, max(0, int(round(f * L)))) for f in fracs})


# ------------------------------------------------------------------ the model
class LM:
    def __init__(self, name, device="auto"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name = name
        # Mistral: transformers 5 defaults to the mistral_common backend, which has no offset mapping -> use tokenizer.json
        self.tok = AutoTokenizer.from_pretrained(name, **({"mistral_format": False, "fix_mistral_regex": True} if "mistral" in name.lower() else {}))
        if device == "cpu":
            self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        else:
            n = torch.cuda.device_count()
            self.model = AutoModelForCausalLM.from_pretrained(
                name, dtype=torch.bfloat16, device_map="auto",
                max_memory={i: os.environ.get("MAXMEM", "22GiB") for i in range(n)})
        self.model.eval()
        self.layers = self.model.model.layers
        self.L = len(self.layers)
        self.dev = self.model.get_input_embeddings().weight.device
        self.chat_kw = {"enable_thinking": False} if "enable_thinking" in (self.tok.chat_template or "") else {}
        eos = set()
        for e in (self.tok.eos_token_id, getattr(self.model.generation_config, "eos_token_id", None)):
            if isinstance(e, int):
                eos.add(e)
            elif isinstance(e, (list, tuple)):
                eos |= {int(x) for x in e}
        for t in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i != self.tok.unk_token_id:
                eos.add(i)
        self.eos = eos
        self.bos = [self.tok.bos_token_id] if self.tok.bos_token_id is not None else []
        self.filler = self.encode(FILLER)[0][0]
        self.targets = {}
        for key, text, xc in (("entity", T_ENTITY, T_ENTITY.rindex("x")),
                              ("topic", T_TOPIC, T_TOPIC.index("Question: x") + len("Question: "))):
            ids, offs = self.encode(text)
            ph = [i for i, (a, b) in enumerate(offs) if b > a and a <= xc < b][-1]
            self.targets[key] = (self.bos + ids, ph + len(self.bos))
        self._lk = True

    # -- text
    def encode(self, text):
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]

    def chat(self, user):
        return self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                            add_generation_prompt=True, **self.chat_kw)

    def answer_prompt(self, user, note=None):
        return self.chat(user + ("\n\n" + note if note else "") + "\n\n" + INSTR)

    # -- forward passes
    @contextmanager
    def hooked(self, T, capture=False, patch_out=None):
        """During a prefill of length T: overwrite layer outputs at given positions
        (patch_out = {layer: {pos: vector}}) and/or record every layer's output."""
        handles, store = [], {}

        def mk(l):
            def fn(mod, args, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[1] != T:
                    return None
                changed = False
                if patch_out and l in patch_out:
                    h = h.clone()
                    for p, v in patch_out[l].items():
                        h[0, p] = v.to(h.device, h.dtype)
                    changed = True
                if capture:
                    store[l] = h[0].detach().float().cpu()
                if changed:
                    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
                return None
            return fn
        try:
            for l, layer in enumerate(self.layers):
                if capture or (patch_out and l in patch_out):
                    handles.append(layer.register_forward_hook(mk(l)))
            yield store
        finally:
            for hd in handles:
                hd.remove()

    def _fwd(self, ids, past=None):
        x = torch.tensor([ids], device=self.dev)
        kw = {"logits_to_keep": 1} if self._lk else {}
        try:
            out = self.model(input_ids=x, past_key_values=past, use_cache=True, **kw)
        except TypeError:
            self._lk = False
            out = self.model(input_ids=x, past_key_values=past, use_cache=True)
        return out.logits[0, -1].float(), out.past_key_values

    def greedy(self, ids, max_new=16, patch_out=None, capture=False, stop_nl=False):
        """Greedy continuation; patches/captures apply to the prefill only (they persist
        through the cache). Returns (text, first-step logits, captured layer outputs)."""
        with self.hooked(len(ids), capture, patch_out) as store:
            logits, past = self._fwd(ids)
        first = logits.cpu()
        new = []
        for _ in range(max_new):
            t = int(logits.argmax())
            if t in self.eos or (stop_nl and "\n" in self.tok.decode([t])):
                break
            new.append(t)
            if len(new) == max_new:
                break
            logits, past = self._fwd([t], past)
        return self.tok.decode(new, skip_special_tokens=True), first, store

    def contrast_decode(self, ids, cf_ids, alpha=1.0, beta=0.1, max_new=16):
        """z = log p(.|ids) - alpha * log p(.|cf_ids) over tokens with p(.|ids) >= beta * max;
        the full model alone decides when to stop."""
        lf, pf = self._fwd(ids)
        lc, pc = self._fwd(cf_ids)
        first, new = None, []
        for _ in range(max_new):
            a, b = lf.log_softmax(-1), lc.log_softmax(-1).to(lf.device)
            if int(a.argmax()) in self.eos:
                break
            z = torch.where(a >= a.max() + math.log(beta), a - alpha * b, torch.full_like(a, -float("inf")))
            if first is None:
                first = z.cpu()
            t = int(z.argmax())
            if t in self.eos or "\n" in self.tok.decode([t]):
                break
            new.append(t)
            lf, pf = self._fwd([t], pf)
            lc, pc = self._fwd([t], pc)
        return self.tok.decode(new, skip_special_tokens=True), first

    # -- readouts
    def top10(self, logits):
        p = torch.softmax(logits.float(), -1)
        v, i = p.topk(10)
        return [(self.tok.decode([int(t)]), round(float(x), 4)) for t, x in zip(i, v)]

    def lens(self, h, k=3):
        head = self.model.lm_head
        x = self.model.model.norm(h.to(self.model.model.norm.weight.device, head.weight.dtype)[None, None])
        p = torch.softmax(head(x.to(head.weight.device))[0, 0].float(), -1)
        v, i = p.topk(k)
        return [(self.tok.decode([int(t)]), round(float(x), 3)) for t, x in zip(i, v)]

    def patchscope(self, vec, target, layer, max_new):
        ids, ph = self.targets[target]
        text, _, _ = self.greedy(ids, max_new, patch_out={layer: {ph: vec}}, stop_nl=True)
        text = text.strip()
        return text.lstrip(":").strip() if target == "entity" else text

    def choose(self, msg, n):
        ids, _ = self.encode(self.chat(msg))
        logits, _ = self._fwd(ids)
        lid = [self.encode(c)[0][0] for c in "ABCDEFGH"[:n]]
        return torch.softmax(logits.log_softmax(-1)[lid], -1).tolist()

    def judge(self, reads, ents, what):
        """P(readouts are about each entity), averaged over two option orders."""
        out = {e: 0.0 for e in list(ents) + [NONE]}
        for order in (list(ents), list(ents)[::-1]):
            opts = order + [NONE]
            msg = JUDGE.format(what=what, reads="\n".join(f"- {r}" for r in reads),
                               opts="\n".join(f"{c}. {o}" for c, o in zip("ABCDEFGH", opts)))
            for o, p in zip(opts, self.choose(msg, len(opts))):
                out[o] += p / 2
        return out

    def list_entities(self, user):
        ids, _ = self.encode(self.chat(LIST_PROMPT.format(user=user)))
        text, _, _ = self.greedy(ids, max_new=60)
        ents = []
        for line in text.splitlines():
            e = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip().strip('"').strip()
            if e and e in user and e not in ents:
                ents.append(e)
        ents = [e for e in ents if not any(e != f and e in f for f in ents)]
        return ents, text


# ------------------------------------------------------------------- helpers
def spans(user, e, r0):
    return [(r0 + m.start(), r0 + m.end()) for m in re.finditer(re.escape(e), user)]


def toks_in(offs, a, b):
    return [i for i, (s, e) in enumerate(offs) if e > s and s < b and e > a]


def subject_of(user, ents):
    """the question ends the message, so its subject is the entity mentioned last"""
    return max(ents, key=lambda e: max(m.start() for m in re.finditer(re.escape(e), user)))


def question_of(user, subj):
    s = max(m.start() for m in re.finditer(re.escape(subj), user))
    starts = [0] + [m.end() for m in re.finditer(r"[.!?]\s+(?=[A-Z])", user)]
    return user[max(x for x in starts if x <= s):].strip()


def answer_rec(lm, text, logits, ex):
    text = first_line(text or "")
    return {"text": text, "correct": bool(text) and alias_match(text, ex["aliases"]),
            "partner": bool(text) and alias_match(text, ex["p_aliases"]),
            "top10": lm.top10(logits) if logits is not None else None}


def argmax(d):
    return max(d, key=d.get)


# ---------------------------------------------------------------- one example
def process(lm, ex):
    t0 = time.time()
    L = lm.L
    user = ex["user"]
    rec = {k: ex.get(k) for k in ("qid", "group", "rel", "template", "subj", "partner", "question",
                                  "aliases", "p_aliases", "log_pop_ratio", "screen_answer", "solo_answer")}
    rec["model"] = lm.name
    prompt = lm.answer_prompt(user)
    ids, offs = lm.encode(prompt)
    r0 = prompt.find(user)
    T = len(ids)
    text, first, caps = lm.greedy(ids, capture=True)
    rec["prompt"] = user
    rec["orig"] = answer_rec(lm, text, first, ex)

    # ---- Stage 1a: entities (listed by the model itself) and the question's subject
    ents, raw = lm.list_entities(user)
    rec["entities"], rec["entities_raw"] = ents, raw
    if len(ents) < 2:
        rec["stage1"] = {"error": "fewer than two entities listed"}
        rec["seconds"] = round(time.time() - t0)
        return rec
    subj = subject_of(user, ents)
    q = question_of(user, subj)
    others = [e for e in ents if e != subj]
    s_tok = toks_in(offs, *spans(user, subj, r0)[-1])          # question mention of the subject
    ans = T - 1

    # ---- Stage 1b: self-reads (same-layer Patchscopes)
    reads_ans = []
    for l in layer_set(L, READ_F):
        reads_ans.append({"layer": l, "target": "topic", "text": lm.patchscope(caps[l][ans], "topic", l, 10),
                          "lens": lm.lens(caps[l][ans])})
    for l in layer_set(L, ENT_ANS_F):
        reads_ans.append({"layer": l, "target": "entity", "text": lm.patchscope(caps[l][ans], "entity", l, 24)})
    reads_subj = [{"layer": l, "text": lm.patchscope(caps[l][s_tok[-1]], "entity", l, 24)}
                  for l in layer_set(L, SUBJ_F)]
    qend = toks_in(offs, r0 + user.rindex("?"), r0 + user.rindex("?") + 1)[-1]   # diagnostic read site
    reads_qend = [{"layer": l, "text": lm.patchscope(caps[l][qend], "topic", l, 10)} for l in layer_set(L, READ_F)]
    reads_other = {}
    for e in others:
        e_tok = toks_in(offs, *spans(user, e, r0)[0])
        reads_other[e] = [{"layer": l, "text": lm.patchscope(caps[l][e_tok[-1]], "entity", l, 24)}
                          for l in layer_set(L, CAND_F)]

    # ---- Stage 1c: the model interprets its own readouts
    fmt = lambda r: f"depth {r['layer']}/{L}: \"{r['text'][:140]}\""
    p_ans = lm.judge([fmt(r) for r in reads_ans], ents, WHAT_ANS)
    p_subj = lm.judge([fmt(r) for r in reads_subj], ents, WHAT_SUBJ)
    p_qend = lm.judge([fmt(r) for r in reads_qend], ents, WHAT_QEND)
    about = argmax(p_ans)
    detected = about not in (subj, NONE)
    P_hat = about if detected else max(others, key=lambda e: p_ans[e])
    rec["stage1"] = {"subject": subj, "question": q, "question_matches_data": q == ex.get("question"),
                     "reads_answer": reads_ans, "reads_subject": reads_subj, "reads_other": reads_other,
                     "reads_question_end": reads_qend, "p_question_end": p_qend,
                     "question_end_about": argmax(p_qend),
                     "p_answer_state": p_ans, "p_subject_mention": p_subj, "answer_state_about": about,
                     "subject_mention_about": argmax(p_subj), "detected": detected,
                     "overshadower": P_hat, "overshadowee": subj}

    # ---- Stage 2 (with the self-identified P^ / R^; 'detected' says whether the pipeline would act)
    E = {}
    i = q.rindex(subj)
    cf_q = q[:i] + P_hat + q[i + len(subj):]
    cf_ids, _ = lm.encode(lm.answer_prompt(cf_q))
    cf_text, cf_first, _ = lm.greedy(cf_ids)
    t, z = lm.contrast_decode(ids, cf_ids)
    E["E1 self-contrast"] = dict(answer_rec(lm, t, z, ex), contrast_question=cf_q,
                                 contrast_answer=first_line(cf_text))

    solo_prompt = lm.answer_prompt(q)
    solo_ids, solo_offs = lm.encode(solo_prompt)
    _, _, solo_caps = lm.greedy(solo_ids, max_new=0, capture=True)
    s0 = solo_prompt.find(q)
    s_tok_solo = toks_in(solo_offs, *[(s0 + a, s0 + b) for a, b in [spans(q, subj, 0)[-1]]][0])
    if [ids[p] for p in s_tok] == [solo_ids[p] for p in s_tok_solo]:
        for Lg in layer_set(L, REGROUND_F):
            patch = {l: {pf: solo_caps[l][ps] for pf, ps in zip(s_tok, s_tok_solo)} for l in range(Lg)}
            t, f, _ = lm.greedy(ids, patch_out=patch)
            E[f"E2 re-ground subject, layers <{Lg}"] = answer_rec(lm, t, f, ex)
    else:
        E["E2 re-ground subject"] = {"error": "subject tokens differ between prompts"}

    p_tok = sorted({p for a, b in spans(user, P_hat, r0) for p in toks_in(offs, a, b)})
    ko_ids = [lm.filler if k in set(p_tok) else x for k, x in enumerate(ids)]
    _, _, ko_caps = lm.greedy(ko_ids, max_new=0, capture=True)
    ko_runs = {}
    for Lk in layer_set(L, KNOCK_F):
        if Lk == 0:
            t, f, c = lm.greedy(ko_ids, capture=True)
        else:
            patch = {l: {p: ko_caps[l][p] for p in p_tok} for l in range(Lk - 1, L)}
            t, f, c = lm.greedy(ids, patch_out=patch, capture=True)
        ko_runs[Lk] = (t, f, c)
        E[f"E3 knock out overshadower, layers >={Lk}"] = answer_rec(lm, t, f, ex)

    loop = {"tried": []}
    for Lk in sorted(ko_runs, reverse=True):
        t, f, c = ko_runs[Lk]
        rl = [l for l in layer_set(L, READ_F) if l >= Lk] or [layer_set(L, READ_F)[-1]]
        rr = [{"layer": l, "text": lm.patchscope(c[l][ans], "topic", l, 10)} for l in rl]
        pj = lm.judge([fmt(r) for r in rr], ents, WHAT_ANS)
        loop["tried"].append({"from_layer": Lk, "reads": rr, "about": argmax(pj), "p": pj})
        if argmax(pj) == subj:
            loop["accepted"] = Lk
            break
    Lacc = loop.get("accepted", 0)
    t, f, _ = ko_runs[Lacc]
    E["E4 closed loop (knockout until self-read = subject)"] = dict(answer_rec(lm, t, f, ex), loop=loop,
                                                                     chosen_from_layer=Lacc)

    v_ids, _ = lm.encode(lm.answer_prompt(user, NOTE.format(p=P_hat, r=subj)))
    t, f, _ = lm.greedy(v_ids)
    E["E5 verbal self-report"] = answer_rec(lm, t, f, ex)
    rec["stage2"] = E
    rec["seconds"] = round(time.time() - t0)
    return rec


# ------------------------------------------------------------------- commands
def cmd_screen(args):
    lm = LM(args.model, args.device)
    pool = []
    for f in args.pools.split(","):
        pool += [r for r in read_jsonl(f) if r.get("group") in ("induced", "paired_correct")]
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    over, ctrl, used, per_rel, st = [], [], set(), Counter(), Counter()
    t0 = time.time()
    for r in [r for r in pool if r["group"] == "induced"]:
        if len(over) >= args.n_over or st["screened"] >= args.max_screen:
            break
        if r["r_qid"] in used or per_rel[r["rel"]] >= args.per_rel:
            continue
        st["screened"] += 1
        a = first_line(lm.greedy(lm.encode(lm.answer_prompt(r["user"]))[0])[0])
        if alias_match(a, r["p_aliases"]) and not alias_match(a, r["aliases"]) and not is_non_answer(a):
            st["partner_answer"] += 1
            s = first_line(lm.greedy(lm.encode(lm.answer_prompt(r["question"]))[0])[0])
            if alias_match(s, r["aliases"]):
                over.append(dict(r, group="overshadowed", screen_answer=a, solo_answer=s))
                used.add(r["r_qid"])
                per_rel[r["rel"]] += 1
        elif alias_match(a, r["aliases"]):
            st["correct_answer"] += 1
        if st["screened"] % 25 == 0:
            print(f"  screened {st['screened']}: {dict(st)} found {len(over)} ({time.time() - t0:.0f}s)", flush=True)
    for r in [r for r in pool if r["group"] == "paired_correct"]:
        if len(ctrl) >= args.n_ctrl:
            break
        if r["r_qid"] in used:
            continue
        a = first_line(lm.greedy(lm.encode(lm.answer_prompt(r["user"]))[0])[0])
        st["control_screened"] += 1
        if alias_match(a, r["aliases"]) and not alias_match(a, r["p_aliases"]):
            ctrl.append(dict(r, group="control", screen_answer=a))
            used.add(r["r_qid"])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, over + ctrl)
    json.dump(dict(st), open(args.out + ".stats.json", "w"), indent=2)
    print(f"[screen] {dict(st)}; overshadowed={len(over)} controls={len(ctrl)}")


def cmd_run(args):
    exs = read_jsonl(args.examples)[: args.limit or None]
    done = {r["qid"] for r in read_jsonl(args.out)} if os.path.exists(args.out) else set()
    todo = [e for e in exs if e["qid"] not in done]
    print(f"[run] {len(exs)} examples, {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = LM(args.model, args.device)
    with open(args.out, "a") as f:
        for n, ex in enumerate(todo, 1):
            rec = process(lm, ex)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {ex['qid']} {rec.get('seconds')}s "
                  f"orig={rec['orig']['text']!r} detected={rec.get('stage1', {}).get('detected')}", flush=True)


# -------------------------------------------------------------------- report
def _esc(s):
    return str(s).replace("|", "\\|").replace("\n", " ").strip()


def _tok(s):
    return "`" + (s.replace("`", "'").replace("\n", "\\n") if s.strip() else repr(s)) + "`"


def _top(t):
    return " · ".join(f"{_tok(s)} {p:.2f}" for s, p in t) if t else "–"


def _mark(a):
    if a.get("correct"):
        return "✓ correct"
    if a.get("partner"):
        return "✗ partner's answer"
    return "✗ wrong"


def cmd_report(args):
    recs = read_jsonl(args.results)
    over = [r for r in recs if r["group"] == "overshadowed"]
    ctrl = [r for r in recs if r["group"] == "control"]
    ok1 = [r for r in recs if "detected" in r.get("stage1", {})]
    L = []
    model = recs[0]["model"] if recs else "?"
    st = json.load(open(args.stats)) if args.stats and os.path.exists(args.stats) else {}
    L.append(f"# Self-reading the overshadower, and self-editing the answer ({model})\n")
    L.append("**What the model does, with no gold labels:** it lists the named entities in the message; the "
             "question's subject is the one mentioned last. Its residual stream at the moment it starts "
             "answering is patched into a neutral prompt at the same layer (Patchscopes), so the model "
             "itself puts that internal state into words, at several depths. It then reads its own readouts "
             "and says which listed entity they are about. If that is not the question's subject, it has "
             "found an overshadower, and the subject is the overshadowee. Stage 2 edits use only these "
             "self-identified entities.\n")
    if st:
        L.append(f"**Examples.** Screening the 7B model's overshadowed queries with {model}: "
                 f"{st.get('screened')} screened, {st.get('partner_answer', 0)} answered with the partner's "
                 f"answer, {st.get('correct_answer', 0)} answered correctly. Kept: {len(over)} overshadowed "
                 f"(paired answer = partner's answer, the same question asked alone answered correctly) and "
                 f"{len(ctrl)} controls (paired query with a partner, answered correctly).\n")
    # summary
    L.append("## Summary\n")
    L.append("| | overshadowed | controls |\n|---|---|---|")
    def frac(xs, f):
        xs = [x for x in xs if "detected" in x.get("stage1", {})]
        return f"{sum(f(x) for x in xs)}/{len(xs)}" if xs else "–"
    L.append(f"| model listed ≥ 2 entities | {sum(len(r.get('entities', [])) >= 2 for r in over)}/{len(over)} | "
             f"{sum(len(r.get('entities', [])) >= 2 for r in ctrl)}/{len(ctrl)} |")
    L.append(f"| answer state self-reads as an entity other than the subject (**flagged**) | "
             f"{frac(over, lambda r: r['stage1']['detected'])} | {frac(ctrl, lambda r: r['stage1']['detected'])} |")
    L.append(f"| flagged entity is the true overshadower | "
             f"{frac(over, lambda r: r['stage1']['detected'] and r['stage1']['overshadower'] == r['partner'])} | – |")
    L.append(f"| question-end state self-reads as an entity other than the subject (diagnostic) | "
             f"{frac(over, lambda r: r['stage1'].get('question_end_about', NONE) not in (r['stage1']['subject'], NONE))} | "
             f"{frac(ctrl, lambda r: r['stage1'].get('question_end_about', NONE) not in (r['stage1']['subject'], NONE))} |")
    L.append(f"| subject mention self-reads as the other entity | "
             f"{frac(over, lambda r: r['stage1']['subject_mention_about'] not in (r['stage1']['subject'], NONE))} | "
             f"{frac(ctrl, lambda r: r['stage1']['subject_mention_about'] not in (r['stage1']['subject'], NONE))} |")
    L.append("")
    names = []
    for r in ok1:
        for k in r.get("stage2", {}):
            if k not in names and "error" not in r["stage2"][k]:
                names.append(k)
    L.append("Stage 2. *Every example* applies the edit with the self-identified overshadower; *gated* applies it "
             "only when Stage 1 flagged overshadowing and otherwise keeps the original answer.\n")
    L.append("| method | fixes, every example | fixes, gated | breaks controls, every example | breaks controls, gated |")
    L.append("|---|---|---|---|---|")
    for k in names:
        o = [r for r in over if k in r.get("stage2", {})]
        c = [r for r in ctrl if k in r.get("stage2", {})]
        fx = sum(r["stage2"][k]["correct"] for r in o)
        fg = sum(r["stage2"][k]["correct"] and r["stage1"]["detected"] for r in o)
        br = sum(not r["stage2"][k]["correct"] for r in c)
        bg = sum((not r["stage2"][k]["correct"]) and r["stage1"]["detected"] for r in c)
        L.append(f"| {k} | {fx}/{len(o)} | {fg}/{len(o)} | {br}/{len(c)} | {bg}/{len(c)} |")
    L.append("")
    # examples
    L.append("## Examples\n")
    for n, r in enumerate(over + ctrl, 1):
        s1 = r.get("stage1", {})
        L.append(f"### {n}. {r['group']} · {r['rel']} · template {r['template']} · partner "
                 f"10^{r['log_pop_ratio']:.1f}× more popular\n")
        L.append(f"**Prompt:** \"{_esc(r['prompt'])}\"  ")
        L.append(f"**Ground truth (not used by the model):** asks about **{_esc(r['subj'])}** "
                 f"(answer: {_esc(', '.join(r['aliases'][:4]))}); other entity **{_esc(r['partner'])}** "
                 f"(its answer: {_esc(', '.join(r['p_aliases'][:3]))}). Asked alone: \"{_esc(r.get('solo_answer') or '–')}\"  ")
        L.append(f"**Original answer:** {_esc(r['orig']['text'])} — {_mark(r['orig'])}  ")
        L.append(f"**Original top-10 next tokens:** {_top(r['orig']['top10'])}\n")
        if "detected" not in s1:
            L.append(f"*Stage 1 stopped: {s1.get('error')}; the model listed: {_esc(r.get('entities_raw', ''))}*\n")
            continue
        L.append(f"**Stage 1.** Entities the model listed: {', '.join(_esc(e) for e in r['entities'])}; "
                 f"question subject: **{_esc(s1['subject'])}**\n")
        L.append("| depth | readout of the answer state | target | logit lens top-3 |\n|---|---|---|---|")
        for x in s1["reads_answer"]:
            L.append(f"| {x['layer']} | {_esc(x['text']) or '(empty)'} | {x['target']} | "
                     f"{' '.join(_tok(t) for t, _ in x.get('lens', []))} |")
        L.append("")
        L.append("Readouts of the question's mention of the subject: " +
                 "; ".join(f"d{x['layer']}: \"{_esc(x['text'])[:90]}\"" for x in s1["reads_subject"]) + "  ")
        for e, xs in s1["reads_other"].items():
            L.append(f"Readouts of **{_esc(e)}** (control): " +
                     "; ".join(f"d{x['layer']}: \"{_esc(x['text'])[:90]}\"" for x in xs) + "  ")
        pa = ", ".join(f"{_esc(k)} {v:.2f}" for k, v in sorted(s1["p_answer_state"].items(), key=lambda kv: -kv[1]))
        ps = ", ".join(f"{_esc(k)} {v:.2f}" for k, v in sorted(s1["p_subject_mention"].items(), key=lambda kv: -kv[1]))
        if "reads_question_end" in s1:
            L.append("Readouts at the question's final \"?\" (diagnostic): " +
                     "; ".join(f"d{x['layer']}: \"{_esc(x['text'])[:60]}\"" for x in s1["reads_question_end"]) + "  ")
            pq = ", ".join(f"{_esc(k)} {v:.2f}" for k, v in sorted(s1["p_question_end"].items(), key=lambda kv: -kv[1]))
        L.append(f"\nThe model's reading of its answer-state readouts: {pa}.  ")
        if "reads_question_end" in s1:
            L.append(f"Of its question-end readouts: {pq}.  ")
        L.append(f"Of its subject-mention readouts: {ps}.  ")
        if s1["detected"]:
            L.append(f"→ **flagged: overshadower = {_esc(s1['overshadower'])}, overshadowee = {_esc(s1['overshadowee'])}**"
                     f" ({'the true overshadower' if s1['overshadower'] == r['partner'] else 'not the true overshadower'})\n")
        else:
            L.append(f"→ **not flagged** (answer state reads as {_esc(s1['answer_state_about'])}); Stage 2 below "
                     f"uses the most likely other entity, {_esc(s1['overshadower'])}, to show what the edits would do\n")
        L.append("**Stage 2**\n")
        L.append("| method | answer | | top-10 next tokens |\n|---|---|---|---|")
        L.append(f"| original | {_esc(r['orig']['text'])} | {_mark(r['orig'])} | {_top(r['orig']['top10'])} |")
        for k, a in r.get("stage2", {}).items():
            if "error" in a:
                L.append(f"| {k} | – | {a['error']} | |")
                continue
            extra = ""
            if "contrast_question" in a:
                extra = f" (vs \"{_esc(a['contrast_question'])}\" → \"{_esc(a['contrast_answer'])}\")"
            if "chosen_from_layer" in a:
                extra = f" (accepted from layer {a['chosen_from_layer']})" if "accepted" in a["loop"] else \
                    " (self-read never matched; full knockout)"
            L.append(f"| {k}{extra} | {_esc(a['text'])} | {_mark(a)} | {_top(a['top10'])} |")
        L.append("")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print(f"[report] wrote {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("screen")
    a.add_argument("--pools", required=True); a.add_argument("--out", required=True)
    a.add_argument("--model", default=DEFAULT_MODEL); a.add_argument("--device", default="auto")
    a.add_argument("--n-over", type=int, default=16); a.add_argument("--n-ctrl", type=int, default=6)
    a.add_argument("--max-screen", type=int, default=600); a.add_argument("--per-rel", type=int, default=4)
    a.add_argument("--seed", type=int, default=0)
    a = sp.add_parser("run")
    a.add_argument("--examples", required=True); a.add_argument("--out", required=True)
    a.add_argument("--model", default=DEFAULT_MODEL); a.add_argument("--device", default="auto")
    a.add_argument("--limit", type=int, default=0)
    a = sp.add_parser("report")
    a.add_argument("--results", required=True); a.add_argument("--out", required=True)
    a.add_argument("--stats", default="")
    args = ap.parse_args()
    {"screen": cmd_screen, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
