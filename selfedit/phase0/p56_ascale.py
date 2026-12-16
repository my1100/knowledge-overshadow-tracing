"""M3-SQ-W graded-edit variants, rounds 0-1 of the plan "Attention Scaling: M3-SQ-W"
(PREREG_M3SQ.md, "Attention-scaling edit variants, rounds 0-1", added 2026-12-11 before any run).
OLMo-3.1-32B-Instruct; dev subsets selfedit/datasets/{borrowed,shared} plus matched right-answer controls.

  build    (CPU)  out_ascale/items.jsonl: targets + controls, prompts, unit char spans, gold / borrowed strings
  selftest (CPU)  exactness of the scaled-attention function on a tiny random OLMo-3 (sliding window 16)
  check    (GPU)  same checks on OLMo-3.1-32B + timing of one 8K and one 32K borrowed prompt -> "[check] PASS"
  run      (GPU)  per item: reproduce draft, capture signals, references, the 12 arms   (--part i --nparts n)
  report   (CPU)  out_ascale/report.md

The edit (one function for every layer, `scaled_attention`): for layer l with weight w_l, for every query q and unit key
t < q, the attention logit gets + w_l * log(alpha) (renormalised by the softmax), in all heads or in selected heads only.
Prompt and generated tokens alike. alpha = 0 (log = -inf) hides the unit. Causal masking and OLMo-3's 4,096-token
sliding window are applied here, so prompts of any length work (HF builds no mask for this implementation).
"""
import argparse
import copy
import glob
import hashlib
import json
import math
import os
import re
import string
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DS = os.path.join(HERE, "..", "datasets")
OUT = os.path.join(HERE, "out_ascale")
MODEL = "allenai/Olmo-3.1-32B-Instruct"
INSTR = "Answer with only the answer, no explanation."
H_USER = ("Use the given documents to write a concise and short answer to the question. Write your answer in the "
          "following format:\nAnswer: [answer]\n\n{context}\n\nQuestion: {question}")
H_PSG = "Document (Title: {title}): {text}"

# frozen settings (PREREG)
N_CTRL_B = {"8k": 16, "32k": 16}       # borrowed controls per length
N_CTRL_S = 60                           # shared controls
MAX_NEW = {"borrowed": 20, "shared": 16}
K_HEADS = 64                            # selected heads per prompt (of 64 x 40 = 2,560)
FIXED_ALPHA = 0.1
MC_MIN, MC_STEPS, MC_DELTA = 0.01, 6, 1.0   # margin control: alpha range floor, bisection steps, lead in nats
GAUSS_MU, GAUSS_SD = 19.5, 8.0          # mid-depth profile, centred on blocks 8-31 (64-layer model)
ROW_CHUNK = 256


# ------------------------------------------------------------------------------------------------ text helpers
_ART = re.compile(r"\b(a|an|the)\b")
_PUN = str.maketrans({c: " " for c in string.punctuation})


def normalize(s):
    s = (s or "").lower().translate(_PUN)
    return " ".join(_ART.sub(" ", s).split())


def first_line(s):
    s = (s or "").strip()
    return s.split("\n")[0].strip() if s else s


def strip_answer(t):
    """HELMET answers start with "Answer:" (the prompt's format); p54_helmet.py strips it before scoring."""
    t = (t or "").strip()
    return first_line(t[7:].strip() if t.lower().startswith("answer:") else t)


def alias_match(gen, aliases):
    g = f" {normalize(gen)} "
    return any(normalize(a) and f" {normalize(a)} " in g for a in aliases)


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def md5i(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


# ------------------------------------------------------------------------------------------------ build (CPU)
def helmet_user(passages, question):
    """User message + char span of every passage inside it."""
    head = H_USER.split("{context}")[0]
    spans, parts, pos = [], [], len(head)
    for i, p in enumerate(passages):
        s = H_PSG.format(title=p["title"], text=p["text"])
        if i:
            pos += 2
        spans.append((pos, pos + len(s)))
        parts.append(s)
        pos += len(s)
    user = H_USER.format(context="\n\n".join(parts), question=question)
    assert all(user[a:b] == H_PSG.format(title=p["title"], text=p["text"]) for (a, b), p in zip(spans, passages))
    return user, spans


def borrowed_unit(passages, answer_ctx):
    """Gold unit of a borrowed item: every non-gold passage whose title + text contains the borrowed answer
    (the rule that produced borrowed_from_titles in datasets/build_subsets.py)."""
    na = normalize(answer_ctx)
    return [i for i, u in enumerate(passages)
            if not u["lic"] and f" {na} " in f" {normalize(u['title'] + ' ' + u['text'])} "]


def words(s):
    return re.findall(r"[\w'.-]+", s)


def shared_spans(question, subj, dom, set_):
    """Char spans (in the question) of the name token(s) S shares with D. Set A: D's name inside S.
    Set B: each word of S (>= 4 letters, alphabetic) that is also a word of D, case-insensitive."""
    s0 = question.find(subj)
    if s0 < 0:
        s0 = question.lower().find(subj.lower())
    if s0 < 0:
        return []
    if set_ == "A":
        m = re.search(rf"(?<!\w){re.escape(dom)}(?!\w)", subj, flags=re.I)
        return [(s0 + m.start(), s0 + m.end())] if m else []
    dw = {w.lower() for w in words(dom)}
    out = []
    for m in re.finditer(r"[\w'.-]+", subj):
        w = m.group(0)
        if len(w) >= 4 and w.isalpha() and w.lower() in dw:
            out.append((s0 + m.start(), s0 + m.end()))
    return out


def cmd_build(a):
    os.makedirs(OUT, exist_ok=True)
    P0 = HERE
    items = []
    # ---- borrowed targets: clear + doubtful (artefacts are right answers that fail the string match)
    for r in read_jsonl(f"{DS}/borrowed/borrowed.jsonl"):
        if r["review"] not in ("clear", "doubtful"):
            continue
        user, spans = helmet_user(r["passages"], r["question"])
        U = borrowed_unit(r["passages"], r["answer_context"])
        assert U, r["id"]
        g_only = first_line(r["answer_gold_passages_only"] or "")
        gold_str = g_only if alias_match(g_only, r["gold_answers"]) else (
            first_line(r["answer_bare"]) if alias_match(r["answer_bare"], r["gold_answers"]) else r["gold_answers"][0])
        keep = [i for i in range(len(r["passages"])) if i not in set(U)]
        user_del, _ = helmet_user([r["passages"][i] for i in keep], r["question"])
        items.append({"id": r["id"], "subset": "borrowed", "role": "target", "review": r["review"],
                      "cluster": f"{r['dataset']}:{r['question']}", "length": r["length"], "user": user,
                      "question": r["question"], "unit_spans": [spans[i] for i in U],
                      "unit_desc": "; ".join(r["passages"][i]["title"] for i in U),
                      "gold_aliases": r["gold_answers"], "gold_str": gold_str,
                      "recorded_draft": first_line(r["answer_context"]), "user_deleted": user_del,
                      "passage_spans": spans, "passage_lic": [p["lic"] for p in r["passages"]]})
    nb = len(items)
    # ---- borrowed controls: HELMET "right both" with the gold-only answer also right, pilot + test splits
    used_q = {it["cluster"] for it in items}
    pool = {"8k": [], "32k": []}
    for split, suf in (("pilot", ""), ("test", "_test")):
        I = {(x["qid"], x["len"]): x for x in read_jsonl(f"{P0}/out_helmet/items{suf}.jsonl")}
        for r in read_jsonl(f"{P0}/out_helmet/scored{suf}.jsonl"):
            if r["cat"] != "right both" or not r["gold_right"]:
                continue
            it = I[(r["qid"], r["len"])]
            if f"{r['ds']}:{r['question']}" in used_q:
                continue
            pool[r["len"]].append((md5i(f"ctrl:{r['qid']}:{r['len']}"), split, r, it))
    for L, n in N_CTRL_B.items():
        seen = set()
        for _, split, r, it in sorted(pool[L], key=lambda x: x[0]):
            if len([1 for x in items if x["subset"] == "borrowed" and x["role"] == "control" and x["length"] == L]) >= n:
                break
            if r["qid"] in seen:
                continue
            seen.add(r["qid"])
            user, spans = helmet_user(it["units"], r["question"])
            items.append({"id": f"helmet:{split}:{r['qid']}:{L}", "subset": "borrowed", "role": "control",
                          "review": None, "cluster": f"{r['ds']}:{r['question']}", "length": L, "user": user,
                          "question": r["question"], "unit_spans": None, "unit_desc": "top distractor by supply",
                          "gold_aliases": r["answers"], "gold_str": None, "recorded_draft": first_line(r["ctx"]),
                          "user_deleted": None, "passage_spans": spans,
                          "passage_lic": [u["lic"] for u in it["units"]]})
    # ---- shared targets (subject known) and controls (right answer, same name-sharing construction)
    for r in read_jsonl(f"{DS}/shared/shared.jsonl"):
        if not r["subject_known"]:
            continue
        sp = shared_spans(r["question"], r["subject"], r["dominant_entity"], r["set"])
        items.append({"id": r["id"], "subset": "shared", "role": "target", "review": None, "cluster": r["id"],
                      "length": None, "user": r["question"], "question": r["question"], "unit_spans": sp,
                      "unit_desc": " / ".join(r["question"][x:y] for x, y in sp), "gold_aliases": r["gold_aliases"],
                      "dom_aliases": r["dominant_aliases"], "gold_str": r["gold"],
                      "recorded_draft": first_line(r["answer"]), "user_deleted": None})
    I = {x["qid"]: x for x in read_jsonl(f"{P0}/out_d3pilot/items.jsonl")}
    cpool = []
    for f in sorted(glob.glob(f"{P0}/out_d3pilot/records.jsonl.shard*")):
        for rec in read_jsonl(f):
            r = {**I[rec["qid"]], **rec}
            known_d = r.get("dom_screened_known") or alias_match(r.get("dom_draft") or "", r["dom_aliases"])
            if not (alias_match(r["draft"], r["aliases"]) and not alias_match(r["draft"], r["dom_aliases"])
                    and r["p_ver_gold"] > 0.5 and known_d):
                continue
            sp = shared_spans(r["question"], r["subj"], r["dom"], r["set"])
            if sp:
                cpool.append((md5i(f"ctrl:{r['qid']}"), r, sp))
    for _, r, sp in sorted(cpool, key=lambda x: x[0])[:N_CTRL_S]:
        items.append({"id": r["qid"], "subset": "shared", "role": "control", "review": None, "cluster": r["qid"],
                      "length": None, "user": r["question"], "question": r["question"], "unit_spans": sp,
                      "unit_desc": " / ".join(r["question"][x:y] for x, y in sp), "gold_aliases": r["aliases"],
                      "dom_aliases": r["dom_aliases"], "gold_str": None, "recorded_draft": first_line(r["draft"]),
                      "user_deleted": None})
    with open(f"{OUT}/items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    from collections import Counter
    print(Counter((x["subset"], x["role"], x["review"] or "", x["length"] or "") for x in items))
    print("shared targets without a unit:", sum(1 for x in items if x["subset"] == "shared" and not x["unit_spans"]))
    print(f"control pool sizes: borrowed 8k {len(pool['8k'])}, 32k {len(pool['32k'])}; shared {len(cpool)}")


# ------------------------------------------------------------------------------------------------ the edit
class _State:
    edit = None     # Edit or None
    cap = None      # Capture or None


STATE = _State()


class Edit:
    """pos: unit key positions (LongTensor); logw: per-layer log-alpha (0 = no edit there, -inf = hide);
    heads: None (all heads) or {layer: LongTensor of head indices}."""

    def __init__(self, pos, logw, heads=None):
        self.pos, self.logw, self.heads = pos, list(logw), heads
        self._dev = {}

    def at(self, l, device):
        lw = self.logw[l]
        if lw == 0.0 or len(self.pos) == 0:
            return None
        if self.heads is not None and (l not in self.heads or len(self.heads[l]) == 0):
            return None
        key = (str(device), l)
        if key not in self._dev:
            self._dev[key] = (self.pos.to(device), None if self.heads is None else self.heads[l].to(device))
        p, h = self._dev[key]
        return p, lw, h


def _base_mask(Q, KV, q0, sw, device, dtype):
    import torch
    qp = torch.arange(q0, KV, device=device)[:, None]
    kp = torch.arange(KV, device=device)[None, :]
    ok = kp <= qp
    if sw is not None:
        ok = ok & (kp > qp - sw)
    m = torch.zeros(Q, KV, device=device, dtype=dtype)
    return m.masked_fill(~ok, float("-inf")), qp[:, 0]


def scaled_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None,
                     **kwargs):
    import torch
    import torch.nn.functional as F
    B, H, Q, D = query.shape
    KV = key.shape[2]
    rep = H // key.shape[1]
    k = key.repeat_interleave(rep, 1) if rep > 1 else key
    v = value.repeat_interleave(rep, 1) if rep > 1 else value
    l = module.layer_idx
    if STATE.cap is not None:
        STATE.cap.layer(module, l, query, k, v, sliding_window, scaling)
    e = STATE.edit.at(l, query.device) if STATE.edit is not None else None
    q0 = KV - Q
    sw = sliding_window if (sliding_window is not None and KV > sliding_window) else None
    if e is None and sw is None and (Q == KV or Q == 1):
        out = F.scaled_dot_product_attention(query, k, v, is_causal=Q > 1, scale=scaling)
    else:
        base, qpos = _base_mask(Q, KV, q0, sw, query.device, query.dtype)
        if e is None:
            out = F.scaled_dot_product_attention(query, k, v, attn_mask=base[None, None], scale=scaling)
        else:
            pos, lw, heads = e
            strict = pos[None, :] < qpos[:, None]
            bias = base.clone()
            bias[:, pos] = bias[:, pos] + torch.where(strict, torch.tensor(lw, device=query.device, dtype=torch.float32),
                                                      torch.tensor(0.0, device=query.device)).to(query.dtype)
            if heads is None:
                out = F.scaled_dot_product_attention(query, k, v, attn_mask=bias[None, None], scale=scaling)
            else:
                out = F.scaled_dot_product_attention(query, k, v, attn_mask=base[None, None], scale=scaling)
                out[:, heads] = F.scaled_dot_product_attention(query[:, heads], k[:, heads], v[:, heads],
                                                               attn_mask=bias[None, None], scale=scaling)
    return out.transpose(1, 2).contiguous(), None


def register():
    from transformers import AttentionInterface
    AttentionInterface.register("ascale", scaled_attention)


def _row_attn(qv, k, r, sw, scaling):
    """Softmax attention of one query (position r) over keys 0..r. qv [H, D], k [H, >=r+1, D] -> [H, r+1] float."""
    import torch
    s = torch.einsum("hd,htd->ht", qv.float(), k[:, : r + 1].float()) * scaling
    if sw is not None and r + 1 > sw:
        s[:, : r + 1 - sw] = float("-inf")
    return s.softmax(-1)


class Capture:
    """Prefill-only statistics for M3-SQ-W's signals, computed row by row (no T x T matrices are stored).
    mode 'supply': direct answer supply s_l(t) at the answer position T-1 (needs g = grad of log p(t*) at the final
    pre-norm state), per-head supply from the unit U, and the question read b_l(t) = || W_O [a_h(qend, t) v_h(t)]_h ||
    for l < L/4; per-head per-token supply AV_l[h, t] is kept so any unit's head supply can be read later.
    mode 'rows': two-hop supply s2 = sum_l (1/L) s+ M_l, M_l[r, t] = sum_h A_h(r, t) ||v_h(t)||,
    row-normalised (as p7_internal.Tracer._store_read)."""

    def __init__(self, mode, T, L, qend=None, g=None, s_plus=None):
        self.mode, self.T, self.L, self.qend, self.g = mode, T, L, qend, g
        self.s_plus = s_plus
        self.S, self.AV, self.B, self.s2 = {}, {}, None, None
        self.oT = {}

    def layer(self, module, l, q, k, v, sw, scaling):
        import torch
        T = self.T
        if q.shape[2] != T or k.shape[2] != T:
            return
        q0, k0, v0 = q[0], k[0], v[0]
        H, _, D = q0.shape
        if self.mode == "supply":
            Wo = module.o_proj.weight
            u = (self.g.to(Wo.device, torch.float32) @ Wo.float()).view(H, D)
            a = _row_attn(q0[:, T - 1], k0, T - 1, sw, scaling)                        # [H, T]
            vu = torch.einsum("htd,hd->ht", v0.float(), u)
            av = a * vu                                                                # [H, T] per-head supply
            self.S[l] = av.sum(0).cpu()
            self.AV[l] = av.cpu()
            self.oT[l] = torch.einsum("ht,htd->hd", a, v0.float()).reshape(-1).cpu()  # for the reconstruction check
            if self.qend is not None and l < self.L // 4:
                qe = self.qend
                aq = _row_attn(q0[:, qe], k0, qe, sw, scaling)                          # [H, qe+1]
                b = torch.zeros(T)
                for c0 in range(0, qe + 1, 4096):
                    c1 = min(qe + 1, c0 + 4096)
                    X = (aq[:, c0:c1, None] * v0[:, c0:c1].float()).permute(1, 0, 2).reshape(c1 - c0, H * D)
                    b[c0:c1] = (X.to(Wo.dtype) @ Wo.T).float().norm(dim=-1).cpu()
                self.B = b if self.B is None else self.B + b
        elif self.mode == "rows":
            sp = self.s_plus.to(q0.device)
            rows = torch.nonzero(sp > 0)[:, 0]
            vn = v0.float().norm(dim=-1)                                               # [H, T]
            acc = torch.zeros(T, device=q0.device)
            for c0 in range(0, len(rows), ROW_CHUNK):
                R = rows[c0:c0 + ROW_CHUNK]
                km = int(R.max()) + 1
                s = torch.einsum("hcd,htd->hct", q0[:, R].float(), k0[:, :km].float()) * scaling
                kp = torch.arange(km, device=q0.device)[None, :]
                ok = kp <= R[:, None]
                if sw is not None:
                    ok = ok & (kp > R[:, None] - sw)
                A = s.masked_fill(~ok[None], float("-inf")).softmax(-1)
                M = (A * vn[:, None, :km]).sum(0)
                M = M / M.sum(-1, keepdim=True).clamp_min(1e-9)
                acc[:km] += sp[R] @ M
            self.s2 = (acc / self.L).cpu() if self.s2 is None else self.s2 + (acc / self.L).cpu()


# ------------------------------------------------------------------------------------------------ model runner
class Runner:
    def __init__(self, name=MODEL, device="auto", model=None, tok=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        register()
        self.torch = torch
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = True
        if model is None:
            self.tok = AutoTokenizer.from_pretrained(name)
            n = torch.cuda.device_count()
            self.model = AutoModelForCausalLM.from_pretrained(
                name, dtype=torch.bfloat16, device_map="auto", attn_implementation="ascale",
                max_memory={i: os.environ.get("MAXMEM", "150GiB") for i in range(n)})
        else:
            self.model, self.tok = model, tok
        self.model.eval()
        self.model.requires_grad_(False)
        self.L = self.model.config.num_hidden_layers
        self.dev = self.model.get_input_embeddings().weight.device
        eos = set()
        for e in (self.tok.eos_token_id, getattr(self.model.generation_config, "eos_token_id", None)):
            if isinstance(e, int):
                eos.add(e)
            elif isinstance(e, (list, tuple)):
                eos |= {int(x) for x in e}
        for t in ("<|im_end|>", "<|endoftext|>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i != self.tok.unk_token_id:
                eos.add(i)
        self.eos = eos
        self.hL = None
        self._grab = None
        self.model.model.norm.register_forward_pre_hook(self._norm_pre)
        self.n_prefill = 0

    def _norm_pre(self, mod, args):
        if self._grab is not None and args[0].shape[1] > self._grab:
            self.hL = args[0][0, self._grab].detach().float().clone()

    def encode(self, text):
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]

    def chat(self, user):
        return self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                            add_generation_prompt=True)

    def prompt_of(self, it, user=None):
        user = it["user"] if user is None else user
        return self.chat(user if it["subset"] == "borrowed" else user + "\n\n" + INSTR), user

    # -- passes
    def _fwd(self, ids, cache, keep=1):
        torch = self.torch
        out = self.model(input_ids=torch.tensor([ids], device=self.dev), past_key_values=cache, use_cache=True,
                         logits_to_keep=keep)
        return out.logits[0].float()

    def evaluate(self, ids, edit, max_new, tf=(), grab_last=False):
        """Prefill under `edit`, greedy first line (newline / EOS stops), then teacher-forced log p of each token
        sequence in `tf` (None = the answer just decoded) from the same prompt cache. Returns dict(text, ids, lp_y, lp_tf=[...], first_logits)."""
        from transformers import DynamicCache
        torch = self.torch
        STATE.edit = edit
        T = len(ids)
        try:
            cache = DynamicCache()
            self._grab = T - 1 if grab_last else None
            z = self._fwd(ids, cache)[-1]
            self._grab = None
            self.n_prefill += 1
            first = z.clone()
            gen, lpg, zt = [], [], z
            while len(gen) < max_new:
                t = int(zt.argmax())
                if t in self.eos:
                    break
                lpg.append(float(zt.log_softmax(-1)[t]))
                gen.append(t)
                if "\n" in self.tok.decode([t]) or len(gen) == max_new:
                    break
                zt = self._fwd([t], cache)[-1]
            ans = []
            for t in gen:
                if "\n" in self.tok.decode([t]):
                    break
                ans.append(t)
            lp_y = sum(lpg[:len(ans)])
            lps = []
            for seq in tf:
                seq = seq if seq is not None else (ans or [int(first.argmax())])
                cache.crop(T)
                lp = float(first.log_softmax(-1)[seq[0]])
                if len(seq) > 1:
                    zz = self._fwd(seq[:-1], cache, keep=len(seq) - 1).log_softmax(-1)
                    lp += float(zz.gather(1, torch.tensor(seq[1:], device=zz.device)[:, None]).sum())
                lps.append(lp)
            del cache
        finally:
            STATE.edit = None
            self._grab = None
        return {"text": first_line(self.tok.decode(ans, skip_special_tokens=True)), "ids": ans, "lp_y": lp_y,
                "lp_tf": lps, "first": first}

    def answer_ids(self, text):
        return self.encode(text)[0]

    def capture(self, ids, qend, t_star):
        """Signals of M3-SQ-W step 2 + per-head unit supply. Two prefill passes after the plain one."""
        torch = self.torch
        T = len(ids)
        norm, head = self.model.model.norm, self.model.lm_head
        with torch.enable_grad():
            h = self.hL.to(norm.weight.device).clone().requires_grad_(True)
            la = head(norm(h.to(norm.weight.dtype)[None, None]).to(head.weight.device)).float()[0, 0]
            la.log_softmax(-1)[t_star].backward()
            g = h.grad.float().detach()
        x = torch.tensor([ids], device=self.dev)
        STATE.cap = Capture("supply", T, self.L, qend=qend, g=g)
        try:
            self.model(input_ids=x, use_cache=False, logits_to_keep=1)
            cap1 = STATE.cap
            S = torch.stack([cap1.S[l] for l in range(self.L)])                   # [L, T]
            s_tot = S.sum(0)
            STATE.cap = Capture("rows", T, self.L, s_plus=s_tot.clamp_min(0))
            self.model(input_ids=x, use_cache=False, logits_to_keep=1)
            s2 = STATE.cap.s2
        finally:
            STATE.cap = None
        self.n_prefill += 2
        AV = torch.stack([cap1.AV[l] for l in range(self.L)])                  # [L, H, T]
        return {"S": S, "s2": s2, "B": cap1.B, "AV": AV, "g": g, "oT": cap1.oT}


def depth_weights(L, kind):
    if kind == "all":
        return [1.0] * L
    return [math.exp(-0.5 * ((l * 64.0 / L - GAUSS_MU) / GAUSS_SD) ** 2) for l in range(L)]


def tokens_in(offs, a, b):
    return [i for i, (s, e) in enumerate(offs) if e > s and s < b and e > a]


# ------------------------------------------------------------------------------------------------ per item
def locate(rn, it, prompt, user, offs):
    r0 = prompt.find(user)
    assert r0 >= 0
    qs = r0 + user.rindex(it["question"])
    qe_char = qs + len(it["question"].rstrip()) - 1
    if it["subset"] == "shared":
        qe_char = r0 + user.rindex("?")
    qend = tokens_in(offs, qe_char, qe_char + 1)[-1]
    reg = [i for i, (s, e) in enumerate(offs) if s >= r0 and i < qend and e > s]
    return r0, qend, reg


def run_item(rn, it):
    torch = rn.torch
    t0 = time.time()
    rn.n_prefill = 0
    sub = it["subset"]
    mx = MAX_NEW[sub]
    prompt, user = rn.prompt_of(it)
    ids, offs = rn.encode(prompt)
    T = len(ids)
    r0, qend, reg = locate(rn, it, prompt, user, offs)
    rec = {"id": it["id"], "subset": sub, "role": it["role"], "review": it.get("review"), "cluster": it["cluster"],
           "length": it.get("length"), "T": T}
    # gold string in the draft's own format: "Answer: <gold>" when the draft starts with "Answer:" (HELMET prompt)
    golds = [rn.answer_ids(it["gold_str"]), rn.answer_ids("Answer: " + it["gold_str"])] if it["role"] == "target" else []
    # ---- plain pass: reproduce the draft (Round 0), grab the final state for g, score draft (+ gold variants)
    plain = rn.evaluate(ids, None, mx, tf=tuple([None] + golds), grab_last=True)
    prefixed = plain["text"].lower().startswith("answer:")
    gold_ids = golds[1 if prefixed else 0] if golds else None
    if golds:
        plain["lp_tf"] = [plain["lp_tf"][0], plain["lp_tf"][2 if prefixed else 1]]
    rec["draft"] = plain["text"]
    rec["draft_matches"] = normalize(strip_answer(plain["text"])) == normalize(strip_answer(it["recorded_draft"]))
    rec["draft_same_label"] = (alias_match(plain["text"], it["gold_aliases"]) ==
                               alias_match(it["recorded_draft"], it["gold_aliases"]))
    t_star = int(plain["first"].argmax())
    draft_ids = plain["ids"] or [t_star]
    tf = (draft_ids, gold_ids) if gold_ids else (draft_ids,)
    spans = it["unit_spans"]
    cap = rn.capture(ids, qend, t_star)

    def share(v):
        v = np.clip(np.asarray(v, float), 0, None)
        o = np.zeros(T)
        tot = v[reg].sum()
        if tot > 0:
            o[reg] = v[reg] / tot
        return o
    bsh, ssh = share(cap["B"].numpy()), share(cap["s2"].numpy())
    if spans is None:                       # borrowed control: the non-gold passage with the largest supply share
        best, bi = -1.0, None
        for i, ((a, b), lic) in enumerate(zip(it["passage_spans"], it["passage_lic"])):
            if lic:
                continue
            tk = tokens_in(offs, r0 + a, r0 + b)
            v = float(ssh[tk].sum())
            if v > best:
                best, bi = v, i
        a, b = it["passage_spans"][bi]
        U = tokens_in(offs, r0 + a, r0 + b)
        rec["control_unit"] = user[a:b][:80]
    else:
        U = sorted({i for a, b in spans for i in tokens_in(offs, r0 + a, r0 + b)})
    assert U, it["id"]
    Ut = torch.tensor(U, dtype=torch.long)
    b_U, s_U = float(bsh[U].sum()), float(ssh[U].sum())
    a_formula = min(1.0, b_U / s_U) if s_U > 0 else 1.0
    hs = cap["AV"][:, :, U].sum(-1)                                  # [L, H] unit supply per head
    flat = torch.topk(hs.flatten(), min(K_HEADS, hs.numel() // 4)).indices
    Hn = hs.shape[1]
    sel = {}
    for f in flat.tolist():
        sel.setdefault(f // Hn, []).append(f % Hn)
    sel = {l: torch.tensor(sorted(v), dtype=torch.long) for l, v in sel.items()}
    rec.update(n_unit_tokens=len(U), b_U=b_U, s_U=s_U, alpha_formula=a_formula,
               head_layers=sorted(sel), head_sup_sel_frac=float(hs.flatten()[flat].clamp_min(0).sum() /
                                                                 hs.flatten().clamp_min(0).sum().clamp_min(1e-12)),
               supply_recon=None)
    def pack(ev, alpha, passes):
        d = {"alpha": alpha, "answer": ev["text"], "passes": passes,
             "right": alias_match(ev["text"], it["gold_aliases"]),
             "changed": normalize(ev["text"]) != normalize(plain["text"])}
        if it.get("dom_aliases"):
            d["dominant"] = alias_match(ev["text"], it["dom_aliases"])
        if it["role"] == "target":
            d["margin"] = ev["lp_tf"][1] - ev["lp_tf"][0]           # log p(gold) - log p(borrowed draft)
        return d

    plain_tf = plain
    rec["plain"] = pack(plain_tf, 1.0, 1)
    # ---- references
    rec["hide"] = pack(rn.evaluate(ids, Edit(Ut, [float("-inf")] * rn.L), mx, tf=tf), 0.0, 1)
    if it.get("user_deleted"):
        p2, _ = rn.prompt_of(it, it["user_deleted"])
        ids2 = rn.encode(p2)[0]
        rec["delete"] = pack(rn.evaluate(ids2, None, mx, tf=tf), None, 1)
    # ---- the 12 arms
    arms = {}
    for depth in ("all", "mid"):
        w = depth_weights(rn.L, depth)
        for heads in ("all", "sel"):
            hsel = None if heads == "all" else sel

            def ev_at(alpha):
                if alpha >= 1.0:
                    return plain_tf
                la = math.log(alpha) if alpha > 0 else float("-inf")      # alpha = 0: full removal
                return rn.evaluate(ids, Edit(Ut, [wl * la if wl > 0 else 0.0 for wl in w], hsel), mx, tf=tf)
            for strength in ("formula", "fixed", "margin"):
                name = f"{depth}|{strength}|{heads}"
                if strength in ("formula", "fixed"):
                    al = a_formula if strength == "formula" else FIXED_ALPHA
                    arms[name] = pack(ev_at(al), al, 0 if al >= 1.0 else 1)
                    continue

                def ok(ev):
                    return (normalize(ev["text"]) != normalize(plain["text"])
                            and ev["lp_y"] - ev["lp_tf"][0] >= MC_DELTA)
                e_lo = ev_at(MC_MIN)
                n = 1
                if not ok(e_lo):
                    d = pack(plain_tf, 1.0, n)
                    d["mc_edit"] = False
                    arms[name] = d
                    continue
                lo, hi, best = math.log(MC_MIN), 0.0, e_lo
                for _ in range(MC_STEPS):
                    mid = (lo + hi) / 2
                    e_m = ev_at(math.exp(mid))
                    n += 1
                    if ok(e_m):
                        lo, best = mid, e_m
                    else:
                        hi = mid
                d = pack(best, math.exp(lo), n)
                d["mc_edit"] = True
                arms[name] = d
    rec["arms"] = arms
    rec["n_prefill"] = rn.n_prefill
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def cmd_run(a):
    items = read_jsonl(f"{OUT}/items.jsonl")
    if a.ids:
        want = set(a.ids.split(","))
        items = [x for x in items if x["id"] in want]
    # balance parts by cost: long prompts spread round-robin
    items = sorted(items, key=lambda x: ({"32k": 0, "8k": 1}.get(x.get("length"), 2), x["id"]))
    items = [x for i, x in enumerate(items) if i % a.nparts == a.part][: a.limit or None]
    out = f"{OUT}/records.part{a.part}.jsonl" if not a.out else a.out
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["id"] not in done]
    print(f"[run] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    rn = Runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = run_item(rn, it)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['id']} T={rec['T']} {rec['seconds']}s prefills={rec['n_prefill']} "
                  f"(total {time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------ checks
def _checks(rn, ids, U, qend, tol_lp, label, compare_impl=True):
    """Return list of (name, ok, detail)."""
    torch = rn.torch
    res = []
    T = len(ids)
    L = rn.L
    Ut = torch.tensor(U, dtype=torch.long)
    x = torch.tensor([ids], device=rn.dev)
    # 1. no-edit path vs the stock sdpa implementation (HF masks incl. sliding window)
    z_mine = rn.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
    if compare_impl:
        cfg = rn.model.config
        old = cfg._attn_implementation
        try:
            rn.model.set_attn_implementation("sdpa")
        except Exception:
            cfg._attn_implementation = "sdpa"
        z_ref = rn.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
        try:
            rn.model.set_attn_implementation(old)
        except Exception:
            cfg._attn_implementation = old
        t = int(z_ref.argmax())
        d = float((z_mine[t] - z_ref[t]).abs())
        res.append((f"{label}: no-edit = stock sdpa", int(z_mine.argmax()) == t and d < tol_lp,
                    f"argmax {int(z_mine.argmax())} vs {t}, |dlp| {d:.4f}"))
    # 2. cache path: greedy log-prob of the draft = teacher-forced log-prob of the draft, plain and edited
    for nm, ed in (("plain", None), ("edit a=0.1", Edit(Ut, [math.log(0.1)] * L)),
                   ("edit sel heads", Edit(Ut, [math.log(0.1)] * L, {l: torch.arange(0, min(8, rn.model.config.num_attention_heads // 2)) for l in range(0, L, 2)}))):
        ev = rn.evaluate(ids, ed, 8)
        if not ev["ids"]:
            res.append((f"{label}: cache path {nm}", True, "empty answer"))
            continue
        ev2 = rn.evaluate(ids, ed, 8, tf=(ev["ids"],))
        d = abs(ev["lp_y"] - ev2["lp_tf"][0])
        res.append((f"{label}: cache path {nm}", d < tol_lp * max(1, len(ev["ids"])),
                    f"greedy {ev['lp_y']:.4f} vs teacher-forced {ev2['lp_tf'][0]:.4f} ({ev['text']!r})"))
    # 3. no-cache edited forward = cached edited prefill (same edit)
    ed = Edit(Ut, [math.log(0.1)] * L)
    STATE.edit = ed
    z_nc = rn.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
    STATE.edit = None
    ev = rn.evaluate(ids, ed, 1)
    top = torch.topk(z_mine, 20).indices
    d = float((ev["first"].log_softmax(-1)[top] - z_nc[top]).abs().max())
    res.append((f"{label}: edited no-cache = cached prefill", d < tol_lp, f"max |dlp| {d:.4f}"))
    # 4. heads = every head equals heads = None
    allh = {l: torch.arange(rn.model.config.num_attention_heads) for l in range(L)}
    e1 = rn.evaluate(ids, Edit(Ut, [math.log(0.3)] * L), 1)["first"].log_softmax(-1)
    e2 = rn.evaluate(ids, Edit(Ut, [math.log(0.3)] * L, allh), 1)["first"].log_softmax(-1)
    d = float((e1[top] - e2[top]).abs().max())
    res.append((f"{label}: heads=all list = heads None", d < tol_lp, f"max |dlp| {d:.4f}"))
    # 5. the edit changes something, and alpha=1-eps changes almost nothing
    e3 = rn.evaluate(ids, Edit(Ut, [math.log(0.999)] * L), 1)["first"].log_softmax(-1)
    t1 = top[:1]                       # bf16 logits: compare the top token only (lower ranks sit on 0.06-0.125 steps)
    d0 = float((e3[t1] - z_mine[t1]).abs().max())
    d1 = float((e1[top] - z_mine[top]).abs().max())
    res.append((f"{label}: alpha 0.999 ~ plain, alpha 0.3 moves", d0 < max(tol_lp, 0.02) and d1 > d0,
                f"0.999: {d0:.4f}; 0.3: {d1:.4f}"))
    # 6. capture: sum over tokens of per-token contributions = the attention output at T-1, every layer
    outs = {}
    hk = []
    for l, layer in enumerate(rn.model.model.layers):
        def mk(l):
            def fn(mod, args):
                outs[l] = args[0][0, T - 1].float().cpu()
            return fn
        hk.append(layer.self_attn.o_proj.register_forward_pre_hook(mk(l)))
    rn.evaluate(ids, None, 1, grab_last=True)
    t_star = int(z_mine.argmax())
    cap = rn.capture(ids, qend, t_star)
    for h_ in hk:
        h_.remove()
    errs = [float((cap["oT"][l] - outs[l]).norm() / outs[l].norm().clamp_min(1e-6)) for l in range(L)]
    res.append((f"{label}: capture reconstructs attention output", max(errs) < 0.05, f"max rel err {max(errs):.4f}"))
    sh = cap["s2"]
    res.append((f"{label}: two-hop supply finite, B finite", bool(torch.isfinite(sh).all()) and
                bool(torch.isfinite(cap["B"]).all()) and float(sh.sum()) > 0, f"sum s2 {float(sh.sum()):.4g}"))
    return res


def tiny_model():
    import torch
    from transformers import Olmo3Config, Olmo3ForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    cfg = Olmo3Config(vocab_size=100278, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, sliding_window=16, max_position_embeddings=512,
                      layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                      pad_token_id=100277, eos_token_id=100257)
    cfg._attn_implementation = "ascale"
    m = Olmo3ForCausalLM(cfg).float().eval()
    tok = AutoTokenizer.from_pretrained(MODEL)
    return m, tok


def cmd_selftest(a):
    import torch
    register()
    m, tok = tiny_model()
    rn = Runner(model=m, tok=tok)
    text = rn.chat("Use the documents. Document: Paris is in France. Document: Lyon is in France too, and it is "
                   "large. Document: Berlin is in Germany. Question: where is Lyon?")
    ids, offs = rn.encode(text)
    print("tokens", len(ids))
    U = list(range(20, 28))
    qend = len(ids) - 6
    res = _checks(rn, ids, U, qend, 1e-4, "tiny")
    # independent reference for the edit: eager attention with explicit 4D masks (all layers, all heads)
    T = len(ids)
    la = math.log(0.2)
    qp = torch.arange(T)[:, None]
    kp = torch.arange(T)[None, :]
    masks = {}
    for kind, sw in (("full_attention", None), ("sliding_attention", 16)):
        ok = kp <= qp
        if sw:
            ok = ok & (kp > qp - sw)
        mm = torch.zeros(T, T).masked_fill(~ok, float("-inf"))
        for t in U:
            mm[t + 1:, t] += la
        masks[kind] = mm[None, None]
    old = m.config._attn_implementation
    m.config._attn_implementation = "eager"
    z_ref = m(input_ids=torch.tensor([ids]), attention_mask=masks, use_cache=False).logits[0, -1].log_softmax(-1)
    m.config._attn_implementation = old
    STATE.edit = Edit(torch.tensor(U), [la] * rn.L)
    z_m = m(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].log_softmax(-1)
    STATE.edit = None
    d = float((z_m - z_ref).abs().max())
    res.append(("tiny: edit = eager reference with explicit masks", d < 1e-4, f"max |dlp| {d:.2e}"))
    # hide = eager with -inf
    for kind in masks:
        mm = masks[kind][0, 0].clone()
        for t in U:
            mm[t + 1:, t] = float("-inf")
        masks[kind] = mm[None, None]
    m.config._attn_implementation = "eager"
    z_ref = m(input_ids=torch.tensor([ids]), attention_mask=masks, use_cache=False).logits[0, -1].log_softmax(-1)
    m.config._attn_implementation = old
    STATE.edit = Edit(torch.tensor(U), [float("-inf")] * rn.L)
    z_m = m(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].log_softmax(-1)
    STATE.edit = None
    d = float((z_m - z_ref).abs().max())
    res.append(("tiny: hide = eager reference", d < 1e-4, f"max |dlp| {d:.2e}"))
    # two-hop supply against a dense reference
    t_star = int(z_m.argmax())
    rn.evaluate(ids, None, 1, grab_last=True)
    cap = rn.capture(ids, qend, t_star)
    s_plus = cap["S"].sum(0).clamp_min(0)
    Ms = []
    hooks = []
    for l, layer in enumerate(m.model.layers):
        def mk(l, layer):
            def fn(mod, args, kwargs, out):
                x = args[0] if args else kwargs["hidden_states"]
                at = mod
                q = at.q_norm(at.q_proj(x)).view(1, T, -1, at.head_dim).transpose(1, 2)
                k = at.k_norm(at.k_proj(x)).view(1, T, -1, at.head_dim).transpose(1, 2)
                v = at.v_proj(x).view(1, T, -1, at.head_dim).transpose(1, 2)
                cos, sin = kwargs["position_embeddings"]
                from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                rep = q.shape[1] // k.shape[1]
                k, v = k.repeat_interleave(rep, 1)[0], v.repeat_interleave(rep, 1)[0]
                s = torch.einsum("hqd,htd->hqt", q[0], k) * at.scaling
                ok = kp <= qp
                if at.sliding_window:
                    ok = ok & (kp > qp - at.sliding_window)
                A = s.masked_fill(~ok[None], float("-inf")).softmax(-1)
                M = (A * v.norm(dim=-1)[:, None, :]).sum(0)
                Ms.append(M / M.sum(-1, keepdim=True))
            return fn
        hooks.append(layer.self_attn.register_forward_hook(mk(l, layer), with_kwargs=True))
    m(input_ids=torch.tensor([ids]), use_cache=False)
    for h_ in hooks:
        h_.remove()
    s2_ref = s_plus @ (sum(Ms) / len(Ms))
    d = float((s2_ref - cap["s2"]).abs().max() / s2_ref.abs().max().clamp_min(1e-9))
    res.append(("tiny: two-hop supply = dense reference", d < 1e-4, f"rel {d:.2e}"))
    ok = all(r[1] for r in res)
    for r in res:
        print(("PASS " if r[1] else "FAIL ") + r[0] + " | " + r[2])
    print("[selftest] PASS" if ok else "[selftest] FAIL")


def cmd_check(a):
    items = read_jsonl(f"{OUT}/items.jsonl")
    rn = Runner()
    res = []
    picks = [next(x for x in items if x["subset"] == "shared" and x["role"] == "target"),
             next(x for x in items if x["subset"] == "borrowed" and x["role"] == "target" and x["length"] == "8k")]
    for it in picks:
        prompt, user = rn.prompt_of(it)
        ids, offs = rn.encode(prompt)
        r0, qend, reg = locate(rn, it, prompt, user, offs)
        U = sorted({i for x, y in it["unit_spans"] for i in tokens_in(offs, r0 + x, r0 + y)})
        print(f"[check] {it['id']}: T={len(ids)} unit tokens {len(U)} qend {qend} region {len(reg)}", flush=True)
        res += _checks(rn, ids, U, qend, 0.08, it["subset"] + (f" {it['length']}" if it["length"] else ""))
    for r in res:
        print(("PASS " if r[1] else "FAIL ") + r[0] + " | " + r[2], flush=True)
    ok = all(r[1] for r in res)
    # timing (Round 0 smoke): one full item at 8K and one at 32K
    if a.timing:
        for L in ("8k", "32k"):
            it = next(x for x in items if x["subset"] == "borrowed" and x["role"] == "target" and x["length"] == L)
            rec = run_item(rn, it)
            print(f"[timing] {L} {it['id']}: T={rec['T']} {rec['seconds']}s, prefills {rec['n_prefill']}, "
                  f"draft_matches {rec['draft_matches']}", flush=True)
            os.makedirs(OUT, exist_ok=True)
            with open(f"{OUT}/timing.jsonl", "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("[check] PASS" if ok else "[check] FAIL", flush=True)


# ------------------------------------------------------------------------------------------------ report
ARMS = [f"{d}|{s}|{h}" for d in ("all", "mid") for s in ("formula", "fixed", "margin") for h in ("all", "sel")]
BASE = "all|formula|all"


def boot_ci(vals, clusters, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    cl = sorted(set(clusters))
    idx = {c: [i for i, x in enumerate(clusters) if x == c] for c in cl}
    v = np.asarray(vals, float)
    stats = []
    for _ in range(n):
        pick = rng.choice(len(cl), len(cl), replace=True)
        ii = [i for p in pick for i in idx[cl[p]]]
        stats.append(v[ii].mean())
    return float(v.mean()), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def cmd_report(a):
    recs = [r for f in sorted(glob.glob(f"{OUT}/records.part*.jsonl")) for r in read_jsonl(f)]
    items = {x["id"]: x for x in read_jsonl(f"{OUT}/items.jsonl")}
    L = []
    P = L.append
    P("# Attention-scaling edit variants, rounds 0-1 (OLMo-3.1-32B-Instruct, dev)\n")
    P(f"Records: {len(recs)} of {len(items)} items. Pre-registration: PREREG_M3SQ.md, "
      "\"Attention-scaling edit variants, rounds 0-1\". All numbers are dev.\n")
    # Round 0: reproduction
    P("## Round 0: draft reproduction\n")
    P("| subset | role | items | draft matches | same label only | kept |")
    P("|---|---|---|---|---|---|")
    for sub in ("borrowed", "shared"):
        for role in ("target", "control"):
            rs = [r for r in recs if r["subset"] == sub and r["role"] == role]
            m = sum(r["draft_matches"] for r in rs)
            sl = sum((not r["draft_matches"]) and r["draft_same_label"] for r in rs)
            P(f"| {sub} | {role} | {len(rs)} | {m} | {sl} | {sum(keep(r) for r in rs)} |")
    P("")
    groups = {"borrowed clear": lambda r: r["subset"] == "borrowed" and r["review"] == "clear",
              "borrowed clear+doubtful": lambda r: r["subset"] == "borrowed",
              "shared": lambda r: r["subset"] == "shared"}
    ctrl = {"borrowed clear": "borrowed", "borrowed clear+doubtful": "borrowed", "shared": "shared"}
    verdict = {}
    for g, f in groups.items():
        T = [r for r in recs if r["role"] == "target" and f(r) and keep(r)]
        C = [r for r in recs if r["role"] == "control" and r["subset"] == ctrl[g] and keep(r)]
        if not T:
            continue
        P(f"## {g}: {len(T)} targets ({len(set(r['cluster'] for r in T))} questions), {len(C)} controls\n")
        P("| arm | fixed | still borrowed | controls broken | mean alpha | margin | gain vs baseline (95% CI) | "
          "passes | better than baseline | promising |")
        P("|---|---|---|---|---|---|---|---|---|---|")
        refs = [("plain", lambda r: r["plain"]), ("hide (reference)", lambda r: r["hide"])]
        if g.startswith("borrowed"):
            refs.append(("delete text (reference)", lambda r: r.get("delete")))
        for nm, get in refs:
            tt = [get(r) for r in T if get(r)]
            cc = [get(r) for r in C if get(r)]
            P(f"| {nm} | {sum(x['right'] for x in tt)}/{len(tt)} | {sum(not x['changed'] for x in tt)} | "
              f"{sum(not x['right'] for x in cc)}/{len(cc)} | - | {np.mean([x['margin'] for x in tt]):.2f} | - | - | - | - |")
        for arm in ARMS:
            tt = [r["arms"][arm] for r in T]
            cc = [r["arms"][arm] for r in C]
            gain = [r["arms"][arm]["margin"] - r["arms"][BASE]["margin"] for r in T]
            m, lo, hi = boot_ci(gain, [r["cluster"] for r in T])
            fixed = sum(x["right"] for x in tt)
            broken = sum(not x["right"] for x in cc)
            better = arm != BASE and lo > 0
            prom = fixed >= 0.4 * len(tt) and (broken <= 0.05 * len(cc) if cc else False)
            verdict.setdefault(arm, {})[g] = {"better": better, "promising": prom, "fixed": fixed, "n": len(tt),
                                              "gain": m}
            P(f"| {arm} | {fixed}/{len(tt)} | {sum(not x['changed'] for x in tt)} | {broken}/{len(cc)} | "
              f"{np.mean([x['alpha'] for x in tt]):.3f} | {np.mean([x['margin'] for x in tt]):.2f} | "
              f"{m:+.2f} ({lo:+.2f} to {hi:+.2f}) | {np.mean([x['passes'] for x in tt]):.1f} | "
              f"{'yes' if better else 'no'} | {'yes' if prom else 'no'} |")
        P("")
    # winner rule (PREREG): primary groups = borrowed clear and shared
    prim = [g for g in ("borrowed clear", "shared") if any(g in v for v in verdict.values())]

    def tot(a_, k):
        return sum(verdict[a_][g][k] for g in prim)
    better = [a_ for a_ in ARMS if a_ != BASE and any(verdict[a_][g]["better"] for g in prim)]
    prom = [a_ for a_ in ARMS if any(verdict[a_][g]["promising"] for g in prim)]
    P("## Round 1 verdict\n")
    P(f"Better than baseline (margin gain CI above 0) on a primary group: {', '.join(better) or 'none'}. "
      f"Promising (>= 40% fixed, <= 5% controls broken) on a primary group: {', '.join(prom) or 'none'}.\n")
    cand = sorted(set(better) | (set(prom) - {BASE}), key=ARMS.index)
    if cand:
        w = max(cand, key=lambda a_: (tot(a_, "fixed"), tot(a_, "gain")))
        P(f"Round 1 winner (most fixes over the primary groups, then margin gain): **{w}**. It goes to round 2.")
    else:
        P("No arm beats the baseline or is promising on a primary group: per the plan, skip to round 3.")
    P("")
    P("## Per-item answers (targets, primary arms)\n")
    show = ["plain", "hide", "all|formula|all", "all|fixed|all", "all|margin|all", "mid|margin|all", "all|margin|sel"]
    P("| item | unit | " + " | ".join(show) + " |")
    P("|" + "---|" * (len(show) + 2))
    for r in recs:
        if r["role"] != "target" or not keep(r):
            continue
        it = items[r["id"]]
        cells = []
        for s in show:
            x = r[s] if s in ("plain", "hide") else r["arms"][s]
            cells.append(f"{esc(x['answer'])[:28]}{' ✓' if x['right'] else ''}")
        P(f"| {esc(it['question'])[:50]} | {esc(it['unit_desc'])[:30]} | " + " | ".join(cells) + " |")
    txt = "\n".join(L)
    with open(f"{OUT}/report.md", "w") as f:
        f.write(txt + "\n")
    print(txt)


def keep(r):
    """Round 0 rule: keep items whose reproduced draft matches the recorded one; if that leaves fewer than 9 clear
    borrowed targets, also keep borrowed items whose reproduced draft has the same right/wrong label (PREREG)."""
    if r["draft_matches"]:
        return True
    return r["subset"] == "borrowed" and _FALLBACK.get("on", False) and r["draft_same_label"]


_FALLBACK = {}


def esc(s):
    return (s or "").replace("|", "\\|").replace("\n", " ")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("build")
    sp.add_parser("selftest")
    c = sp.add_parser("check")
    c.add_argument("--timing", action="store_true")
    r = sp.add_parser("run")
    r.add_argument("--part", type=int, default=0)
    r.add_argument("--nparts", type=int, default=1)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--ids", default="")
    r.add_argument("--out", default="")
    sp.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "report":
        recs = [x for f in sorted(glob.glob(f"{OUT}/records.part*.jsonl")) for x in read_jsonl(f)]
        clear_kept = sum(1 for x in recs if x["subset"] == "borrowed" and x["role"] == "target" and
                         x["review"] == "clear" and x["draft_matches"])
        _FALLBACK["on"] = clear_kept < 9
    {"build": cmd_build, "selftest": cmd_selftest, "check": cmd_check, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
