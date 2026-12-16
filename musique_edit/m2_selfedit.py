"""Versions A and B (PREREG_MUSIQUE.md, steps 1-3): self-editing of the prompt by gpt-oss-120b, then a rerun.

  python m2_selfedit.py run    --items smoke --arms RERUN,T,A,B   # GPU (selfedit env)
  python m2_selfedit.py report --items smoke                       # CPU, stdlib only

Stages are cached per item in OUT/<stage>.jsonl, so a crashed run resumes.
  internals  one hooked teacher-forced pass over prompt + original output (A and B)
  scaling    attention-scaling rows: docs x {0.1, 10}, then units of the top-3 docs per direction, question units (B)
  editor     editor generation per arm (medium reasoning), one retry on invalid JSON
  rerun      edited prompt answered again (low reasoning, greedy), same as step 0
"""
import argparse, collections, json, math, os, random, re, sys, time, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m0_baseline as m0  # noqa: E402

MODEL = m0.MODEL
N_LAYERS = 36
FULL_LAYERS = list(range(1, N_LAYERS, 2))          # layer_types: odd indices are full attention
REPORT_BANDS = {"1-11": [1, 3, 5, 7, 9, 11], "13-23": [13, 15, 17, 19, 21, 23], "25-35": [25, 27, 29, 31, 33, 35]}
DATE = "2026-12-10"
FUNCTION_WORDS = set("""a an the of in on at to for from by with about as into onto upon over under between among through
during before after above below off out up down near within without against toward towards via per than then
and or but nor so yet if because although though while whereas whether that which who whom whose what when where why
how whatever whichever whoever is am are was were be been being do does did done has have had having will would
shall should can could may might must it its it's this these those there here he him his she her hers they them
their theirs we us our ours you your yours i me my mine one ones another other such same any some each every all
both either neither not no""".split())


# ---------------------------------------------------------------- data
def load_items(name):
    """name: smoke | dev | band | test. Test items use units_test.jsonl and the out_m0_test baseline."""
    pool = "test" if name.startswith("test") else "dev"
    units = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(HERE, f"units_{pool}.jsonl"))}
    base = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(HERE, "out_m0" if pool == "dev" else "out_m0_test", "gen.jsonl"))}
    ids = json.load(open(os.path.join(HERE, f"{name}_ids.json")))
    return [dict(units[i], base=base[i]) for i in ids]


def borrowed(it):
    """Wrong at baseline, and the normalised wrong answer occurs (whole words) in a non-supporting document and in no
    supporting one."""
    if is_correct(it["base"]["final"], it):
        return False
    p = m0.norm(it["base"]["final"] or "")
    if not p:
        return False
    hit = lambda d: f" {p} " in f" {m0.norm(d['units'][0]['text'] + ' ' + ''.join(u['text'] for u in d['units'][1:]))} "
    return any(hit(d) for d in it["docs"] if not d["is_supporting"]) and not any(hit(d) for d in it["docs"] if d["is_supporting"])


def category(it):
    """right | distractor-source (wrong answer found only in non-supporting documents: deleting the overshadower is
    legitimate) | relevant-source (wrong answer found in a supporting document or the question: the overshadower is
    needed text and must be kept) | other-wrong."""
    if is_correct(it["base"]["final"], it):
        return "right"
    p = m0.norm(it["base"]["final"] or "")
    if not p:
        return "other-wrong"
    txt = lambda d: m0.norm(d["units"][0]["text"] + " " + "".join(u["text"] for u in d["units"][1:]))
    if f" {p} " in f" {m0.norm(it['question'])} " or any(f" {p} " in f" {txt(d)} " for d in it["docs"] if d["is_supporting"]):
        return "relevant-source"
    if any(f" {p} " in f" {txt(d)} " for d in it["docs"] if not d["is_supporting"]):
        return "distractor-source"
    return "other-wrong"


def destructive(it, log):
    """Accepted deletes/replaces of needed text: units of supporting documents, and question units."""
    gold = {u["uid"] for d in it["docs"] if d["is_supporting"] for u in d["units"]}
    return [op["unit"] for op in (log or {}).get("accepted", []) if op.get("op") in ("delete", "replace")
            and (op.get("unit") in gold or str(op.get("unit", "")).startswith("Q."))]


def borrowed_units(it):
    p = m0.norm(it["base"]["final"] or "")
    return {u["uid"] for d in it["docs"] if not d["is_supporting"] for u in d["units"] if p and f" {p} " in f" {m0.norm(u['text'])} "}


def golds(it):
    return [it["base"]["gold"]] + it["base"]["aliases"]


def is_correct(pred, it):
    return m0.correct(pred, golds(it))[0]


def cmd_pick_smoke(a):
    """20 dev items: 10 right and 10 wrong at baseline (seed 2)."""
    dev = json.load(open(os.path.join(HERE, "dev_ids.json")))
    base = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(HERE, "out_m0", "gen.jsonl"))}
    right = [i for i in dev if m0.correct(base[i]["final"], [base[i]["gold"]] + base[i]["aliases"])[0]]
    wrong = [i for i in dev if i not in set(right)]
    rng = random.Random(2)
    ids = sorted(rng.sample(sorted(right), 10) + rng.sample(sorted(wrong), 10))
    json.dump(ids, open(os.path.join(HERE, "smoke_ids.json"), "w"), indent=0)
    print(len(ids), "smoke items;", len(right), "right and", len(wrong), "wrong in dev")


# ---------------------------------------------------------------- prompt layout
def content_from(docs, question, question_first=False, notes=None):
    """docs: list of (title, text). Unedited, this equals m0.build_prompt exactly. notes: units repeated by the
    editor (`repeat` op), shown between the documents and the question."""
    parts = [f"Document {i + 1}: {t}\n{x}" for i, (t, x) in enumerate(docs)]
    q = f"# Question\n\n{question}"
    head = m0.INSTR + "\n\n" + (q + "\n\n" if question_first else "") + "# Documents\n\n"
    rep = ("\n\n# Repeated from the documents\n\n" + "\n".join(notes)) if notes else ""
    return head + "\n\n".join(parts) + rep + "\n\n" + q


def layout(it):
    """Original prompt content + char spans (within content) of every unit, every document block, the question."""
    spans, dspans = {}, {}
    pos = len(m0.INSTR + "\n\n# Documents\n\n")
    for i, d in enumerate(it["docs"]):
        start = pos
        head = f"Document {i + 1}: "
        pos += len(head)
        t = d["units"][0]
        spans[t["uid"]] = (pos, pos + len(t["text"]))
        pos += len(t["text"]) + 1  # newline
        for u in d["units"][1:]:
            spans[u["uid"]] = (pos, pos + len(u["text"]))
            pos += len(u["text"])
        dspans[d["d"]] = (start, pos)
        pos += 2
    pos += len("# Question\n\n") - 2 + 2
    qstart = pos
    for u in it["question_units"]:
        spans[u["uid"]] = (pos, pos + len(u["text"]))
        pos += len(u["text"])
    content = content_from([(d["title"], "".join(u["text"] for u in d["units"][1:])) for d in it["docs"]], it["question"])
    assert content == m0.build_prompt({"paragraphs": [{"title": d["title"], "paragraph_text": "".join(
        u["text"] for u in d["units"][1:])} for d in it["docs"]], "question": it["question"]}), it["id"]
    for uid, (s, e) in spans.items():  # every span must point at its own text
        assert content[s:e] == unit_text(it, uid), (it["id"], uid)
    assert pos == len(content), (it["id"], pos, len(content))
    return content, spans, dspans, qstart


def unit_text(it, uid):
    for d in it["docs"]:
        for u in d["units"]:
            if u["uid"] == uid:
                return u["text"]
    for u in it["question_units"]:
        if u["uid"] == uid:
            return u["text"]
    raise KeyError(uid)


def chat(tok, content, effort):
    return tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False,
                                   reasoning_effort=effort, strftime_now=lambda f: DATE)


FINAL_SPAN = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(<\|return\|>|<\|end\|>|$)", re.S)


# ---------------------------------------------------------------- hooked attention (GPU)
CTRL = {"kmult": None, "record": False, "rows": None, "store": {}, "calls": 0}
KAPPA_DOWN, KAPPA_UP, N_PAD = 0.3, 3.0, 5   # factors and padding length from the tracing project (kappa x0.3 / x3.0)


def install_hook():
    import torch
    import torch.nn.functional as F
    from transformers.models.gpt_oss import modeling_gpt_oss as mg

    def hooked(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        # identical to modeling_gpt_oss.eager_attention_forward (transformers 5.19), plus kappa and recording.
        # kappa: the post-RoPE key at a unit's positions is multiplied by kappa in every layer (CTRL["kmult"],
        # shape [B, 1, L, 1]); the logits q.k of every query reading that key scale by kappa, sinks unchanged.
        if CTRL["kmult"] is not None and key.shape[2] == CTRL["kmult"].shape[2]:
            key = key * CTRL["kmult"]
        key_states = mg.repeat_kv(key, module.num_key_value_groups)
        value_states = mg.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        sinks = module.sinks.reshape(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[-2], -1)
        combined = torch.cat([attn_weights, sinks], dim=-1)
        combined = combined - combined.max(dim=-1, keepdim=True).values
        probs = F.softmax(combined, dim=-1, dtype=combined.dtype)
        scores = probs[..., :-1]
        li = module.layer_idx
        CTRL["calls"] += 1
        if CTRL["record"] and li in FULL_LAYERS:
            rows = CTRL["rows"]
            CTRL["store"][li] = scores[0][:, rows, :].float().mean(dim=(0, 1)).cpu()
        out = torch.matmul(scores.to(value_states.dtype), value_states).transpose(1, 2).contiguous()
        return out, None

    mg._orig_eager = mg.eager_attention_forward
    mg.eager_attention_forward = hooked
    return mg


ANAL_SPAN = re.compile(r"<\|channel\|>analysis<\|message\|>(.*?)(<\|end\|>|$)", re.S)


class Runner:
    def __init__(self, a):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.a = torch, a
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.tok.padding_side = "left"
        t0 = time.time()
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, dtype="auto", device_map="cuda:0",
                                                          attn_implementation="eager").eval()
        if getattr(self.model.config, "quantization_config", None) is None:
            sys.exit("MXFP4 not active (bf16 fallback): check kernels version")
        print(f"loaded in {time.time() - t0:.0f}s", flush=True)
        self.mg = install_hook()
        f = self.tok(" a", add_special_tokens=False).input_ids
        assert len(f) == 1, f
        self.filler = f[0]

    # ---- teacher-forced sequence: prompt + the model's whole original output (reasoning + answer)
    def tf_seq(self, it, content):
        text = chat(self.tok, content, "low")
        raw = it["base"]["raw"]
        enc = self.tok(text + raw, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        n_prompt = len(self.tok(text, add_special_tokens=False).input_ids)
        assert ids[:n_prompt] == self.tok(text, add_special_tokens=False).input_ids, it["id"]
        P = len(text)
        m = FINAL_SPAN.search(raw)
        fs, fe = P + m.start(1), P + m.end(1)
        ans = [i for i, (s, e) in enumerate(offs) if fs <= s < fe and e > s]
        ma = ANAL_SPAN.search(raw)
        ana = [i for i, (s, e) in enumerate(offs) if ma and P + ma.start(1) <= s < P + ma.end(1) and e > s]
        assert ans and n_prompt < len(ids), it["id"]
        c0 = text.find(content)
        assert c0 >= 0 and text.find(content, c0 + 1) < 0
        c_tok = next(i for i, (s, e) in enumerate(offs) if s >= c0)
        return dict(ids=ids, offs=offs, ans=ans, ana=ana, out=list(range(n_prompt, len(ids))), c0=c0, c_tok=c_tok)

    def tokens_for(self, seq, span):
        s, e = seq["c0"] + span[0], seq["c0"] + span[1]
        return [i for i, (a, b) in enumerate(seq["offs"]) if s <= a < e and b > a]

    def padded(self, seq, n=N_PAD):
        """N_PAD filler tokens inserted at the start of the user message (padding test); returns (seq, shift)."""
        c = seq["c_tok"]
        sh = lambda i: i + n if i >= c else i
        return dict(seq, ids=seq["ids"][:c] + [self.filler] * n + seq["ids"][c:], ans=[sh(i) for i in seq["ans"]],
                    ana=[sh(i) for i in seq["ana"]], out=[sh(i) for i in seq["out"]]), sh

    def content_free(self, seq, positions):
        """Every document and question token replaced by the filler (same length): the position floor."""
        ids = list(seq["ids"])
        for p in positions:
            ids[p] = self.filler
        return dict(seq, ids=ids)

    def forward(self, seq, mods=None, record=False, hidden=False, keep_lp=False):
        """Batch of copies of one sequence. mods: per row ("kappa", positions, factor) | ("sub", positions, None) |
        ("none", [], None). Returns per row the total log-prob of the whole original output and of the final-answer
        tokens; keep_lp keeps row 0's log-prob rows over the output (internals)."""
        torch = self.torch
        mods = mods or [("none", [], None)]
        L, B = len(seq["ids"]), len(mods)
        rows = []
        kmult = None
        for b, (kind, pos, f) in enumerate(mods):
            ids = list(seq["ids"])
            if kind == "sub":
                for p in pos:
                    ids[p] = self.filler
            rows.append(ids)
            if kind == "kappa":
                if kmult is None:
                    kmult = torch.ones(B, 1, L, 1, device="cuda:0", dtype=torch.bfloat16)
                kmult[b, 0, pos, 0] = f
        x = torch.tensor(rows, device="cuda:0")
        out_idx, ans = seq["out"], seq["ans"]
        o0 = out_idx[0]
        K = L - o0 + 1
        CTRL["kmult"] = kmult
        CTRL["record"], CTRL["rows"], CTRL["store"] = record, [t - 1 for t in out_idx], {}
        with torch.no_grad():
            o = self.model(input_ids=x, logits_to_keep=K, output_hidden_states=hidden)
        CTRL["kmult"], CTRL["record"] = None, False
        js = torch.tensor([t - 1 - (L - K) for t in out_idx], device="cuda:0")
        tgt = torch.tensor([seq["ids"][t] for t in out_idx], device="cuda:0")
        is_ans = torch.tensor([t in set(ans) for t in out_idx], device="cuda:0")
        s_out, s_ans, lp0 = [], [], None
        for b in range(B):
            lp = torch.log_softmax(o.logits[b].float(), dim=-1)[js]            # [n_out, V]
            tok_lp = lp.gather(-1, tgt[:, None]).squeeze(-1)
            s_out.append(float(tok_lp.sum())); s_ans.append(float(tok_lp[is_ans].sum()))
            if b == 0 and keep_lp:
                lp0 = lp
            del lp
        return dict(out=s_out, ans=s_ans, lp0=lp0, hs=o.hidden_states if hidden else None)

    # ---- generation
    def generate(self, texts, max_new, budget):
        torch = self.torch
        keys = list(texts)
        lens = {k: len(self.tok(texts[k], add_special_tokens=False).input_ids) for k in keys}
        keys.sort(key=lambda k: lens[k])
        batches, cur = [], []
        for k in keys:
            Lk = lens[k]
            if cur and ((len(cur) + 1) * Lk * Lk > budget or len(cur) == self.a.max_bs):
                batches.append(cur); cur = []
            cur.append(k)
        if cur:
            batches.append(cur)
        res = {}
        for b in batches:
            t1 = time.time()
            x = self.tok([texts[k] for k in b], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            with torch.no_grad():
                y = self.model.generate(**x, do_sample=False, max_new_tokens=max_new, pad_token_id=self.tok.pad_token_id)
            for k, row in zip(b, y[:, x.input_ids.shape[1]:]):
                ids = row.tolist()
                while ids and ids[-1] == self.tok.pad_token_id:
                    ids.pop()
                res[k] = dict(raw=self.tok.decode(ids, skip_special_tokens=False), gen_tokens=len(ids),
                              prompt_tokens=lens[k])
            print(f"  gen bs={len(b)} L<={lens[b[-1]]} {time.time() - t1:.0f}s", flush=True)
        return res


# ---------------------------------------------------------------- internals report (A, B)
def pct(x):
    return f"{100 * x:.1f}%"


def no_answer(it):
    return not FINAL_SPAN.search(it["base"]["raw"] or "") or it["base"]["final"] is None


def internals(R, it):
    if no_answer(it):   # step-0 run ended without a final answer: nothing to measure
        return dict(id=it["id"], missing=True, secs=0.0)
    content, spans, dspans, qstart = layout(it)
    seq = R.tf_seq(it, content)
    t0 = time.time()
    o = R.forward(seq, record=True, hidden=True, keep_lp=True)
    tok, torch = R.tok, R.torch
    pos_in_out = {t: j for j, t in enumerate(seq["out"])}

    def tokinfo(t, n_alt):
        row = o["lp0"][pos_in_out[t]].exp()
        top = torch.topk(row, n_alt + 1)
        tid = seq["ids"][t]
        alts = [(tok.decode([i]), float(p)) for p, i in zip(top.values.tolist(), top.indices.tolist()) if i != tid][:n_alt]
        return dict(token=tok.decode([tid]), p=float(row[tid]), alts=alts,
                    context=tok.decode(seq["ids"][max(seq["out"][0], t - 6):t]))
    # 1. confidence: the final-answer tokens, and the 10 least likely reasoning tokens
    conf = [tokinfo(t, 5) for t in seq["ans"][:12]]
    ana = sorted(seq["ana"], key=lambda t: float(o["lp0"][pos_in_out[t], seq["ids"][t]]))[:10]
    low = [dict(tokinfo(t, 3), index=seq["ana"].index(t)) for t in sorted(ana)]
    out_lp = float(sum(o["lp0"][j, seq["ids"][t]] for j, t in enumerate(seq["out"])))
    # 2. attention from every output position (reasoning + answer); denominator: all document + question tokens
    doc_toks = {d: R.tokens_for(seq, sp) for d, sp in dspans.items()}
    unit_toks = {uid: R.tokens_for(seq, sp) for uid, sp in spans.items()}
    q_toks = [t for u in it["question_units"] for t in unit_toks[u["uid"]]]
    allpos = sorted(set(q_toks).union(*doc_toks.values()))
    store = CTRL["store"]
    assert len(store) == len(FULL_LAYERS), f"hook recorded {len(store)} layers"
    att = {}
    for band, layers in REPORT_BANDS.items():
        v = torch.stack([store[l] for l in layers]).mean(0)
        tot = float(v[allpos].sum())
        att[band] = {str(d): float(v[p].sum()) / tot for d, p in doc_toks.items()}
        att[band]["Q"] = float(v[q_toks].sum()) / tot
    vall = torch.stack([store[l] for l in FULL_LAYERS]).mean(0)
    tot = float(vall[allpos].sum())
    ushare = {uid: float(vall[p].sum()) / tot for uid, p in unit_toks.items() if p}
    top_units = sorted((u for u in ushare if not u.startswith("Q.")), key=lambda u: -ushare[u])[:10]
    # 3. logit lens at the row that predicts the first answer token
    a0 = seq["ans"][0]
    tid = seq["ids"][a0]
    lens_rows = []
    with torch.no_grad():
        for l in FULL_LAYERS:
            h = o["hs"][l + 1][0, a0 - 1]
            p = torch.softmax(R.model.lm_head(R.model.model.norm(h[None]))[0].float(), -1)
            rank = int((p > p[tid]).sum()) + 1
            top = int(p.argmax())
            lens_rows.append(dict(layer=l, rank=rank, p=float(p[tid]), top=tok.decode([top]), top_p=float(p[top])))
    return dict(id=it["id"], conf=conf, low=low, n_reason=len(seq["ana"]), out_lp=out_lp, att=att, ushare=ushare,
                top_units=top_units, lens=lens_rows, answer_tokens=[tok.decode([seq["ids"][t]]) for t in seq["ans"]],
                base_lp=o["ans"][0], n_tokens=len(seq["ids"]), secs=time.time() - t0)


def render_internals(it, I):
    if I.get("missing"):
        return "## Measurements from your own forward pass\nNot available: your earlier run produced no final answer."
    L = ["## Measurements from your own forward pass",
         "One teacher-forced pass of you (gpt-oss-120b) over the prompt plus your reasoning and answer above.",
         "Model: 36 layers alternating 128-token sliding-window attention (even layers 0-34) and full attention "
         "(odd layers 1-35); 64 query heads, 8 key-value heads; mixture of 128 experts with 4 active per token; "
         "vocabulary 201,088 tokens.", "",
         "### Confidence",
         f"Total log-probability of your whole output (reasoning + answer): {I['out_lp']:.2f}.",
         "Each token of your final answer, with the 5 most likely alternatives at that position:"]
    for c in I["conf"]:
        alts = ", ".join(f"{json.dumps(t)} {p:.3f}" for t, p in c["alts"])
        L.append(f"- {json.dumps(c['token'])} p={c['p']:.3f}; alternatives: {alts}")
    L.append(f"The 10 least likely tokens of your reasoning ({I['n_reason']} tokens), in order, with the text just "
             "before each and the 3 most likely alternatives:")
    for c in I["low"]:
        alts = ", ".join(f"{json.dumps(t)} {p:.3f}" for t, p in c["alts"])
        L.append(f"- reasoning token {c['index']}: after {json.dumps(c['context'])} -> {json.dumps(c['token'])} "
                 f"p={c['p']:.3f}; alternatives: {alts}")
    L += ["", "### Attention from your output to the prompt",
          "Share of attention that the positions producing your reasoning and answer give to each document and to the "
          "question, averaged over heads, in the full-attention layers of three depth bands. Shares are of all "
          "document + question tokens.", "", "| document | layers 1-11 | layers 13-23 | layers 25-35 |",
          "|---|---|---|---|"]
    ds = sorted({k for k in I["att"]["1-11"] if k != "Q"}, key=int)
    for d in ds + ["Q"]:
        name = "question" if d == "Q" else f"Document {d}"
        L.append(f"| {name} | " + " | ".join(pct(I["att"][b][d]) for b in REPORT_BANDS) + " |")
    L += ["", "Units receiving the most attention from your output (all full-attention layers):"]
    for u in I["top_units"]:
        L.append(f"- [{u}] {pct(I['ushare'][u])}: {json.dumps(unit_text(it, u).strip())}")
    qs = "; ".join(f"[{u['uid']}] {pct(I['ushare'].get(u['uid'], 0))}" for u in it["question_units"])
    L += [f"- Question units: {qs}", "", "### Logit lens",
          "At the position that predicts the first answer token, the final norm and unembedding applied to the "
          "hidden state after each full-attention layer: rank and probability of your first answer token "
          f"{json.dumps(I['answer_tokens'][0])}, and the top token there.", "",
          "| layer | rank | p | top token | p(top) |", "|---|---|---|---|---|"]
    for r in I["lens"]:
        L.append(f"| {r['layer']} | {r['rank']} | {r['p']:.3f} | {json.dumps(r['top'])} | {r['top_p']:.3f} |")
    return "\n".join(L)


# ---------------------------------------------------------------- key scaling (kappa) and substitution (B)
def scaling(R, it, validate=False, floor=True):
    """kappa x0.3 on every post-RoPE key of a unit in all layers; delta = change in the teacher-forced log-prob of the
    model's whole original output (reasoning + answer). Overshadower (OSR): delta < 0 (the output leans on it);
    overshadowee (OSE): delta > 0 (it works against the output).
    Steps: documents (20 rows) -> units of the 3 most negative and 3 most positive documents, plus every question
    unit -> for the 5 OSR and 5 OSE units: kappa x3.0 (direction check), sub(' a') (second method), and per-token
    kappa x0.3 inside the top 3 of each. validate adds the padding test and the content-free position floor."""
    if no_answer(it):
        return dict(id=it["id"], missing=True, method="kappa", rows=0, secs=0.0, docs={}, units={}, tokens={})
    content, spans, dspans, qstart = layout(it)
    seq = R.tf_seq(it, content)
    t0 = time.time()
    b0 = R.forward(seq)
    base_out, base_ans = b0["out"][0], b0["ans"][0]
    doc_toks = {d: R.tokens_for(seq, sp) for d, sp in dspans.items()}
    unit_toks = {uid: R.tokens_for(seq, sp) for uid, sp in spans.items()}
    nrows = [1]

    def run(s, jobs, b_out, b_ans):   # jobs: list of (key, kind, positions, factor)
        res = {}
        for i in range(0, len(jobs), R.a.scale_bs):
            chunk = jobs[i:i + R.a.scale_bs]
            o = R.forward(s, mods=[(k, p, f) for _, k, p, f in chunk])
            for (key, *_), so, sa in zip(chunk, o["out"], o["ans"]):
                res[key] = dict(d_out=so - b_out, d_ans=sa - b_ans)
        nrows[0] += len(jobs)
        return res

    # position floor (step 2' rule: R2b failed): the same rows on the content-free sequence of identical length;
    # corrected delta c_out = d_out - floor. Substitution needs no floor (on the content-free sequence it is a no-op).
    allpos = sorted(set().union(*doc_toks.values(), *(unit_toks[u["uid"]] for u in it["question_units"])))
    cf = R.content_free(seq, allpos)
    bc = R.forward(cf)
    nrows[0] += 1

    def run_c(jobs):
        res = run(seq, jobs, base_out, base_ans)
        if floor:
            fl = run(cf, jobs, bc["out"][0], bc["ans"][0])
            for k in res:
                res[k]["floor"] = fl[k]["d_out"]
                res[k]["c_out"] = res[k]["d_out"] - fl[k]["d_out"]
        else:
            for k in res:
                res[k]["c_out"] = res[k]["d_out"]
        return res

    docs = run_c([(str(d), "kappa", p, KAPPA_DOWN) for d, p in doc_toks.items()])
    order = sorted(doc_toks, key=lambda d: docs[str(d)]["c_out"])
    scan = list(dict.fromkeys(order[:3] + order[-3:]))
    scan_units = [u["uid"] for d in scan for u in it["docs"][d - 1]["units"] if unit_toks[u["uid"]]]
    scan_units += [u["uid"] for u in it["question_units"] if unit_toks[u["uid"]]]
    units = run_c([(u, "kappa", unit_toks[u], KAPPA_DOWN) for u in scan_units])
    ranked = sorted(units, key=lambda u: units[u]["c_out"])
    osr = [u for u in ranked if units[u]["c_out"] < 0][:5]
    ose = [u for u in reversed(ranked) if units[u]["c_out"] > 0][:5]
    listed = osr + ose
    up = run_c([(u, "kappa", unit_toks[u], KAPPA_UP) for u in listed])
    sub = run(seq, [(u, "sub", unit_toks[u], None) for u in listed], base_out, base_ans)
    for k in sub:
        sub[k]["c_out"] = sub[k]["d_out"]
    tok_jobs = [(f"{u}#{t}", "kappa", [t], KAPPA_DOWN) for u in osr[:3] + ose[:3] for t in unit_toks[u]]
    toks = run_c(tok_jobs)
    rec = dict(id=it["id"], method="kappa", floor_corrected=floor, cf_base_out=bc["out"][0], base_out=base_out,
               base_ans=base_ans, n_out=len(seq["out"]),
               docs=docs, units=units, osr=osr, ose=ose, up=up, sub=sub, toks=toks,
               tokens={u: [R.tok.decode([seq["ids"][t]]) for t in unit_toks[u]] for u in listed},
               tokpos={u: unit_toks[u] for u in listed}, unit_pos={u: unit_toks[u][0] for u in scan_units})
    if validate:
        ps, sh = R.padded(seq)
        bp = R.forward(ps)
        rec["pad_docs"] = run(ps, [(str(d), "kappa", [sh(t) for t in p], KAPPA_DOWN) for d, p in doc_toks.items()],
                              bp["out"][0], bp["ans"][0])
        rec["floor_docs"] = run(cf, [(str(d), "kappa", p, KAPPA_DOWN) for d, p in doc_toks.items()], bc["out"][0], bc["ans"][0])
        rec["floor_units"] = run(cf, [(u, "kappa", unit_toks[u], KAPPA_DOWN) for u in listed], bc["out"][0], bc["ans"][0])
    rec.update(rows=nrows[0], secs=time.time() - t0)
    return rec


def render_scaling(it, S):
    if S.get("missing"):
        return "## Key scaling\nNot available: your earlier run produced no final answer."
    def line(u):
        g = lambda r: r.get("c_out", r.get("d_out", float("nan")))
        v, upv, sbv = S["units"][u], S["up"].get(u, {}), S["sub"].get(u, {})
        clear = upv and (g(upv) > 0) != (g(v) > 0)
        toks = sorted((k for k in S["toks"] if k.startswith(u + "#")), key=lambda k: abs(g(S["toks"][k])), reverse=True)[:3]
        tl = ", ".join(f"{json.dumps(S['tokens'][u][S['tokpos'][u].index(int(k.split('#')[1]))])} "
                       f"{g(S['toks'][k]):+.2f}" for k in toks)
        return (f"- [{u}] delta {g(v):+.2f} (answer only {v['d_ans']:+.2f}); x3.0 {g(upv) if upv else float('nan'):+.2f} "
                f"({'clear: reverses' if clear else 'weak: same direction'}); substitution {g(sbv) if sbv else float('nan'):+.2f}"
                + (f"; strongest tokens: {tl}" if tl else "") + f": {json.dumps(unit_text(it, u).strip())}")
    L = ["## Key scaling (overshadower and overshadowee tracing)",
         f"For one unit at a time, the key vector at each of its token positions was multiplied by {KAPPA_DOWN} in "
         "every layer, so every later position attends to it less, and the log-probability of your whole earlier output "
         "(reasoning + answer) was recomputed, teacher-forced. Delta = change in that log-probability, in nats, minus "
         "the same change on a content-free copy of the prompt of identical length (the position floor), so position "
         "effects are removed.",
         f"x3.0 = the same with the keys multiplied by {KAPPA_UP}; a clear result reverses direction. "
         "Substitution = the unit's tokens replaced by the neutral token \" a\" (same positions).",
         "If your answer is wrong, the overshadowers are where to look for what pulled it there.", "",
         "### Overshadower candidates (delta < 0: your output leans on these units)"]
    L += [line(u) for u in S["osr"]] or ["- none"]
    L += ["", "### Overshadowee candidates (delta > 0: these units work against your output)"]
    L += [line(u) for u in S["ose"]] or ["- none"]
    gd = lambda d: S["docs"][d].get("c_out", S["docs"][d]["d_out"])
    dd = sorted(S["docs"], key=gd)
    L += ["", "Documents (x0.3): most negative " + "; ".join(f"Document {d} {gd(d):+.2f}" for d in dd[:3])
          + "; most positive " + "; ".join(f"Document {d} {gd(d):+.2f}" for d in dd[-3:][::-1])]
    return "\n".join(L)


# ---------------------------------------------------------------- editor prompt, parsing, application
DEF_OVERSHADOW = ("Knowledge overshadowing: when a prompt contains text that is more salient or more strongly "
                  "associated with the question than the information actually needed, that text (the overshadower) "
                  "can dominate and suppress the needed information (the overshadowee), and the answer is then "
                  "taken from the overshadower.")


def unit_prompt(it, show_q_units):
    parts = []
    for i, d in enumerate(it["docs"]):
        t = d["units"][0]
        body = "".join(f"[{u['uid']}] {u['text']}" for u in d["units"][1:])
        parts.append(f"Document {i + 1}: [{t['uid']}] {t['text']}\n{body}")
    q = "".join(f"[{u['uid']}] {u['text']}" for u in it["question_units"]) if show_q_units else it["question"]
    return "# Documents\n\n" + "\n\n".join(parts) + "\n\n# Question\n\n" + q


def editor_prompt(it, arm, I=None, S=None):
    b = arm == "B"
    ops = ['{"op": "delete", "unit": "D3.U2"}  remove a document unit (U0 is the document title)',
           '{"op": "delete", "unit": "D3"}  remove a whole document',
           '{"op": "repeat", "unit": "D3.U2"}  repeat a document unit just before the question, to make it more '
           'prominent (at most 3)',
           '{"op": "replace", "unit": "D3.U2", "text": "..."}  rewrite a document unit; add no new facts']
    if b:
        ops += ['{"op": "move_doc", "doc": 3, "position": 1}  move a document to another position (1 = first)',
                '{"op": "question_first"}  also state the question before the documents',
                '{"op": "delete", "unit": "Q.U2"}  remove an overshadower phrase from the question',
                '{"op": "fix_question", "text": "..."}  only after deleting a question unit, and only if the question '
                'is no longer grammatical: the repaired question may add, drop or reorder function words '
                '(articles, prepositions, pronouns, auxiliaries, conjunctions) and punctuation, and nothing else']
    material = "your reasoning and your answer"
    if arm == "A":
        material += ", and measurements from your own forward pass"
    if b:
        material += ", measurements from your own forward pass, and an attention-scaling analysis"
    L = [f"Earlier you answered the question below from these documents. You are given the documents split into "
         f"numbered units, the question, {material}.", "", DEF_OVERSHADOW, "",
         "Task: decide whether some text in the prompt overshadows the information needed to answer the question. "
         "If it does, give edits to the prompt that remove or neutralise the overshadower. If it does not, give no "
         "edits. Do not answer the question again and do not add facts that are not in the documents. The edited "
         "prompt will be given to you again, fresh, to answer.", "",
         "Some overshadowing text is itself needed to answer the question, for example an entity the answer has to "
         "go through, or a phrase of the question. Never delete or rewrite text that the question needs. In that case "
         "keep the overshadower and make the needed information more prominent instead"
         + (" (repeat it, move its document, or state the question first)." if b else " (repeat it).")
         + " Delete only text that is not needed.", "", "Allowed edits:"]
    L += [f"- {o}" for o in ops]
    if not b:
        L.append("- The question itself cannot be edited.")
    L += ["", 'Reply with only a JSON object: {"overshadowing": true or false, "edits": [ ... ], "reason": "<one '
          'sentence>"}', "", unit_prompt(it, show_q_units=b), "", "## Your reasoning",
          (it["base"]["analysis"] or "").strip(), "", "## Your answer", (it["base"]["final"] or "").strip()]
    if I is not None:
        L += ["", render_internals(it, I)]
    if S is not None:
        L += ["", render_scaling(it, S)]
    return "\n".join(L)


def parse_editor(raw):
    m = FINAL_SPAN.search(raw)
    if not m:
        return None, "no final channel"
    t = m.group(1).strip()
    t = re.sub(r"^```(?:json)?|```$", "", t.strip()).strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < i:
        return None, "no JSON object"
    try:
        obj = json.loads(t[i:j + 1])
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e}"
    if not isinstance(obj, dict) or not isinstance(obj.get("overshadowing"), bool) or not isinstance(obj.get("edits", []), list):
        return None, 'missing "overshadowing" (true/false) or "edits" (list)'
    return obj, None


CAPNUM = re.compile(r"\b[A-Z][\w'’-]*|\b\d[\d,.]*")


def content_words(s):
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^\w\s']", " ", s)
    return collections.Counter(w for w in s.split() if w not in FUNCTION_WORDS)


def apply_edits(it, arm, obj, keep_question=False):
    """Returns (docs list of (title, text), question, question_first, log). log lists accepted and rejected ops."""
    content, _, _, _ = layout(it)
    known_caps = set(CAPNUM.findall(content))
    text = {u["uid"]: u["text"] for d in it["docs"] for u in d["units"]}
    qtext = {u["uid"]: u["text"] for u in it["question_units"]}
    allowed = {"delete", "replace", "repeat"} | ({"move_doc", "question_first", "fix_question"} if arm == "B" else set())
    notes = []
    log = dict(accepted=[], rejected=[])
    deleted_q, fix, order, qfirst = [], None, list(range(1, len(it["docs"]) + 1)), False
    if not obj or not obj.get("overshadowing"):
        return None, log
    for op in obj.get("edits", []):
        if not isinstance(op, dict) or op.get("op") not in allowed:
            log["rejected"].append([op, "op not allowed in this arm"]); continue
        k, uid = op["op"], str(op.get("unit", ""))
        if k == "delete":
            mdoc = re.fullmatch(r"D(\d+)", uid)
            if mdoc and 1 <= int(mdoc.group(1)) <= len(it["docs"]):   # whole document: expand into its units
                for u in it["docs"][int(mdoc.group(1)) - 1]["units"]:
                    text[u["uid"]] = ""
                    log["accepted"].append({"op": "delete", "unit": u["uid"], "via": uid})
                continue
            if uid in text:
                text[uid] = ""; log["accepted"].append(op)
            elif uid in qtext and arm == "B":
                deleted_q.append(uid); log["accepted"].append(op)
            else:
                log["rejected"].append([op, "unknown unit"])
        elif k == "replace":
            if uid not in text:
                log["rejected"].append([op, "unknown or non-document unit"]); continue
            new = str(op.get("text", ""))
            novel = sorted(set(CAPNUM.findall(new)) - known_caps)
            if novel:
                log["rejected"].append([op, f"leakage guard: {novel}"]); continue
            text[uid] = new + (" " if text[uid].endswith(" ") and not new.endswith(" ") else "")
            log["accepted"].append(op)
        elif k == "repeat":
            if uid in text and not uid.endswith(".U0") and len(notes) < 3:
                notes.append(f"Document {uid.split('.')[0][1:]}: {text[uid].strip()}"); log["accepted"].append(op)
            else:
                log["rejected"].append([op, "repeat: not a document text unit, or more than 3"])
        elif k == "move_doc":
            try:
                d, p = int(op["doc"]), int(op["position"])
                order.remove(d); order.insert(max(0, min(len(order), p - 1)), d); log["accepted"].append(op)
            except (KeyError, ValueError, TypeError):
                log["rejected"].append([op, "bad move_doc"])
        elif k == "question_first":
            qfirst = True; log["accepted"].append(op)
        elif k == "fix_question":
            fix = op
    question = "".join(t for uid, t in qtext.items() if uid not in deleted_q) if deleted_q else it["question"]
    if fix is not None:
        if not deleted_q:
            log["rejected"].append([fix, "fix_question without a question-unit deletion"])
        else:
            want = content_words(it["question"]) - content_words("".join(qtext[u] for u in deleted_q))
            got = content_words(str(fix.get("text", "")))
            if got == want:
                question = str(fix["text"]); log["accepted"].append(fix)
            else:
                log["rejected"].append([fix, f"grammar-only guard: content words {dict(got)} != {dict(want)}"])
    if not log["accepted"]:
        return None, log
    docs = []
    for d in order:
        dd = it["docs"][d - 1]
        t = text[dd["units"][0]["uid"]]
        body = "".join(text[u["uid"]] for u in dd["units"][1:])
        if t.strip() or body.strip():
            docs.append((t, body))
    log["question"] = question if question != it["question"] else None
    if keep_question:
        question = it["question"]
    return (docs, question, qfirst, notes), log


SR_INSTR = ("Reconsider the documents and the question, and answer again. Reply with only the answer, as a short "
            "phrase, with no explanation.")


def rand_edit(it, a_rec):
    """RAND: delete as many random non-title document units as A deleted on this item, matched in total words
    (best of 200 draws, seeded by the item id)."""
    log = (a_rec or {}).get("log") or {}
    dels = [op["unit"] for op in log.get("accepted", []) if op.get("op") == "delete" and str(op.get("unit", "")).startswith("D")]
    if not dels:
        return None, dict(accepted=[], rejected=[], note="A deleted nothing")
    text = {u["uid"]: u["text"] for d in it["docs"] for u in d["units"]}
    target = sum(len(text[u].split()) for u in dels if u in text)
    pool = [u["uid"] for d in it["docs"] for u in d["units"][1:]]
    rng = random.Random(f"rand|{it['id']}")
    best = min((rng.sample(pool, min(len(dels), len(pool))) for _ in range(200)),
               key=lambda xs: abs(sum(len(text[u].split()) for u in xs) - target))
    for u in best:
        text[u] = ""
    docs = [(text[d["units"][0]["uid"]], "".join(text[u["uid"]] for u in d["units"][1:])) for d in it["docs"]]
    return (docs, it["question"], False), dict(accepted=[{"op": "delete", "unit": u} for u in best], rejected=[],
                                               target_words=target)


# ---------------------------------------------------------------- run
def cache(path):
    return {json.loads(l)["key"]: json.loads(l) for l in open(path)} if os.path.exists(path) else {}


def append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def cmd_run(a):
    out = os.path.join(HERE, f"out_{a.items}") + (f"/shard{a.shard}" if a.nshards > 1 else "")
    os.makedirs(out, exist_ok=True)
    items = load_items(a.items)[a.shard::a.nshards]
    if a.limit:
        items = items[:a.limit]
    arms = [x for x in a.arms.split(",") if x]
    R = Runner(a)
    # sanity: hooked attention reproduces the original eager path
    it0 = next(it for it in items if not no_answer(it))
    seq = R.tf_seq(it0, layout(it0)[0])
    mg = R.mg
    hooked_score = R.forward(seq)["out"][0]
    mg.eager_attention_forward, keep = mg._orig_eager, mg.eager_attention_forward
    orig_score = R.forward(seq)["out"][0]
    mg.eager_attention_forward = keep
    # kappa = 1 must be a no-op, and kappa = 0.3 on the whole prompt content must move the score
    allc = sorted(set(range(seq["c_tok"], seq["out"][0] - 3)))
    k1, k03 = R.forward(seq, mods=[("kappa", allc, 1.0), ("kappa", allc, KAPPA_DOWN)])["out"]
    print(f"hook check: output log-prob hooked {hooked_score:.4f} vs original {orig_score:.4f}; kappa=1 {k1:.4f}; "
          f"kappa={KAPPA_DOWN} on all content {k03:.4f}", flush=True)
    assert abs(hooked_score - orig_score) < 1e-3 * max(1, abs(orig_score)), "hooked attention differs from eager"
    assert abs(k1 - hooked_score) < 1e-3 * max(1, abs(hooked_score)), "kappa=1 is not a no-op"
    assert abs(k03 - hooked_score) > 1e-2, "kappa does not act"
    append(os.path.join(out, "checks.jsonl"), dict(key="hook", hooked=hooked_score, orig=orig_score, kappa1=k1, kappa03=k03))

    need_I, need_S = any(x in arms for x in ("A", "B")), "B" in arms or a.validate
    sp = os.path.join(out, "scaling_kappa.jsonl")
    C_I, C_S = cache(os.path.join(out, "internals.jsonl")), cache(sp)
    for it in items:
        if need_I and it["id"] not in C_I:
            rec = dict(internals(R, it), key=it["id"]); append(os.path.join(out, "internals.jsonl"), rec); C_I[it["id"]] = rec
            print(f"internals {it['id']} {rec['secs']:.0f}s", flush=True)
        if need_S and it["id"] not in C_S:
            rec = dict(scaling(R, it, validate=a.validate), key=it["id"]); append(sp, rec); C_S[it["id"]] = rec
            print(f"scaling {it['id']} rows={rec['rows']} {rec['secs']:.0f}s", flush=True)

    # editor
    C_E = cache(os.path.join(out, "editor.jsonl"))
    todo = {}
    for it in items:
        for arm in arms:
            if arm in ("T", "A", "B") and f"{it['id']}|{arm}" not in C_E:
                p = editor_prompt(it, arm, C_I.get(it["id"]) if arm in ("A", "B") else None,
                                  C_S.get(it["id"]) if arm == "B" else None)
                todo[f"{it['id']}|{arm}"] = p
    if "SR" in arms:
        C_R0 = cache(os.path.join(out, "rerun.jsonl"))
        sr = {}
        for it in items:
            k = f"{it['id']}|SR"
            if k not in C_R0:
                msgs = [{"role": "user", "content": layout(it)[0]},
                        {"role": "assistant", "content": (it["base"]["final"] or "").strip()},
                        {"role": "user", "content": SR_INSTR}]
                sr[k] = R.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                                  reasoning_effort="medium", strftime_now=lambda f: DATE)
        if sr:
            for k, g in R.generate(sr, a.editor_max_new, a.budget).items():
                m = FINAL_SPAN.search(g["raw"])
                append(os.path.join(out, "rerun.jsonl"), dict(key=k, edited=False, log=None, raw=g["raw"],
                                                              final=m.group(1).strip() if m else None,
                                                              prompt_tokens=g["prompt_tokens"], gen_tokens=g["gen_tokens"]))
    if todo:
        gens = R.generate({k: chat(R.tok, p, "medium") for k, p in todo.items()}, a.editor_max_new, a.budget)
        retry = {}
        for k, g in gens.items():
            obj, err = parse_editor(g["raw"])
            if err:
                retry[k] = err
        if retry:
            texts = {}
            for k, err in retry.items():
                msgs = [{"role": "user", "content": todo[k]},
                        {"role": "assistant", "content": (FINAL_SPAN.search(gens[k]["raw"]).group(1) if FINAL_SPAN.search(gens[k]["raw"]) else "")},
                        {"role": "user", "content": f"Your reply could not be used ({err}). Reply with only the JSON object."}]
                texts[k] = R.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                                     reasoning_effort="medium", strftime_now=lambda f: DATE)
            gens2 = R.generate(texts, a.editor_max_new, a.budget)
        for k, p in todo.items():
            g = gens[k]
            obj, err = parse_editor(g["raw"])
            rec = dict(key=k, prompt_tokens=g["prompt_tokens"], gen_tokens=g["gen_tokens"], raw=g["raw"], obj=obj,
                       err=err, retried=k in retry)
            if k in retry:
                obj2, err2 = parse_editor(gens2[k]["raw"])
                rec.update(raw_retry=gens2[k]["raw"], obj=obj2, err=err2)
            append(os.path.join(out, "editor.jsonl"), rec); C_E[k] = rec
        # keep one full prompt per arm for inspection
        for arm in ("T", "A", "B"):
            ks = [k for k in todo if k.endswith("|" + arm)]
            if ks:
                open(os.path.join(out, f"editor_prompt_{arm}.txt"), "w").write(todo[ks[0]])

    # reruns
    C_R = cache(os.path.join(out, "rerun.jsonl"))
    if "RAND" in arms:   # RAND needs A's accepted deletions: settle A first
        arms = [x for x in arms if x != "RAND"] + ["RAND"]
    texts, logs = {}, {}
    byid = {it["id"]: it for it in items}
    for it in items:
        for arm in arms:
            k = f"{it['id']}|{arm}"
            if k in C_R:
                continue
            if arm == "SR":
                continue
            if arm == "RERUN":
                texts[k] = chat(R.tok, m0.build_prompt({"paragraphs": [{"title": d["title"], "paragraph_text": "".join(
                    u["text"] for u in d["units"][1:])} for d in it["docs"]], "question": it["question"]}), "low")
                logs[k] = None
                continue
            if arm == "ORACLE":
                docs = [(d["title"], "".join(u["text"] for u in d["units"][1:])) for d in it["docs"] if d["is_supporting"]]
                texts[k] = chat(R.tok, content_from(docs, it["question"]), "low")
                logs[k] = dict(accepted=[{"op": "oracle"}], rejected=[])
                continue
            if arm == "RAND":
                kA = f"{it['id']}|A"
                edited, log = rand_edit(it, C_R.get(kA) or {"log": logs.get(kA)})
                logs[k] = log
                if edited is None:
                    append(os.path.join(out, "rerun.jsonl"), dict(key=k, edited=False, log=log, final=it["base"]["final"]))
                    continue
                texts[k] = chat(R.tok, content_from(*edited), "low")
                continue
            if arm == "B_noq":
                kb = f"{it['id']}|B"
                edited, log = apply_edits(it, "B", C_E[kb]["obj"], keep_question=True)
                if edited is None or not log.get("question"):   # no question edit: same as B
                    append(os.path.join(out, "rerun.jsonl"), dict(key=k, edited=False, same_as_B=True, log=log, final=None))
                    continue
                logs[k] = log
                texts[k] = chat(R.tok, content_from(*edited), "low")
                continue
            edited, log = apply_edits(it, arm, C_E[k]["obj"])
            logs[k] = log
            if edited is None:
                append(os.path.join(out, "rerun.jsonl"), dict(key=k, edited=False, log=log, final=it["base"]["final"]))
                continue
            texts[k] = chat(R.tok, content_from(*edited), "low")
    if texts:
        gens = R.generate(texts, 2048, a.budget)
        for k, g in gens.items():
            m = re.search(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", g["raw"], re.S)
            append(os.path.join(out, "rerun.jsonl"), dict(key=k, edited=not k.endswith("|RERUN"), log=logs[k],
                                                          final=m.group(1).strip() if m else None, raw=g["raw"],
                                                          prompt_tokens=g["prompt_tokens"]))
    print("done", flush=True)


# ---------------------------------------------------------------- reports (CPU)
def merged(out, name):
    import glob
    d = {}
    for p in sorted(glob.glob(os.path.join(out, name)) + glob.glob(os.path.join(out, "shard*", name))):
        d.update(cache(p))
    return d


def cmd_pick_val(a):
    """Validation items: the 21 borrowed-wrong dev items plus 21 dev items right at baseline (seed 3)."""
    dev = load_items("dev")
    bor = [it["id"] for it in dev if borrowed(it)]
    right = sorted(it["id"] for it in dev if is_correct(it["base"]["final"], it))
    ids = sorted(bor + random.Random(3).sample(right, len(bor)))
    json.dump(ids, open(os.path.join(HERE, "val_ids.json"), "w"), indent=0)
    print(len(ids), "validation items:", len(bor), "borrowed +", len(bor), "right")


def kendall(x, y):
    """Kendall tau-b."""
    n, c, d, tx, ty = len(x), 0, 0, 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = x[i] - x[j], y[i] - y[j]
            if a == 0 and b == 0:
                continue
            if a == 0:
                tx += 1
            elif b == 0:
                ty += 1
            elif (a > 0) == (b > 0):
                c += 1
            else:
                d += 1
    den = math.sqrt((c + d + tx) * (c + d + ty))
    return (c - d) / den if den else float("nan")


def med(xs):
    xs = sorted(x for x in xs if x == x)
    return xs[len(xs) // 2] if xs else float("nan")


def cmd_validate_report(a):
    out = os.path.join(HERE, "out_val")
    items = {it["id"]: it for it in load_items("val")}
    S = merged(out, "scaling_kappa.jsonl")
    chk = merged(out, "checks.jsonl").get("hook")
    bor = [k for k in items if borrowed(items[k]) and k in S]
    allk = [k for k in items if k in S and not S[k].get("missing")]
    best = {k: max([abs(S[k]["units"][u]["d_out"]) for u in S[k]["units"]] or [0]) for k in allk}
    degen = sum(best[k] < 0.05 for k in allk)
    hit3 = sum(bool(borrowed_units(items[k]) & set(S[k]["osr"][:3])) for k in bor)
    hit5 = sum(bool(borrowed_units(items[k]) & set(S[k]["osr"])) for k in bor)
    tdoc = sum(bool({int(u.split(".")[0][1:]) for u in borrowed_units(items[k])} &
                    set(int(d) for d in sorted(S[k]["docs"], key=lambda d: S[k]["docs"][d]["d_out"])[:3])) for k in bor)
    pad_tau = {k: kendall([S[k]["docs"][d]["d_out"] for d in S[k]["docs"]], [S[k]["pad_docs"][d]["d_out"] for d in S[k]["docs"]]) for k in allk}
    floor_ratio = {k: med([abs(v["d_out"]) for v in S[k]["floor_docs"].values()]) /
                   max(1e-9, med([abs(v["d_out"]) for v in S[k]["docs"].values()])) for k in allk}
    floor_unit_ratio = {k: med([abs(S[k]["floor_units"][u]["d_out"]) / max(1e-9, abs(S[k]["units"][u]["d_out"]))
                                for u in S[k]["floor_units"]]) for k in allk}
    ks_tau = {k: kendall([S[k]["units"][u]["d_out"] for u in S[k]["sub"]], [S[k]["sub"][u]["d_out"] for u in S[k]["sub"]])
              for k in allk if len(S[k]["sub"]) >= 4}
    sign_agree = [((S[k]["units"][u]["d_out"] > 0) == (S[k]["sub"][u]["d_out"] > 0)) for k in allk for u in S[k]["sub"]]
    clear = [((S[k]["up"][u]["d_out"] > 0) != (S[k]["units"][u]["d_out"] > 0)) for k in allk for u in S[k]["up"]]
    # position: correlation (Kendall) between a scanned unit's token position and its delta, per item
    pos_tau = {k: kendall([S[k]["unit_pos"][u] for u in S[k]["units"]], [S[k]["units"][u]["d_out"] for u in S[k]["units"]]) for k in allk}
    r1 = degen <= len(allk) / 3
    r2 = med(pad_tau.values()) >= 0.7 and med(floor_ratio.values()) <= 0.5
    L = ["# Validation of the tracing measure (kappa x0.3, all layers, whole original output)", "",
         f"Items: {len(allk)} ({len(bor)} borrowed-wrong, {len(allk) - len(bor)} right at baseline)."]
    if chk:
        L.append(f"Hook check: hooked {chk['hooked']:.4f} vs original {chk['orig']:.4f}; kappa=1 {chk.get('kappa1', float('nan')):.4f}; "
                 f"kappa=0.3 on all content {chk.get('kappa03', float('nan')):.4f}.")
    L += ["", "| check | value | pre-registered rule |", "|---|---|---|",
          f"| items whose largest unit delta is < 0.05 nats | {degen}/{len(allk)} | R1: at most 1/3 -> {'PASS' if r1 else 'FAIL'} |",
          f"| padding test: Kendall tau of document deltas, {N_PAD} fillers prepended (median) | {med(pad_tau.values()):.2f} | R2a: >= 0.7 |",
          f"| position floor / real delta, documents (median of item medians) | {med(floor_ratio.values()):.2f} | R2b: <= 0.5 -> R2 {'PASS' if r2 else 'FAIL'} |",
          f"| position floor / real delta, listed units (median) | {med(floor_unit_ratio.values()):.2f} | descriptive |",
          f"| kappa vs substitution on listed units: Kendall tau (median) | {med(ks_tau.values()):.2f} | descriptive |",
          f"| kappa vs substitution: same sign | {sum(sign_agree)}/{len(sign_agree)} | descriptive |",
          f"| x3.0 reverses direction (clear labels) | {sum(clear)}/{len(clear)} | descriptive |",
          f"| unit position vs delta: Kendall tau (median) | {med(pos_tau.values()):.2f} | descriptive |",
          f"| borrowed: target unit in top-3 OSR | {hit3}/{len(bor)} | descriptive (old mid-band answer score: 5/21) |",
          f"| borrowed: target unit in OSR list (5) | {hit5}/{len(bor)} | descriptive |",
          f"| borrowed: target document in 3 most negative documents | {tdoc}/{len(bor)} | descriptive |",
          f"| median largest unit delta, borrowed / right | {med(best[k] for k in bor):.2f} / {med(best[k] for k in allk if k not in bor):.2f} | descriptive |",
          f"| scaling rows per item (median), seconds | {med(S[k]['rows'] for k in allk)}, {med(S[k]['secs'] for k in allk):.0f} | descriptive |"]
    verdict = ("GO: freeze, kappa without floor correction" if r1 and r2 else
               "STOP: R1 failed, report to user" if not r1 else
               "FLOOR: R2 failed; apply the floor correction if the padding test passes, else report to user")
    L += ["", f"**{verdict}**"]
    open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def boot_ci(vals, B, seed=0):
    import numpy as np
    v = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    m = v[idx].mean(1)
    return float(v.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def cmd_report(a):
    out = os.path.join(HERE, f"out_{a.items}")
    items = {it["id"]: it for it in load_items(a.items)}
    E, Rr = merged(out, "editor.jsonl"), merged(out, "rerun.jsonl")
    I = merged(out, "internals.jsonl")
    S = {}
    import glob
    for p in glob.glob(os.path.join(out, "scaling_*.jsonl")) + glob.glob(os.path.join(out, "shard*", "scaling_*.jsonl")):
        S.update(cache(p))
    chk = merged(out, "checks.jsonl").get("hook")
    order = ["RERUN", "SR", "T", "A", "B", "B_noq", "ORACLE", "RAND"]
    arms = [x for x in order if any(k.endswith("|" + x) for k in Rr)]
    ids = sorted(items)
    base = {i: is_correct(items[i]["base"]["final"], items[i]) for i in ids}
    bor = {i: borrowed(items[i]) for i in ids}

    def final(i, arm):
        r = Rr.get(f"{i}|{arm}")
        if arm == "B_noq" and r and r.get("same_as_B"):
            r = Rr.get(f"{i}|B")
        return None if r is None else r["final"]

    def corr(i, arm, contains_only=False):
        f = final(i, arm)
        if contains_only:
            return f is not None and any(m0.contains(f, g) for g in golds(items[i]))
        return is_correct(f, items[i])

    complete = {arm: [i for i in ids if f"{i}|{arm}" in Rr] for arm in arms}
    n_right, n_wrong = sum(base.values()), len(ids) - sum(base.values())
    L = [f"# Self-editing results: `{a.items}` ({len(ids)} items; {n_right} right, {n_wrong} wrong at baseline, "
         f"{sum(bor.values())} borrowed)", ""]
    if chk:
        L.append(f"Hook check: output log-prob hooked {chk['hooked']:.4f} vs original eager {chk['orig']:.4f}.")
    if I:
        L.append(f"Internals pass: median {sorted(v['secs'] for v in I.values())[len(I) // 2]:.1f}s per item.")
    if S:
        v = list(S.values())
        L.append(f"Key scaling (kappa, all layers, whole output): rows per item median {sorted(x['rows'] for x in v)[len(v) // 2]}, "
                 f"median {sorted(x['secs'] for x in v)[len(v) // 2]:.0f}s per item.")
    L += ["", "## Accuracy and net change vs BASE", "",
          "Correct = Contains or the answer inside a gold (user ruling). Net = fixed - broken per 100 items; 95% CI "
          f"paired bootstrap ({a.boot} resamples).", "",
          "| arm | items | accuracy | net /100 (95% CI) | fixed | broken | broken / right at base | accuracy, Contains only |",
          "|---|---|---|---|---|---|---|---|"]
    L.append(f"| BASE | {len(ids)} | {n_right / len(ids):.3f} | - | - | - | - | "
             f"{sum(any(m0.contains(items[i]['base']['final'] or '', g) for g in golds(items[i])) for i in ids) / len(ids):.3f} |")
    stats = {}
    for arm in arms:
        cs = complete[arm]
        d = [corr(i, arm) - base[i] for i in cs]
        mu, lo, hi = boot_ci(d, a.boot)
        fx = sum(x > 0 for x in d); br = sum(x < 0 for x in d)
        rb = sum(base[i] for i in cs)
        stats[arm] = dict(net=100 * mu, lo=100 * lo, hi=100 * hi, broken_rate=br / max(1, rb), n=len(cs))
        L.append(f"| {arm} | {len(cs)} | {sum(corr(i, arm) for i in cs) / len(cs):.3f} | {100 * mu:+.2f} "
                 f"({100 * lo:+.2f}, {100 * hi:+.2f}) | {fx} | {br} | {br / max(1, rb):.1%} | "
                 f"{sum(corr(i, arm, True) for i in cs) / len(cs):.3f} |")
    L += ["", "## Paired contrasts (per 100 items)", "", "| contrast | items | difference (95% CI) |", "|---|---|---|"]
    con = {}
    for x, y in [("A", "T"), ("B", "A"), ("B", "T"), ("A", "SR"), ("B", "SR"), ("T", "SR"), ("A", "RAND"), ("B", "B_noq")]:
        if x in arms and y in arms:
            cs = [i for i in ids if f"{i}|{x}" in Rr and f"{i}|{y}" in Rr]
            mu, lo, hi = boot_ci([corr(i, x) - corr(i, y) for i in cs], a.boot, seed=1)
            con[(x, y)] = (100 * mu, 100 * lo, 100 * hi)
            L.append(f"| {x} - {y} | {len(cs)} | {100 * mu:+.2f} ({100 * lo:+.2f}, {100 * hi:+.2f}) |")
    # bars
    L += ["", "## Pre-registered bars", ""]
    for arm, ref in (("A", "T"), ("B", "A")):
        if arm not in stats or (arm, ref) not in con:
            continue
        st, c = stats[arm], con[(arm, ref)]
        sr = con.get((arm, "SR"))
        vt = con.get((arm, "T"), (0, 0, 0))
        promising = (st["net"] >= 3 and st["lo"] > 0 and c[0] >= 1.5 and c[1] > 0 and sr is not None and sr[1] > 0
                     and st["broken_rate"] <= 0.03)
        not_useful = st["net"] <= 0 or vt[0] <= 0
        verdict = "PROMISING" if promising else ("NOT USEFUL" if not_useful else "IN BETWEEN")
        L.append(f"- **{arm}: {verdict}**. Net {st['net']:+.2f} (CI {st['lo']:+.2f}, {st['hi']:+.2f}); {arm}-{ref} "
                 f"{c[0]:+.2f} (CI {c[1]:+.2f}, {c[2]:+.2f}); {arm}-SR "
                 + (f"{sr[0]:+.2f} (CI {sr[1]:+.2f}, {sr[2]:+.2f})" if sr else "n/a")
                 + f"; {arm}-T {vt[0]:+.2f}; broken {st['broken_rate']:.1%} of right items.")
    if "T" in stats and "A" in stats:
        if stats["T"]["lo"] > 0 and con.get(("A", "T"), (0, -1, 0))[1] <= 0:
            L.append("- Editing helps but the numbers do not (T gains, A does not beat T).")
    # editor behaviour
    L += ["", "## Editor behaviour", "",
          "| arm | JSON ok | retried | flag on wrong | flag on right | edited wrong | edited right | ops accepted | "
          "ops rejected | gold unit deleted (items) | non-gold share of deleted/replaced units | editor gen tokens (median) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rej_all, qedits = collections.Counter(), []
    for arm in [x for x in ("T", "A", "B") if x in arms]:
        ek = [f"{i}|{arm}" for i in ids if f"{i}|{arm}" in E]
        ok = sum(E[k]["obj"] is not None for k in ek); ret = sum(E[k]["retried"] for k in ek)
        flag = {k.split("|")[0]: bool(E[k]["obj"] and E[k]["obj"].get("overshadowing")) for k in ek}
        fw = sum(flag[i] for i in flag if not base[i]); fr = sum(flag[i] for i in flag if base[i])
        nw = sum(1 for i in flag if not base[i]); nr = sum(1 for i in flag if base[i])
        ed = {i: bool(Rr.get(f"{i}|{arm}", {}).get("edited")) for i in flag}
        ew = sum(ed[i] for i in ed if not base[i]); er = sum(ed[i] for i in ed if base[i])
        acc = rej = gold_del = 0; touched = nongold = 0
        for i in flag:
            lg = (Rr.get(f"{i}|{arm}") or {}).get("log") or {}
            acc += len(lg.get("accepted", [])); rej += len(lg.get("rejected", []))
            for r in lg.get("rejected", []):
                rej_all[(arm, str(r[1]).split(":")[0])] += 1
            gold = {u["uid"] for d in items[i]["docs"] if d["is_supporting"] for u in d["units"]}
            us = [op["unit"] for op in lg.get("accepted", []) if op.get("op") in ("delete", "replace") and str(op.get("unit", "")).startswith("D")]
            touched += len(us); nongold += sum(u not in gold for u in us)
            gold_del += any(u in gold for u in us if True)
            if lg.get("question"):
                qedits.append((f"{i}|{arm}", items[i]["question"], lg["question"]))
        gt = sorted(E[k]["gen_tokens"] for k in ek)
        L.append(f"| {arm} | {ok}/{len(ek)} | {ret} | {fw}/{nw} | {fr}/{nr} | {ew}/{nw} | {er}/{nr} | {acc} | {rej} | "
                 f"{gold_del} | {nongold / max(1, touched):.2f} ({touched} units) | {gt[len(gt) // 2] if gt else '-'} |")
    L += ["", "Rejected ops by reason: " + (", ".join(f"{x}/{r}: {n}" for (x, r), n in sorted(rej_all.items())) or "none"), "",
          f"Question edits accepted (B): {len(qedits)} of {sum(1 for i in ids if (Rr.get(f'{i}|B') or {}).get('edited'))} edited B items"]
    L += [f"- `{k}`: {q0!r} -> {q1!r}" for k, q0, q1 in qedits]
    if "RERUN" in arms:
        same = sum(final(i, "RERUN") == items[i]["base"]["final"] for i in complete["RERUN"])
        L.append(f"\nRERUN identical final answer: {same}/{len(complete['RERUN'])}.")
    # answer-type strata and destructive edits
    cat = {i: category(items[i]) for i in ids}
    cats = ["right", "distractor-source", "relevant-source", "other-wrong"]
    L += ["", "## By answer type", "",
          "distractor-source: the wrong answer is only in non-supporting documents (deleting the overshadower is fine). "
          "relevant-source: the wrong answer is in a supporting document or the question (the overshadower is needed "
          "text). Destructive = an accepted delete or replace of a supporting-document unit or a question unit.", "",
          "| arm | " + " | ".join(f"{c} (n={sum(cat[i] == c for i in ids)}): correct / edited / destructive / fixes without destructive" for c in cats) + " |",
          "|---|" + "---|" * len(cats)]
    rel_net = {}
    for arm in arms:
        cs = complete[arm]
        cells = []
        for c in cats:
            xs = [i for i in cs if cat[i] == c]
            lg = {i: (Rr.get(f"{i}|{arm}") or {}).get("log") for i in xs}
            dz = {i: bool(destructive(items[i], lg[i])) for i in xs}
            fx = sum((not base[i]) and corr(i, arm) and not dz[i] for i in xs)
            cells.append(f"{sum(corr(i, arm) for i in xs)} / {sum(bool((Rr.get(f'{i}|{arm}') or {}).get('edited')) for i in xs)} / "
                         f"{sum(dz.values())} / {fx}")
            if c == "relevant-source":
                rel_net[arm] = 100 * sum(corr(i, arm) - base[i] for i in xs) / max(1, len(xs))
        L.append(f"| {arm} | " + " | ".join(cells) + " |")
    dright = {arm: sum(bool(destructive(items[i], (Rr.get(f"{i}|{arm}") or {}).get("log"))) for i in complete[arm] if base[i])
              / max(1, sum(base[i] for i in complete[arm])) for arm in arms}
    L += ["", "Relevance bars (pre-registered with the 2026-12-11 relevance design): net on relevant-source items >= 0, "
          "and destructive edits on at most 10% of items right at baseline."]
    for arm in [x for x in ("T", "A", "B") if x in arms]:
        ok = rel_net.get(arm, 0) >= 0 and dright[arm] <= 0.10
        L.append(f"- {arm}: relevant-source net {rel_net.get(arm, 0):+.1f}/100, destructive on right {dright[arm]:.1%} -> "
                 f"{'PASS' if ok else 'FAIL'} (a FAIL means the arm cannot be PROMISING)")
    # subsets
    L += ["", "## Subsets (share correct after the arm)", "", "| arm | borrowed wrong | other wrong | right at base | " +
          " | ".join(sorted({items[i]['base'].get('hop', i.split('__')[0]) for i in ids})) + " (net /100) |",
          "|---|---|---|---|" + "---|" * len(sorted({i.split('__')[0] for i in ids}))]
    hops = sorted({i.split("__")[0] for i in ids})
    for arm in arms:
        cs = complete[arm]
        g = lambda f: [i for i in cs if f(i)]
        sb, so, sr_ = g(lambda i: bor[i]), g(lambda i: not base[i] and not bor[i]), g(lambda i: base[i])
        rate = lambda xs: f"{sum(corr(i, arm) for i in xs)}/{len(xs)}"
        hp = " | ".join(f"{100 * sum(corr(i, arm) - base[i] for i in g(lambda i, h=h: i.startswith(h + '__'))) / max(1, len(g(lambda i, h=h: i.startswith(h + '__')))):+.1f}" for h in hops)
        L.append(f"| {arm} | {rate(sb)} | {rate(so)} | {rate(sr_)} | {hp} |")
    if a.items == "smoke":
        L += ["", "## Per item", ""]
        for k in sorted(Rr):
            it = items[k.split("|")[0]]
            obj = (E.get(k) or {}).get("obj") or {}
            L.append(f"- `{k}` gold {it['base']['gold']!r} | base {it['base']['final']!r} -> {Rr[k]['final']!r} | "
                     f"flag {obj.get('overshadowing')} | ops {json.dumps(obj.get('edits'))[:300] if obj else (E.get(k) or {}).get('err')} | "
                     f"reason {str(obj.get('reason'))[:200]!r}")
    open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pick_smoke", "run", "report", "validate_report", "pick_val"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--items", default="smoke")
    ap.add_argument("--arms", default="RERUN,T,A,B")
    ap.add_argument("--band", default="mid")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_bs", type=int, default=8)
    ap.add_argument("--scale_bs", type=int, default=8)
    ap.add_argument("--budget", type=float, default=1.5e8)
    ap.add_argument("--editor_max_new", type=int, default=4096)
    a = ap.parse_args()
    {"pick_smoke": cmd_pick_smoke, "run": cmd_run, "report": cmd_report, "validate_report": cmd_validate_report,
     "pick_val": cmd_pick_val}[a.cmd](a)
