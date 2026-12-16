"""
Phase 0 shared primitives: model loading, prompt formatting, answer scoring,
the per-row kappa probe, and word-level probe units.

Kappa here is the same intervention as tracer_app_v6/intervention.py
(method="kappa"): after RoPE, the key vector at a target position is multiplied
by kappa, which scales that position's pre-softmax score column by exactly kappa
for every query. Two differences from the tracer app:
  * kappa is a (batch, seq) tensor, so each batch row can scale a DIFFERENT
    position -> many probes per forward pass;
  * it is applied in ALL layers (the tracer's kappa patch also ends up applying
    to all layers, because it replaces one module-global function).
"""
from __future__ import annotations

import json
import os
import re
import string
import sys
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HOME", "/home/marie/.ssh/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODEL_7B = "allenai/OLMo-2-1124-7B-Instruct"
MODEL_TEST = "allenai/OLMo-2-0425-1B"
INSTRUCTION = "Answer with only the answer, no explanation."


# --------------------------------------------------------------------- model
def load_model(name: str, device: str = "cpu", dtype: Optional[str] = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if dtype is None:
        dtype = "float32" if device == "cpu" else "bfloat16"
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # load straight onto the target device so GPU memory is claimed immediately
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=getattr(torch, dtype), attn_implementation="sdpa",
        device_map={"": device} if device != "cpu" else None,
    )
    model.eval()
    return model, tok


def format_prompt(tok, user_msg: str) -> str:
    """Chat-formatted prompt string; the instruction is appended to the user turn."""
    content = f"{user_msg}\n\n{INSTRUCTION}"
    if tok.chat_template:
        return tok.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
    return f"{tok.bos_token}Question: {content}\nAnswer:"


# ------------------------------------------------------------------- scoring
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans({c: " " for c in string.punctuation})


def normalize(s: str) -> str:
    s = s.lower().translate(_PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def first_line(s: str) -> str:
    """The answer proper: short-answer prompts are scored on their first line."""
    s = s.strip()
    return s.split("\n")[0].strip() if s else s


_NON_ANSWER = re.compile(r"^(no|yes|none|unknown|n a|not sure|i don t know|i do not know|"
                         r"sorry|i m sorry|i cannot|i can t|i am not|there is no|it is not)\b")


def is_non_answer(s: str) -> bool:
    """Gold-free filter for outputs that are not an attempted answer (refusals,
    yes/no, rambling). Such errors are not overshadowing and are excluded."""
    n = normalize(first_line(s))
    return (not n) or bool(_NON_ANSWER.match(n)) or len(n.split()) > 12


def alias_match(generation: str, aliases: Sequence[str]) -> bool:
    """True iff some normalized alias is a word-boundary substring of the
    normalized generation (standard PopQA containment check)."""
    g = f" {normalize(generation)} "
    for a in aliases:
        na = normalize(a)
        if na and f" {na} " in g:
            return True
    return False


# ---------------------------------------------------------------- generation
@torch.no_grad()
def greedy_batch(model, tok, prompts: List[str], max_new_tokens: int = 16) -> List[Dict]:
    """Greedy answers for a batch of formatted prompts (left padding)."""
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(
        **enc, do_sample=False, max_new_tokens=max_new_tokens,
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
    )
    res = []
    for row in out[:, enc.input_ids.shape[1]:].tolist():
        ids = []
        for t in row:
            if t in (tok.eos_token_id, tok.pad_token_id):
                break
            ids.append(t)
        res.append({"ids": ids, "text": first_line(tok.decode(ids, skip_special_tokens=True))})
    return res


@torch.no_grad()
def greedy_continue(model, tok, ids: List[int], max_new_tokens: int = 16) -> List[int]:
    x = torch.tensor([ids], device=model.device)
    out = model.generate(
        input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
        max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
    )
    new = []
    for t in out[0, len(ids):].tolist():
        if t in (tok.eos_token_id, tok.pad_token_id):
            break
        new.append(t)
    return new


# --------------------------------------------------------------- kappa patch
class KappaPatch:
    """Per-row multiplicative scaling of post-RoPE keys, all layers.

    Usage:
        with KappaPatch(model) as kp:
            kp.kappa = tensor(B, T)   # 1.0 = no change; None = off
            model(ids.expand(B, -1))
    """

    def __init__(self, model):
        attn = None
        for m in model.modules():
            if type(m).__name__.endswith("Attention"):
                attn = m
                break
        if attn is None:
            raise RuntimeError("no attention module found")
        self.g = vars(sys.modules[type(attn).__module__])
        if "apply_rotary_pos_emb" not in self.g:
            raise RuntimeError(f"apply_rotary_pos_emb not in {type(attn).__module__}")
        self.orig = self.g["apply_rotary_pos_emb"]
        self.kappa: Optional[torch.Tensor] = None

    def _patched(self, q, k, cos, sin, *args, **kwargs):
        q, k = self.orig(q, k, cos, sin, *args, **kwargs)
        if self.kappa is not None:
            kap = self.kappa[:, : k.shape[-2]].to(device=k.device, dtype=k.dtype)
            k = k * kap[:, None, :, None]
        return q, k

    def __enter__(self):
        self.g["apply_rotary_pos_emb"] = self._patched
        return self

    def __exit__(self, *exc):
        self.g["apply_rotary_pos_emb"] = self.orig
        self.kappa = None
        return False


@torch.no_grad()
def answer_logp(model, ids: torch.Tensor, kp: Optional[KappaPatch] = None,
                kappa: Optional[torch.Tensor] = None, chunk: int = 16) -> torch.Tensor:
    """log-softmax at the last position. ids: (1, T). kappa: (B, T) or None.
    Returns (B, V) float32 (B=1 when kappa is None)."""
    if kappa is None:
        if kp is not None:
            kp.kappa = None
        return F.log_softmax(model(ids).logits[:, -1, :].float(), dim=-1)
    outs = []
    for s in range(0, kappa.shape[0], chunk):
        kc = kappa[s : s + chunk]
        kp.kappa = kc
        logits = model(ids.expand(kc.shape[0], -1)).logits[:, -1, :].float()
        outs.append(F.log_softmax(logits, dim=-1))
    kp.kappa = None
    return torch.cat(outs, 0)


def smooth_gate(delta: torch.Tensor, tau: float = 0.2, temp: float = 0.1) -> torch.Tensor:
    """Same dead-zone gate as the tracer's contrastive decoding."""
    return delta * torch.sigmoid((delta.abs() - tau) / temp)


# --------------------------------------------------------------------- units
def word_units(tok, prompt: str, region: tuple, spans: Dict[str, tuple]) -> List[Dict]:
    """Word-level probe units inside the character `region` of `prompt`.

    A unit is the set of token positions whose characters fall in one
    whitespace-delimited word. Each unit gets a role from `spans`
    (name -> (start, end) char range); words outside every span get role "Q".
    """
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", prompt[region[0]:region[1]])]
    words = [(a + region[0], b + region[0]) for a, b in words]
    units = []
    for ws, we in words:
        pos = [i for i, (a, b) in enumerate(enc.offset_mapping) if b > a and a < we and b > ws]
        if not pos:
            continue
        role = "Q"
        for name, (ss, se) in spans.items():
            if ws < se and we > ss:
                role = name
                break
        units.append({"positions": pos, "text": prompt[ws:we], "role": role})
    return units


# ---------------------------------------------------------- commit position
_STOP = set("the a an is was are were of for in on at by to and or it its he she his her they "
            "their this that answer answers who what which born genre city country capital "
            "director screenwriter producer composer author father mother sport religion "
            "occupation".split())


def commit_offset(tok, answer_ids: List[int], prompt: str) -> int:
    """Index into the generated answer of its first CONTENT token.

    Gold-free heuristic: skip leading tokens whose word is a stopword or
    appears in the prompt (lead-ins such as "The director of X is ...").
    Returns 0 for a compliant short answer.
    """
    prompt_words = {normalize(w) for w in prompt.split()}
    # group tokens into words: a new word starts at token 0 or at a token whose
    # text begins with whitespace
    starts = [i for i, t in enumerate(answer_ids)
              if i == 0 or tok.decode([t])[:1].isspace()]
    for j, s in enumerate(starts):
        e = starts[j + 1] if j + 1 < len(starts) else len(answer_ids)
        w = normalize(tok.decode(answer_ids[s:e]))
        if w and any(x not in _STOP and x not in prompt_words for x in w.split()):
            return s
    return 0


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
