"""OLMo port check for the M3-SQ tracer (p7_internal.Tracer olmo path; 2026-12-02).
1. capture: per-layer reconstruction error of the answer-position attention output from per-token contributions
2. block mode, partner removed: logits equal the generic 4D-mask removal of p22_m4_generic.py
3. Scaler (p10_scale) at alpha = 1 changes nothing; at alpha ~ 0 on the partner it matches removal
  python p36_portcheck.py --model allenai/Olmo-3-7B-Instruct
"""
import argparse, re, sys
sys.path.insert(0, ".")
import torch
import p2_selfread as P2
from common import read_jsonl
from p7_internal import Tracer, tokens_in
from p10_scale import Scaler
from p22_m4_generic import mask_for
torch.set_grad_enabled(False)
a = argparse.ArgumentParser(); a.add_argument("--model", required=True); args = a.parse_args()
lm = P2.LM(args.model, "auto"); tr = Tracer(lm); sc = Scaler(lm)
items = [x for x in read_jsonl("out_opt/items_prot.jsonl") if x.get("partner") and x["partner"] in x["user"]][:: 200][:6]
bad = 0
fwd = lambda xx, **kw: lm.model(input_ids=torch.tensor([xx], device=lm.dev), use_cache=False, **kw).logits[0, -1].float()
for it in items:
    u = it["user"]; prompt = lm.answer_prompt(u); ids, offs = lm.encode(prompt); r0 = prompt.find(u); T = len(ids)
    m = re.search(re.escape(it["partner"]), u); X = tokens_in(offs, r0 + m.start(), r0 + m.end())
    z0 = fwd(ids)
    tr.reset(); tr.mode, tr.T1, tr.qend = "capture", T - 1, None
    fwd(ids); tr.mode = None
    err = max(tr.err.values())
    tr.mode, tr.blk_src, tr.blk_from, tr.blk_full = "block", X, 0, True
    tr.blk_q = [p for p in range(X[0] + 1, T) if p not in set(X)]
    zb = fwd(ids); tr.mode = None
    mk = mask_for(T, X, lm.dev, torch.bfloat16)
    zm = lm.model(input_ids=torch.tensor([ids], device=lm.dev), attention_mask=mk, use_cache=False).logits[0, -1].float()
    sc.alpha = torch.ones(T); z1 = fwd(ids)
    al = torch.ones(T); al[X] = 1e-6; sc.alpha = al; zs = fwd(ids); sc.alpha = None
    tk = lambda z: lm.tok.decode([int(z.argmax())])
    print(f"[port] {u[:55]!r}: capture max rel err {err:.4f}; block vs mask removal max|d| {float((zb - zm).abs().max()):.3f} "
          f"(top {tk(zb)!r}/{tk(zm)!r}); scaler a=1 vs native {float((z1 - z0).abs().max()):.3f}; scaler a~0 vs removal "
          f"{float((zs - zm).abs().max()):.3f} (top {tk(zs)!r}); native top {tk(z0)!r}", flush=True)
    mg = lambda z: float(z.topk(2).values[0] - z.topk(2).values[1])        # near-tie: top-2 margin within bf16 noise
    bad += (err >= 1e-2) + (float((zb - zm).abs().max()) >= 0.5) + (float((z1 - z0).abs().max()) >= 0.5) \
        + (tk(zb) != tk(zm) and mg(zm) >= 0.5) + (tk(z1) != tk(z0) and mg(z0) >= 0.5)
print(f"[port] {'PASS' if not bad else f'FAIL ({bad} failed checks)'}", flush=True)
sys.exit(1 if bad else 0)
