import sys; sys.path.insert(0, "/mnt/nlpgpu-io1/data/mariey/musique_edit")
import torch, m11_olmo_amprules as M, m8_olmo_combo as C8, m3_olmo_e2e as E, p56_ascale as A, p58_ascale_r3 as R3
R3.register3(); m, tok = A.tiny_model(); rn = M.make_runner(m, tok)
ids, _ = rn.encode(rn.chat("Document one says Paris is in France and Lyon is in France too. Question: where is Lyon?"))
T = len(ids); tf = (ids[-3:],)
lp = lambda cs: E.evaluate2(rn, ids, C8.Edit8(cs, T) if cs else None, tf)["lp_tf"][0]
hs = {0: torch.tensor([0, 1]), rn.L - 1: torch.tensor([m.config.num_attention_heads - 1])}
sp, dp = torch.arange(20, 25), torch.arange(30, 34)
ctrl = lp([C8.Comp("key", sp, torch.full((5,), 0.1), hs)]); pl = lp([]); fc = lp([M.RComp(dp, sp, 0.1, hs, force=True)])
print("dtype", next(m.parameters()).dtype, "plain", pl, "control", ctrl, "forced", fc, "control-plain", ctrl - pl)
