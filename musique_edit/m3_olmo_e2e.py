"""End-to-end M3-SQ-W with edit variants on OLMo-3.1-32B-Instruct's MuSiQue dev (PREREG_MUSIQUE.md, "End-to-end M3-SQ-W
and edit variants", pre-registered 2026-12-12 before any code or run).

  python m3_olmo_e2e.py run --part i --nparts n   # GPU: steps 1-5 per item, 16 edit arms (resumes)
  python m3_olmo_e2e.py report                    # CPU: out_e2e/report.md
  python m3_olmo_e2e.py selftest                  # CPU: tiny random OLMo-3 (pred = dense reference, growth, end-to-end)

Steps as the plan doc and p12_m3.py (M3-SQ-W, current step 4, --subject selfq): capture signals (p56_ascale.Capture),
subject by self-query, candidate spans by s share - b share with growth and the read filter, S^ = first candidate,
graded edit. No removal test, decision or veto: every prompt is edited.
"""
import argparse
import collections
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE0 = os.environ.get("SELFEDIT_PHASE0", "/blue/schroedern/mariey.upenn/selfedit/phase0")   # override on another cluster
sys.path.insert(0, HERE)
sys.path.insert(0, PHASE0)
import m0_baseline as m0          # noqa: E402
import m0_olmo as mo              # noqa: E402

OUT = os.path.join(HERE, "out_e2e")
K = 5                 # candidates kept (the method's own K = 2 are the first two); amendment 2026-12-12
K_HEADS = 64
ALPHAS = (0.5, 0.25, 0.1, 0.05, 0.02, 0.0)
POWERS = (0.5, 0.1)
MAX_NEW = mo.MAX_NEW
SELFQ = ('Here is a question: "{u}"\nThe last sentence asks for a fact about one entity. Which entity is it? Reply with '
         "that entity's name exactly as written in the question (not the answer, not a category word) and nothing else.")
ARMS1 = (["formula"] + [f"a{a:g}" for a in ALPHAS] + [f"sel a{a:g}" for a in ALPHAS] + ["log"] + [f"power {g:g}" for g in POWERS]
         + ["mlp 0"])
ARMS_SUB = ["formula", "a0.5", "a0.1", "a0", "log", "power 0.1", "mlp 0"]
MLP_BLOCKS = (0, 32)
KS = {1: ARMS1, 5: ARMS1}            # joint edit on the union of the first k candidates (user, 2026-12-12: k = 1 and 5)
ARMS = [f"k{k} {a}" for k, arms in KS.items() for a in arms]


# ------------------------------------------------------------------------------------------------ items
def load_items():
    import m1_olmo_cause as M
    lab = {}
    for l in open(os.path.join(mo.OUT, "labels_final.jsonl")):
        x = json.loads(l)
        lab[x["id"]] = x
    ov = json.load(open(os.path.join(mo.OUT, "k5_overrides.json")))
    C = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(mo.OUT, "cause.jsonl"))}
    out = []
    for r, g, a in M.load_dev():
        i = r["id"]
        k5 = lab.get(i, {}).get("k5")
        if i in ov:
            k5 = ov[i]["label"]
        if k5 == "bad gold":
            continue
        cause, loose = M.label(a, C[i])
        right = a["cat"] == "right" or k5 == "scoring artefact"
        conf = cause == "overshadowing by a distractor" and k5 == "stands"
        out.append({"r": r, "g": g, "a": a, "c": C[i], "cause": "right" if right else cause, "k5": k5,
                    "base_right": right, "confirmed": conf, "loose_stands": bool(loose) and k5 == "stands" and not conf})
    return out


# ------------------------------------------------------------------------------------------------ signals
class PredCap:
    """pred[t] = mean over layers < Lp of M_l[t, t-1], M_l[r, t] = sum_h A_h(r, t) ||v_h(t)||, row-normalised (the read
    matrix of p7_internal.Tracer / p12_m3.py). Full prefill only."""

    def __init__(self, T, Lp, chunk=256):
        self.T, self.Lp, self.chunk = T, Lp, chunk
        self.acc = None

    def layer(self, module, l, q, k, v, sw, scaling):
        import torch
        T = self.T
        if l >= self.Lp or q.shape[2] != T or k.shape[2] != T:
            return
        q0, k0, v0 = q[0], k[0], v[0]
        vn = v0.float().norm(dim=-1)
        acc = torch.zeros(T, device=q0.device)
        for c0 in range(1, T, self.chunk):
            R = torch.arange(c0, min(T, c0 + self.chunk), device=q0.device)
            km = int(R.max()) + 1
            s = torch.einsum("hcd,htd->hct", q0[:, R].float(), k0[:, :km].float()) * scaling
            kp = torch.arange(km, device=q0.device)[None, :]
            ok = kp <= R[:, None]
            if sw is not None:
                ok = ok & (kp > R[:, None] - sw)
            A = s.masked_fill(~ok[None], float("-inf")).softmax(-1)
            M = (A * vn[:, None, :km]).sum(0)
            M = M / M.sum(-1, keepdim=True).clamp_min(1e-9)
            acc[R] = M[torch.arange(len(R), device=q0.device), R - 1]
        self.acc = acc.cpu() if self.acc is None else self.acc + acc.cpu()


def full_pass(rn, ids, Lp):
    """One plain prefill: all logits (p_next), pred (PredCap), and the final state at T-1 for the gradient (rn.hL)."""
    import p56_ascale as A
    torch = rn.torch
    T = len(ids)
    A.STATE.cap = PredCap(T, Lp)
    rn._grab = T - 1
    try:
        lg = rn.model(input_ids=torch.tensor([ids], device=rn.dev), use_cache=False, logits_to_keep=0).logits[0]
        pred = (A.STATE.cap.acc / Lp).numpy()
    finally:
        A.STATE.cap = None
        rn._grab = None
    lp = lg[:-1].float().log_softmax(-1).gather(1, torch.tensor(ids[1:], device=lg.device)[:, None])[:, 0].exp()
    p_next = np.concatenate([[0.0], lp.cpu().numpy()])
    t_star = int(lg[-1].float().argmax())
    rn.n_prefill += 1
    return p_next, pred, t_star


# ------------------------------------------------------------------------------------------------ step 4
def candidates(reg, score, bshare, p_next, pred, piece, R_all):
    """p12_m3.py: seeds by falling score outside the subject; growth; read filter; keep K."""
    regs = set(reg)
    med = float(np.median(pred[reg[1:]])) if len(reg) > 1 else 1.0
    joins = lambda t: t in regs and (t - 1) in regs and (piece(t) or p_next[t] >= 0.5 or pred[t] > med)

    def grow(seed, forbid=frozenset()):
        sp = [seed]
        while joins(sp[0]) and sp[0] - 1 not in forbid:
            sp.insert(0, sp[0] - 1)
        while joins(sp[-1] + 1) and sp[-1] + 1 not in forbid:
            sp.append(sp[-1] + 1)
        return sp
    cands, used = [], set(R_all)
    for seed in sorted([i for i in reg if i not in R_all], key=lambda i: -score[i]):
        if len(cands) == K:
            break
        if seed in used:
            continue
        sp = grow(seed, forbid=frozenset(used))
        used |= set(sp)
        if float(np.mean(bshare[sp])) >= 1.0 / len(reg):
            continue
        cands.append(sp)
    return cands, grow


def subject(rn, user, offs, r0, reg, ids, score, grow):
    from common import normalize
    regs = set(reg)
    sq = rn.encode(rn.chat(SELFQ.format(u=user)))[0]
    reply = rn.tok.decode(mo.greedy(rn, sq, 24), skip_special_tokens=True)
    rep = reply.strip().strip('"').strip("'").rstrip(".").strip()
    a = user.find(rep) if rep else -1
    if a < 0 and rep:
        m_ = re.search(re.escape(rep), user, flags=re.I)
        a = m_.start() if m_ else -1
    src, r_span = "fallback", None
    if a >= 0:
        import p56_ascale as A
        sp = [i for i in A.tokens_in(offs, r0 + a, r0 + a + len(rep)) if i in regs]
        if sp:
            r_span, src = sp, "selfq"
    if r_span is None:
        r_span = grow(min(reg, key=lambda i: score[i]))
    R_all = set(r_span)
    key = normalize(rn.tok.decode([ids[i] for i in r_span]))
    if key:
        for st in reg:
            for L2 in range(max(1, len(r_span) - 1), len(r_span) + 2):
                win = list(range(st, st + L2))
                if all(x in regs for x in win) and normalize(rn.tok.decode([ids[x] for x in win])) == key:
                    R_all |= set(win)
    return R_all, r_span, src, reply


# ------------------------------------------------------------------------------------------------ edited answer
def evaluate2(rn, ids, edit, tf, mlp=None):
    """Prefill under `edit`, greedy up to MAX_NEW (EOS stops), answer = first non-empty line; teacher-forced log p of each
    sequence in tf from the same prompt cache."""
    import p56_ascale as A
    from transformers import DynamicCache
    torch = rn.torch
    import p58_ascale_r3 as R3
    T = len(ids)
    A.STATE.edit = edit
    R3.MLPST["e"] = mlp
    try:
        cache = DynamicCache()
        z = rn._fwd(ids, cache)[-1]
        rn.n_prefill += 1
        first = z
        gen = []
        while len(gen) < MAX_NEW:
            t = int(z.argmax())
            if t in rn.eos:
                break
            gen.append(t)
            z = rn._fwd([t], cache)[-1]
        lps = []
        for seq in tf:
            cache.crop(T)
            lp = float(first.log_softmax(-1)[seq[0]])
            if len(seq) > 1:
                zz = rn._fwd(seq[:-1], cache, keep=len(seq) - 1).log_softmax(-1)
                lp += float(zz.gather(1, torch.tensor(seq[1:], device=zz.device)[:, None]).sum())
            lps.append(lp)
    finally:
        A.STATE.edit = None
        R3.MLPST["e"] = None
    text = rn.tok.decode(gen, skip_special_tokens=True)
    return {"text": text, "final": mo.parse(text), "lp_tf": lps}


def where(user, r, pos_chars):
    """Location of a char offset in the user message: instruction / document i / question."""
    d0 = user.find("# Documents")
    q0 = user.rfind("# Question")
    if pos_chars < d0:
        return "instruction", None
    if pos_chars >= q0:
        return "question", None
    cur = d0
    for i, p in enumerate(r["paragraphs"]):
        s = f"Document {i + 1}: {p['title']}\n{p['paragraph_text']}"
        a = user.find(s, cur)
        if a <= pos_chars < a + len(s):
            return "document", i
        cur = a + len(s) if a >= 0 else cur
    return "documents (gap)", None


def run_item(rn, it):
    import p56_ascale as A
    import p58_ascale_r3 as R3
    torch = rn.torch
    t0 = time.time()
    rn.n_prefill = 0
    r, g = it["r"], it["g"]
    user = m0.build_prompt(r)
    prompt = rn.chat(user)
    ids, offs = rn.encode(prompt)
    T = len(ids)
    L = rn.L
    pseudo = {"subset": "shared", "question": r["question"], "user": user}
    r0 = prompt.find(user)
    qs = r0 + user.rindex(r["question"])
    qe = qs + len(r["question"].rstrip()) - 1
    qend = A.tokens_in(offs, qe, qe + 1)[-1]
    reg = [i for i, (s, e) in enumerate(offs) if s >= r0 and i < qend and e > s]
    p_next, pred, t_star = full_pass(rn, ids, max(1, 3 * L // 16))      # 12 of 64 layers
    cap = rn.capture(ids, qend, t_star)

    def share(v):
        v = np.clip(np.asarray(v, float), 0, None)
        o = np.zeros(T)
        tot = v[reg].sum()
        if tot > 0:
            o[reg] = v[reg] / tot
        return o
    bshare, sshare = share(cap["B"].numpy()), share(cap["s2"].numpy())
    score = sshare - bshare
    tok_s = [rn.tok.decode([i]) for i in ids]
    piece = lambda t: bool(tok_s[t]) and not tok_s[t][0].isspace() and tok_s[t][0].isalnum()
    _, grow = candidates(reg, score, bshare, p_next, pred, piece, set())
    R_all, r_span, src, reply = subject(rn, user, offs, r0, reg, ids, score, grow)
    cands, _ = candidates(reg, score, bshare, p_next, pred, piece, R_all)
    rec = {"id": r["id"], "T": T, "region": len(reg), "subject": rn.tok.decode([ids[i] for i in r_span]),
           "subject_src": src, "selfq_reply": reply,
           "cands": [{"text": rn.tok.decode([ids[i] for i in sp]), "pos": [int(x) for x in sp],
                      "b": float(bshare[sp].sum()), "s": float(sshare[sp].sum()),
                      "where": where(user, r, offs[sp[0]][0] - r0)} for sp in cands]}
    golds = [r["answer"]] + list(r.get("answer_aliases") or [])
    tf = (rn.answer_ids(g["final"] or " "), rn.answer_ids(r["answer"]))
    plain = evaluate2(rn, ids, None, tf)
    rec["plain"] = {"answer": plain["final"], "margin": plain["lp_tf"][1] - plain["lp_tf"][0],
                    "same_as_baseline": m0.norm(plain["final"]) == m0.norm(g["final"])}
    arms = {}
    if not cands:
        rec["no_candidate"] = True
        for a_ in ARMS:
            arms[a_] = dict(rec["plain"], alpha=1.0, no_edit=True)
        rec["arms"] = arms
        rec["seconds"] = round(time.time() - t0, 1)
        rec["n_prefill"] = rn.n_prefill
        return rec
    la = lambda a_: math.log(a_) if a_ > 0 else float("-inf")

    def pack(ev, **kw):
        return {"answer": ev["final"], "margin": ev["lp_tf"][1] - ev["lp_tf"][0], **kw}
    done, unions = {}, {}
    for k, arm_list in KS.items():
        U = sorted(set().union(*[set(c_) for c_ in cands[:k]]))
        Ut = torch.tensor(U, dtype=torch.long)
        b, s = float(bshare[U].sum()), float(sshare[U].sum())
        a_f = min(1.0, b / s) if s > 0 else 1.0
        hs = cap["AV"][:, :, U].sum(-1)
        Hn = hs.shape[1]
        flat = torch.topk(hs.flatten(), min(K_HEADS, hs.numel() // 4)).indices.tolist()
        sel = {}
        for f in flat:
            sel.setdefault(f // Hn, []).append(f % Hn)
        sel = {l: torch.tensor(sorted(v_), dtype=torch.long) for l, v_ in sel.items()}
        unions[k] = {"n_spans": min(k, len(cands)), "n_tokens": len(U), "alpha_formula": a_f}
        for arm in arm_list:
            key = (tuple(U), arm)                        # fewer than k candidates: same union, reuse
            if key not in done:
                if arm == "formula":
                    done[key] = (dict(rec["plain"], alpha=a_f, no_edit=True) if a_f >= 1.0 else
                                 pack(evaluate2(rn, ids, A.Edit(Ut, [la(a_f)] * L), tf), alpha=a_f))
                elif arm.startswith("sel a"):
                    a_ = float(arm[5:])
                    done[key] = pack(evaluate2(rn, ids, A.Edit(Ut, [la(a_)] * L, sel), tf), alpha=a_)
                elif arm.startswith("a"):
                    a_ = float(arm[1:])
                    done[key] = pack(evaluate2(rn, ids, A.Edit(Ut, [la(a_)] * L), tf), alpha=a_)
                elif arm == "mlp 0":
                    me = R3.MLPEdit(Ut, 0.0, R3.blocks(L, MLP_BLOCKS), T)
                    done[key] = pack(evaluate2(rn, ids, None, tf, mlp=me), beta=0.0)
                elif arm == "log":
                    e = R3.PhiEdit(Ut, "log", Tp=T)
                    done[key] = pack(evaluate2(rn, ids, e, tf),
                                     c_mean=float(torch.stack([e.c[l] for l in sorted(e.c)]).mean()))
                else:
                    g_ = float(arm.split()[1])
                    done[key] = pack(evaluate2(rn, ids, R3.PowerEdit(Ut, g_), tf), gamma=g_)
            arms[f"k{k} {arm}"] = dict(done[key])
    rec.update(alpha_formula=unions[1]["alpha_formula"], unions=unions, arms=arms, n_prefill=rn.n_prefill,
               seconds=round(time.time() - t0, 1))
    return rec


def make_runner(model=None, tok=None):
    import p58_ascale_r3 as R3
    if model is None:
        return R3.make_runner()
    return R3.make_runner(model=model, tok=tok)


def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    items = load_items()
    items = [x for i, x in enumerate(items) if i % a.nparts == a.part][: a.limit or None]
    out = os.path.join(OUT, f"records.part{a.part}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["r"]["id"] not in done]
    print(f"[e2e] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    rn = make_runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = run_item(rn, it)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['r']['id']} T={rec['T']} {rec['seconds']}s prefills={rec['n_prefill']} "
                  f"S^={rec['cands'][0]['text'][:30]!r} (total {time.time() - t0:.0f}s)" if rec["cands"] else
                  f"  {n}/{len(todo)} {it['r']['id']} no candidate", flush=True)


# ------------------------------------------------------------------------------------------------ report
def cmd_report(a):
    import glob
    items = {x["r"]["id"]: x for x in load_items()}
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(OUT, "records.part*.jsonl"))) for l in open(f)]
    fam = lambda i: i.split("__")[1].split("_")[-1]

    def status(it, ans):
        if m0.norm(ans) == m0.norm(it["g"]["final"]):
            return it["base_right"]
        return m0.correct(ans, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0]
    L = []
    P = L.append
    P("# End-to-end M3-SQ-W and edit variants on OLMo-3.1-32B-Instruct's MuSiQue dev\n")
    P(f"Pre-registration: PREREG_MUSIQUE.md, \"End-to-end M3-SQ-W and edit variants\". Items {len(recs)} of {len(items)}. "
      "Every prompt is edited on S^ (current step 4). Numbers only.\n")
    W = [r for r in recs if not items[r["id"]]["base_right"]]
    Rt = [r for r in recs if items[r["id"]]["base_right"]]
    P(f"Baseline: {len(Rt)} right, {len(W)} wrong. Plain rerun reproduces the baseline answer on "
      f"{sum(r['plain']['same_as_baseline'] for r in recs)}/{len(recs)}. No surviving candidate: "
      f"{sum(bool(r.get('no_candidate')) for r in recs)}. Subject by self-query found: "
      f"{sum(r['subject_src'] == 'selfq' for r in recs)}.\n")
    loc = collections.Counter(r["cands"][0]["where"][0] for r in recs if r["cands"])
    P("S^ location: " + ", ".join(f"{k} {v}" for k, v in loc.most_common()) + ".")
    af = [r["alpha_formula"] for r in recs if "alpha_formula" in r]
    if af:
        P(f"Formula α: median {np.median(af):.2f}; α = 1 (no edit) on {sum(x >= 1 for x in af)}/{len(af)}.\n")
    P("## All items\n")
    P("| arm | accuracy | fixed (of wrong) | broken (of right) | net | answers changed | margin change on wrong (95% CI) |")
    P("|---|---|---|---|---|---|---|")
    from m1_olmo_cause import boot
    for arm in ARMS:
        st = {r["id"]: status(items[r["id"]], r["arms"][arm]["answer"]) for r in recs}
        fx = sum(st[r["id"]] for r in W)
        br = sum(not st[r["id"]] for r in Rt)
        ch = sum(m0.norm(r["arms"][arm]["answer"]) != m0.norm(items[r["id"]]["g"]["final"]) for r in recs)
        dm = [r["arms"][arm]["margin"] - r["plain"]["margin"] for r in W]
        m, lo, hi = boot(dm, [fam(r["id"]) for r in W]) if W else (0, 0, 0)
        P(f"| {arm} | {sum(st.values())}/{len(recs)} | {fx}/{len(W)} | {br}/{len(Rt)} | {fx - br:+d} | {ch} | "
          f"{m:+.2f} ({lo:+.2f} to {hi:+.2f}) |")
    P("\n## By cause label (fixed / items; right items: broken / items)\n")
    groups = ["confirmed overshadowing", "other overshadowing (K5 stands)", "stopped short", "cannot use the evidence",
              "other", "perturbation", "right"]

    def grp(it):
        if it["confirmed"]:
            return groups[0]
        if it["cause"] == "right":
            return "right"
        if it["loose_stands"] or it["cause"] == "overshadowing by a distractor":
            return groups[1]
        return it["cause"]
    G = collections.defaultdict(list)
    for r in recs:
        G[grp(items[r["id"]])].append(r)
    P("| arm | " + " | ".join(f"{g} ({len(G[g])})" for g in groups) + " |")
    P("|---|" + "---|" * len(groups))
    for arm in ARMS:
        cells = []
        for gname in groups:
            rs = G[gname]
            if gname == "right":
                cells.append(str(sum(not status(items[r["id"]], r["arms"][arm]["answer"]) for r in rs)))
            else:
                cells.append(str(sum(status(items[r["id"]], r["arms"][arm]["answer"]) for r in rs)))
        P(f"| {arm} | " + " | ".join(cells) + " |")
    # unit hit on distractor-source, per k: any span of the union inside a paragraph that holds the wrong answer
    from m1_olmo_cause import holds
    D = [r for r in recs if items[r["id"]]["a"]["cat"] == "distractor-source" and r["cands"]]

    def hit(r, k):
        it = items[r["id"]]
        for c_ in r["cands"][:k]:
            w = c_["where"]
            if w[0] == "document":
                p = it["r"]["paragraphs"][w[1]]
                if (not p["is_supporting"]) and holds(p, it["g"]["final"]):
                    return True
        return False
    P("\nUnit hit (a span of the edited union inside a paragraph holding the wrong answer), distractor-source items "
      f"with a candidate ({len(D)}): " + ", ".join(f"k = {k}: {sum(hit(r, k) for r in D)}" for k in KS) + ".")
    P("Candidates surviving per item: " + ", ".join(f"{n}: {v}" for n, v in sorted(collections.Counter(len(r['cands']) for r in recs).items())) + ".\n")
    P("## The 5 confirmed overshadowing cases\n")
    for r in recs:
        it = items[r["id"]]
        if not it["confirmed"]:
            continue
        if not r["cands"]:
            P(f"**{it['r']['question']}**: no candidate.\n")
            continue
        sp = "; ".join(f"{c_['text'].strip()!r} ({c_['where'][0]}{'' if c_['where'][1] is None else ' ' + str(c_['where'][1] + 1)}"
                       f"{', holds the wrong answer' if c_['where'][0] == 'document' and not it['r']['paragraphs'][c_['where'][1]]['is_supporting'] and holds(it['r']['paragraphs'][c_['where'][1]], it['g']['final']) else ''})"
                       for c_ in r["cands"])
        P(f"**{it['r']['question']}** gold {it['r']['answer']!r}; baseline {it['g']['final']!r}; subject {r['subject'].strip()!r}. "
          f"Candidates in order: {sp}. Plain margin {r['plain']['margin']:+.2f}.\n")
        P("| arm | " + " | ".join(f"k = {k}" for k in KS) + " |\n|---|" + "---|" * len(KS))
        for arm in ARMS1:
            cells = []
            for k in KS:
                x = r["arms"].get(f"k{k} {arm}")
                cells.append("-" if x is None else f"{x['answer'][:22]}{' ✓' if status(it, x['answer']) else ''} ({x['margin']:+.1f})")
            P(f"| {arm} | " + " | ".join(cells) + " |")
        P("")
    txt = "\n".join(L)
    open(os.path.join(OUT, "report.md"), "w").write(txt + "\n")
    print(txt)


# ------------------------------------------------------------------------------------------------ selftest
def cmd_selftest(a):
    import torch
    import p56_ascale as A
    import p58_ascale_r3 as R3
    R3.register3()
    m, tok = A.tiny_model()
    rn = make_runner(m, tok)
    ok = True
    # 1. pred = dense reference (explicit eager weights, value-norm weighted, row-normalised)
    text = rn.chat("Document one says Paris is in France and Lyon is in France too. Question: where is Lyon?")
    ids, _ = rn.encode(text)
    T = len(ids)
    Lp = 2
    p_next, pred, t_star = full_pass(rn, ids, Lp)
    Ms = []
    hooks = []
    qp, kp = torch.arange(T)[:, None], torch.arange(T)[None, :]
    for l, layer in enumerate(m.model.layers):
        def mk(l):
            def fn(mod, args, kwargs, out):
                x = args[0] if args else kwargs["hidden_states"]
                at = mod
                q = at.q_norm(at.q_proj(x)).view(1, T, -1, at.head_dim).transpose(1, 2)
                k = at.k_norm(at.k_proj(x)).view(1, T, -1, at.head_dim).transpose(1, 2)
                v = at.v_proj(x).view(1, T, -1, at.head_dim).transpose(1, 2)
                from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb
                cos, sin = kwargs["position_embeddings"]
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                rep = q.shape[1] // k.shape[1]
                k, v = k.repeat_interleave(rep, 1)[0], v.repeat_interleave(rep, 1)[0]
                s = torch.einsum("hqd,htd->hqt", q[0], k) * at.scaling
                okm = kp <= qp
                if at.sliding_window:
                    okm = okm & (kp > qp - at.sliding_window)
                Aw = s.masked_fill(~okm[None], float("-inf")).softmax(-1)
                M = (Aw * v.norm(dim=-1)[:, None, :]).sum(0)
                Ms.append(M / M.sum(-1, keepdim=True))
            return fn
        hooks.append(layer.self_attn.register_forward_hook(mk(l), with_kwargs=True))
    lg = m(input_ids=torch.tensor([ids]), use_cache=False).logits[0]
    for h_ in hooks:
        h_.remove()
    ref = np.array([0.0] + [float(sum(Ms[l][t, t - 1] for l in range(Lp)) / Lp) for t in range(1, T)])
    d = float(np.abs(ref - pred).max())
    pn = np.concatenate([[0.0], lg[:-1].log_softmax(-1).gather(1, torch.tensor(ids[1:])[:, None])[:, 0].exp().detach().numpy()])
    d2 = float(np.abs(pn - p_next).max())
    print(("PASS" if d < 1e-5 else "FAIL"), f"pred = dense reference (sliding window 16, T={T}) max |d| {d:.2e}")
    print(("PASS" if d2 < 1e-5 else "FAIL"), f"p_next = reference max |d| {d2:.2e}")
    ok &= d < 1e-5 and d2 < 1e-5
    # 2. growth / filter on a hand-made case
    reg = list(range(10))
    score = np.array([0, .1, .9, 0, 0, .5, 0, 0, .8, 0], float)
    bsh = np.array([.05] * 10)                            # below the filter cut 1/len(reg) = 0.1
    bsh[8] = .5                                            # seed 8 is read heavily -> filtered
    pn_ = np.zeros(10)
    pn_[3] = .9                                            # token 3 joins seed 2 (p >= 0.5)
    pr_ = np.zeros(10)
    pc = lambda t: t == 6                                  # token 6 continues a word -> joins seed 5
    c, _ = candidates(reg, score, bsh, pn_, pr_, pc, {0})
    want = [[2, 3], [5, 6], [1], [4], [7]]                # K = 5; the method's own two come first
    print(("PASS" if c == want else "FAIL"), "candidates (seeds, growth, read filter, K=5):", c)
    ok &= c == want
    # 3. end-to-end on 2 dev items (tiny model: structure only)
    items = load_items()
    picks = [next(x for x in items if x["confirmed"]), next(x for x in items if x["base_right"])]
    recs = []
    for it in picks:
        rec = run_item(rn, it)
        recs.append(rec)
        good = set(rec["arms"]) == set(ARMS) and rec["plain"]["answer"] is not None
        good &= rec["arms"]["k1 mlp 0"].get("beta") == 0.0 or bool(rec.get("no_candidate"))
        if len(rec["cands"]) >= 2:
            u = rec["unions"]
            good &= u[1]["n_tokens"] == len(rec["cands"][0]["pos"])
            good &= u[5]["n_tokens"] == len(set().union(*[set(c_["pos"]) for c_ in rec["cands"][:5]]))
            good &= u[5]["n_spans"] == min(5, len(rec["cands"]))
        print(("PASS" if good else "FAIL"), it["r"]["id"], f"T={rec['T']} region={rec['region']} subject={rec['subject'][:20]!r} "
              f"({rec['subject_src']}) cands={[c_['text'][:15] for c_ in rec['cands']]} prefills={rec['n_prefill']} "
              f"{rec['seconds']}s")
        ok &= good
    print(f"items: {len(items)} (right {sum(x['base_right'] for x in items)}, confirmed {sum(x['confirmed'] for x in items)})")
    global OUT                                              # report dry run on these records (written under out_e2e/_dry)
    real, OUT = OUT, os.path.join(OUT, "_dry")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "records.part0.jsonl"), "w") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    try:
        cmd_report(None)
        rep = open(os.path.join(OUT, "report.md")).read()
        good = "k = 5" in rep and "k5 power 0.5" in rep and "k5 sel a0.02" in rep and "Unit hit" in rep
    finally:
        OUT = real
    print(("PASS" if good else "FAIL"), "report dry run")
    ok &= good
    ok &= len(items) == 254 and sum(x["confirmed"] for x in items) == 5
    print("[selftest] PASS" if ok else "[selftest] FAIL")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--part", type=int, default=0)
    r.add_argument("--nparts", type=int, default=1)
    r.add_argument("--limit", type=int, default=0)
    sp.add_parser("report")
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
