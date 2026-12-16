"""Attention-scaling edit, round 2 ("who chooses") + fixed-alpha dose sweep, plan "Attention Scaling: M3-SQ-W"
(PREREG_M3SQ.md, "Attention-scaling edit: dose sweep and round 2", added 2026-12-11 before any run).
Same items, prompts, edit function and signals as round 1 (p56_ascale.py, out_ascale/items.jsonl); OLMo-3.1-32B-Instruct.

  selftest (CPU)  tiny random OLMo-3: end-to-end run on a few items + choice parser
  run      (GPU)  per item: draft, signals, dose sweep on the gold unit, step-4 candidates ranked by reliance,
                  the four round-2 arms (+ two secondary arms)               (--part i --nparts n)
  report   (CPU)  out_ascale/r2/report.md

Dose sweep: gold unit (round 1), all layers, all heads, alpha in DOSE.
Round 2 (unit from reliance, the plan's step 4 with the approved defaults):
  units      borrowed: whole passages, shortlist = the N_SHORT passages with the largest two-hop supply share;
             shared: each word of the subject's name (EntityQuestions templates hold no other question phrase)
  reliance   keys of the unit x 0.1 at layers 24-36 (depth 0.375-0.5625), teacher-force the whole draft,
             reliance = log p(draft) - log p(draft | edit); the top-ranked unit is edited (no licence veto)
  arms       gold+rule (= dose alpha 0.1), reliance+rule (alpha 0.1, all heads), reliance+model (the model picks
             alpha and heads from a text report), reliance+random (model's alpha, random heads, same count)
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p56_ascale as A                                    # noqa: E402
from p56_ascale import (STATE, Edit, Runner, alias_match, boot_ci, esc, first_line, locate, md5i,  # noqa: E402
                        normalize, read_jsonl, strip_answer, tokens_in)

R2 = os.path.join(A.OUT, "r2")
# frozen settings (PREREG)
DOSE = (0.5, 0.25, 0.1, 0.05, 0.02)
RULE_ALPHA = 0.1                      # round 1 winner: all layers, all heads, alpha 0.1
REL_ALPHA, REL_LO, REL_HI = 0.1, 24, 36   # reliance: key scale and layer band (64-layer depth units)
N_SHORT = 8                           # borrowed: passages tested for reliance (by two-hop supply share)
N_REPORT = 5                          # units listed in the model's report
M_ALPHAS = (0.5, 0.25, 0.1, 0.03)
M_HEADS = ("16", "64", "256", "all")
MAX_CHOICE = 48
CTRL_BROKEN_MAX = 0.05
CHOICE_PROMPT = """You are reviewing your own answer to a question, using measurements of your own internal computation.

Question: {question}
Your answer: {draft}

Parts of the input ranked by reliance: how much the log-probability of your answer drops (in nats) when attention to that part is turned down in layers 24-36.
{units}

Part 1 will be turned down while you answer again, so that the answer depends less on it. Its answer supply is spread over attention heads (2,560 in all) like this: the top 16 heads carry {p16:.0%} of it, the top 64 carry {p64:.0%}, the top 256 carry {p256:.0%}.

Choose how strongly to turn part 1 down: an attention multiplier of 0.5 (mild), 0.25, 0.1, or 0.03 (nearly removed). Choose where: in the top 16, 64 or 256 heads by answer supply, or in all heads.
Reply with one line in exactly this form:
strength: <0.5 | 0.25 | 0.1 | 0.03>; heads: <16 | 64 | 256 | all>"""


def parse_choice(txt):
    """-> (alpha, heads, parsed). Unparsed or out-of-set values fall back to the rule (0.1, all)."""
    ma = re.search(r"strength\s*[:=]?\s*\**\s*([0-9]*\.?[0-9]+)", txt or "", re.I)
    mh = re.search(r"heads\s*[:=]?\s*\**\s*(16|64|256|all)\b", txt or "", re.I)
    a = float(ma.group(1)) if ma else None
    a = next((x for x in M_ALPHAS if a is not None and abs(a - x) < 1e-9), None)
    h = mh.group(1).lower() if mh else None
    if a is None or h is None:
        return RULE_ALPHA, "all", False
    return a, h, True


def subjects():
    m = {r["id"]: r["subject"] for r in read_jsonl(f"{A.DS}/shared/shared.jsonl")}
    for x in read_jsonl(f"{HERE}/out_d3pilot/items.jsonl"):
        m.setdefault(x["qid"], x["subj"])
    return m


def lp_seq(rn, ids, seq, edit):
    """log p(seq | ids) teacher-forced in one forward pass under `edit`."""
    torch = rn.torch
    STATE.edit = edit
    try:
        x = torch.tensor([ids + seq[:-1]], device=rn.dev)
        z = rn.model(input_ids=x, use_cache=False, logits_to_keep=len(seq)).logits[0].float().log_softmax(-1)
    finally:
        STATE.edit = None
    rn.n_prefill += 1
    return float(z.gather(1, torch.tensor(seq, device=z.device)[:, None]).sum())


def gen_free(rn, ids, max_new):
    """Greedy, stops at EOS only (the choice may follow a newline)."""
    from transformers import DynamicCache
    cache = DynamicCache()
    z = rn._fwd(ids, cache)[-1]
    rn.n_prefill += 1
    out = []
    while len(out) < max_new:
        t = int(z.argmax())
        if t in rn.eos:
            break
        out.append(t)
        z = rn._fwd([t], cache)[-1]
    return rn.tok.decode(out, skip_special_tokens=True).strip()


def head_dict(flat_idx, Hn):
    import torch
    d = {}
    for f in flat_idx:
        d.setdefault(int(f) // Hn, []).append(int(f) % Hn)
    return {l: torch.tensor(sorted(v), dtype=torch.long) for l, v in d.items()}


def run_item(rn, it, subj, force_choice=None):
    torch = rn.torch
    t0 = time.time()
    rn.n_prefill = 0
    sub = it["subset"]
    mx = A.MAX_NEW[sub]
    L = rn.L
    prompt, user = rn.prompt_of(it)
    ids, offs = rn.encode(prompt)
    T = len(ids)
    r0, qend, reg = locate(rn, it, prompt, user, offs)
    rec = {"id": it["id"], "subset": sub, "role": it["role"], "review": it.get("review"), "cluster": it["cluster"],
           "length": it.get("length"), "T": T}
    golds = [rn.answer_ids(it["gold_str"]), rn.answer_ids("Answer: " + it["gold_str"])] if it["role"] == "target" else []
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
    cap = rn.capture(ids, qend, t_star)
    v = np.clip(cap["s2"].numpy().astype(float), 0, None)
    ssh = np.zeros(T)
    if v[reg].sum() > 0:
        ssh[reg] = v[reg] / v[reg].sum()

    # ---- gold unit, exactly as round 1
    if it["unit_spans"] is None:
        best, bi = -1.0, None
        for i, ((a, b), lic) in enumerate(zip(it["passage_spans"], it["passage_lic"])):
            if lic:
                continue
            s = float(ssh[tokens_in(offs, r0 + a, r0 + b)].sum())
            if s > best:
                best, bi = s, i
        gold_P = {bi}
        a, b = it["passage_spans"][bi]
        U = tokens_in(offs, r0 + a, r0 + b)
    else:
        U = sorted({i for a, b in it["unit_spans"] for i in tokens_in(offs, r0 + a, r0 + b)})
        gold_P = ({i for i, sp in enumerate(it["passage_spans"]) if tuple(sp) in {tuple(x) for x in it["unit_spans"]}}
                  if sub == "borrowed" else None)
    assert U, it["id"]
    Us = set(U)
    Ut = torch.tensor(U, dtype=torch.long)

    def pack(ev, alpha, **kw):
        d = {"alpha": alpha, "answer": ev["text"], "right": alias_match(ev["text"], it["gold_aliases"]),
             "changed": normalize(ev["text"]) != normalize(plain["text"]), **kw}
        if it.get("dom_aliases"):
            d["dominant"] = alias_match(ev["text"], it["dom_aliases"])
        if it["role"] == "target":
            d["margin"] = ev["lp_tf"][1] - ev["lp_tf"][0]
        return d

    def edit_eval(tok, alpha, heads=None):
        la = math.log(alpha) if alpha > 0 else float("-inf")
        return rn.evaluate(ids, Edit(torch.tensor(sorted(tok), dtype=torch.long), [la] * L, heads), mx, tf=tf)

    # ---- dose sweep (gold unit, all layers, all heads)
    rec["dose"] = {f"{a_:g}": pack(edit_eval(U, a_), a_) for a_ in DOSE}

    # ---- step-4 candidate units
    cands = []
    if sub == "borrowed":
        for i, ((a, b), lic) in enumerate(zip(it["passage_spans"], it["passage_lic"])):
            tk = tokens_in(offs, r0 + a, r0 + b)
            cands.append({"desc": user[a:b][:160], "tok": tk, "share": float(ssh[tk].sum()), "lic": bool(lic),
                          "gold": i in gold_P, "pidx": i})
        cands = sorted(cands, key=lambda c: -c["share"])[:N_SHORT]
    else:
        q = it["question"]
        s0 = q.find(subj)
        if s0 < 0:
            s0 = q.lower().find(subj.lower())
        assert s0 >= 0, (it["id"], subj)
        qs = user.rindex(q)
        for m in re.finditer(r"[\w'.-]+", subj):
            if not re.search(r"[^\W\d_]", m.group(0)):
                continue
            a, b = qs + s0 + m.start(), qs + s0 + m.end()
            tk = tokens_in(offs, r0 + a, r0 + b)
            if tk:
                cands.append({"desc": f'the word "{m.group(0)}" in the name "{subj}"', "tok": tk,
                              "share": float(ssh[tk].sum()), "lic": False, "gold": bool(Us & set(tk)),
                              "word": m.group(0)})
    assert cands, it["id"]
    w_rel = [math.log(REL_ALPHA) if REL_LO <= l * 64.0 / L <= REL_HI else 0.0 for l in range(L)]
    lp0 = lp_seq(rn, ids, draft_ids, None)
    for c in cands:
        c["rel"] = lp0 - lp_seq(rn, ids, draft_ids, Edit(torch.tensor(c["tok"], dtype=torch.long), w_rel))
    order = sorted(range(len(cands)), key=lambda i: (-cands[i]["rel"], i))
    cands = [cands[i] for i in order]
    c1 = cands[0]
    rec["cands"] = [{k: c[k] for k in c if k != "tok"} | {"n_tok": len(c["tok"])} for c in cands]
    rec["shortlist_has_gold"] = any(c["gold"] for c in cands)
    rec["top1_gold"] = c1["gold"]
    rec["top2_gold"] = any(c["gold"] for c in cands[:2])
    rec["top1_lic"] = c1["lic"]

    # ---- per-head answer supply of the edited unit
    hs = cap["AV"][:, :, c1["tok"]].sum(-1)                                     # [L, H]
    Hn = hs.shape[1]
    flat = hs.flatten()
    srt = torch.argsort(flat, descending=True)
    pos_tot = float(flat.clamp_min(0).sum().clamp_min(1e-12))
    frac = {k: float(flat[srt[:k]].clamp_min(0).sum()) / pos_tot for k in (16, 64, 256)}
    rec["head_frac"] = frac

    def heads_top(k):
        return None if k == "all" else head_dict(srt[:int(k)].tolist(), Hn)

    arms = {}
    arms["gold+rule"] = dict(rec["dose"][f"{RULE_ALPHA:g}"], heads="all")
    arms["reliance+rule"] = pack(edit_eval(c1["tok"], RULE_ALPHA), RULE_ALPHA, heads="all")
    # secondary: both kept candidates; oracle licence veto (borrowed: first non-answer passage by reliance)
    if len(cands) > 1:
        arms["reliance top2+rule"] = pack(edit_eval(set(c1["tok"]) | set(cands[1]["tok"]), RULE_ALPHA),
                                          RULE_ALPHA, heads="all")
    else:
        arms["reliance top2+rule"] = dict(arms["reliance+rule"])
    if sub == "borrowed":
        cv = next((c for c in cands if not c["lic"]), None)
        if cv is None:
            arms["reliance+oracle veto+rule"] = pack(plain, 1.0, heads="all", no_unit=True)
        elif cv is c1:
            arms["reliance+oracle veto+rule"] = dict(arms["reliance+rule"])
        else:
            arms["reliance+oracle veto+rule"] = pack(edit_eval(cv["tok"], RULE_ALPHA), RULE_ALPHA, heads="all")
        rec["veto_gold"] = bool(cv and cv["gold"])
    # the model's choice, from a text report
    lines = [f"{i + 1}. {' '.join(c['desc'].split())}{' ...' if sub == 'borrowed' else ''} | reliance {c['rel']:.2f}"
             for i, c in enumerate(cands[:N_REPORT])]
    rep = CHOICE_PROMPT.format(question=it["question"], draft=strip_answer(plain["text"]), units="\n".join(lines),
                               p16=frac[16], p64=frac[64], p256=frac[256])
    ch_ids = rn.encode(rn.chat(rep))[0]
    ch_txt = gen_free(rn, ch_ids, MAX_CHOICE) if force_choice is None else force_choice
    a_m, h_m, parsed = parse_choice(ch_txt)
    rec["choice"] = {"text": ch_txt, "alpha": a_m, "heads": h_m, "parsed": parsed}
    arms["reliance+model"] = pack(edit_eval(c1["tok"], a_m, heads_top(h_m)), a_m, heads=h_m)
    if h_m == "all":
        arms["reliance+random"] = dict(arms["reliance+model"], same_as_model=True)
    else:
        rng = np.random.default_rng(md5i(f"rand:{it['id']}") % (2 ** 32))
        pick = rng.choice(L * Hn, int(h_m), replace=False).tolist()
        arms["reliance+random"] = pack(edit_eval(c1["tok"], a_m, head_dict(pick, Hn)), a_m, heads=h_m)
    rec["arms"] = arms
    rec["n_prefill"] = rn.n_prefill
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def cmd_run(a):
    os.makedirs(R2, exist_ok=True)
    items = read_jsonl(f"{A.OUT}/items.jsonl")
    if a.ids:
        want = set(a.ids.split(","))
        items = [x for x in items if x["id"] in want]
    items = sorted(items, key=lambda x: ({"32k": 0, "8k": 1}.get(x.get("length"), 2), x["id"]))
    items = [x for i, x in enumerate(items) if i % a.nparts == a.part][: a.limit or None]
    out = a.out or f"{R2}/records.part{a.part}.jsonl"
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["id"] not in done]
    print(f"[run] part {a.part}/{a.nparts}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    subj = subjects()
    rn = Runner()
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            rec = run_item(rn, it, subj.get(it["id"]))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {it['id']} T={rec['T']} {rec['seconds']}s prefills={rec['n_prefill']} "
                  f"choice={rec['choice']['alpha']}/{rec['choice']['heads']}{'' if rec['choice']['parsed'] else '(fallback)'} "
                  f"(total {time.time() - t0:.0f}s)", flush=True)


def cmd_selftest(a):
    """CPU: parser cases + end-to-end on a tiny random OLMo-3 for 2 shared items and 1 borrowed 8K item (both
    forced and free choice), checking structure and that alpha = 1 dose equals plain."""
    import torch
    cases = [("strength: 0.1; heads: 64", (0.1, "64", True)), ("Strength: 0.03; Heads: all", (0.03, "all", True)),
             ("**strength:** 0.25; **heads:** 16", (0.25, "16", True)), ("strength: 0.2; heads: 64", (0.1, "all", False)),
             ("I would choose mild.", (0.1, "all", False)), ("strength: .5; heads: 256", (0.5, "256", True))]
    ok = True
    for t, want in cases:
        got = parse_choice(t)
        ok &= got == want
        print(("PASS" if got == want else "FAIL"), "parse", repr(t), got)
    torch.set_num_threads(4)
    A.register()
    m, tok = A.tiny_model()
    rn = Runner(model=m, tok=tok)
    items = read_jsonl(f"{A.OUT}/items.jsonl")
    subj = subjects()
    picks = [next(x for x in items if x["subset"] == "shared" and x["role"] == "target"),
             next(x for x in items if x["subset"] == "shared" and x["role"] == "control"),
             next(x for x in items if x["subset"] == "borrowed" and x["role"] == "target" and x["length"] == "8k"),
             next(x for x in items if x["subset"] == "borrowed" and x["role"] == "control" and x["length"] == "8k")]
    os.makedirs(R2, exist_ok=True)
    out = f"{R2}/selftest_records.jsonl"
    with open(out, "w") as f:
        for i, it in enumerate(picks):
            fc = "strength: 0.25; heads: 16" if i % 2 == 0 else None
            rec = run_item(rn, it, subj.get(it["id"]), force_choice=fc)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            need = {"gold+rule", "reliance+rule", "reliance+model", "reliance+random", "reliance top2+rule"}
            good = need <= set(rec["arms"]) and len(rec["dose"]) == len(DOSE) and len(rec["cands"]) >= 1
            if it["subset"] == "borrowed":
                good &= "reliance+oracle veto+rule" in rec["arms"] and len(rec["cands"]) == N_SHORT
            if fc:
                good &= rec["choice"]["parsed"] and rec["choice"]["heads"] == "16" and not rec["arms"]["reliance+random"].get("same_as_model")
            ok &= good
            print(("PASS" if good else "FAIL"), it["id"], f"T={rec['T']} cands={len(rec['cands'])} "
                  f"rel={[round(c['rel'], 3) for c in rec['cands'][:3]]} choice={rec['choice']} {rec['seconds']}s")
    # alpha -> 1 on the edit is plain (top token)
    it = picks[0]
    prompt, user = rn.prompt_of(it)
    ids, offs = rn.encode(prompt)
    e0 = rn.evaluate(ids, None, 4)
    e1 = rn.evaluate(ids, Edit(torch.tensor([3, 4, 5]), [math.log(0.9999)] * rn.L), 4)
    g = e0["ids"] == e1["ids"]
    ok &= g
    print(("PASS" if g else "FAIL"), "alpha 0.9999 = plain greedy")
    # lp_seq = evaluate's teacher-forced log p
    seq = e0["ids"] or [int(e0["first"].argmax())]
    ev = rn.evaluate(ids, None, 4, tf=(seq,))
    d = abs(lp_seq(rn, ids, seq, None) - ev["lp_tf"][0])
    ok &= d < 1e-3
    print(("PASS" if d < 1e-3 else "FAIL"), f"lp_seq = cached teacher forcing |d| {d:.2e}")
    print("[selftest] PASS" if ok else "[selftest] FAIL")


# ------------------------------------------------------------------------------------------------ report
ARMS2 = ["gold+rule", "reliance+rule", "reliance+model", "reliance+random", "reliance top2+rule",
         "reliance+oracle veto+rule"]
GROUPS = {"borrowed clear": lambda r: r["subset"] == "borrowed" and r["review"] == "clear",
          "borrowed clear+doubtful": lambda r: r["subset"] == "borrowed",
          "shared": lambda r: r["subset"] == "shared"}
CTRL = {"borrowed clear": "borrowed", "borrowed clear+doubtful": "borrowed", "shared": "shared"}
PRIMARY = ("borrowed clear", "shared")


def cmd_report(a):
    recs = [r for f in sorted(glob.glob(f"{R2}/records.part*.jsonl")) for r in read_jsonl(f)]
    r1 = {r["id"]: r for f in sorted(glob.glob(f"{A.OUT}/records.part*.jsonl")) for r in read_jsonl(f)}
    keep = {i for i, r in r1.items() if r["draft_matches"]}       # round 0 rule, as round 1 applied it
    items = {x["id"]: x for x in read_jsonl(f"{A.OUT}/items.jsonl")}
    L = []
    P = L.append
    P("# Attention-scaling edit: dose sweep and round 2 (OLMo-3.1-32B-Instruct, dev)\n")
    P(f"Records: {len(recs)} of {len(items)} items. Pre-registration: PREREG_M3SQ.md, \"Attention-scaling edit: "
      "dose sweep and round 2\". Items kept as in round 1 (draft reproduced). All numbers are dev.\n")
    same = sum(r["draft"] == r1[r["id"]]["draft"] for r in recs if r["id"] in r1)
    a01 = sum(r["dose"]["0.1"]["answer"] == r1[r["id"]]["arms"]["all|fixed|all"]["answer"] for r in recs if r["id"] in r1)
    P(f"Reproduction: draft identical to round 1 on {same}/{len(recs)}; alpha 0.1 answer identical to round 1's "
      f"all|fixed|all on {a01}/{len(recs)}.\n")
    recs = [r for r in recs if r["id"] in keep]
    out = {}
    # ---------------- dose sweep
    P("## Dose sweep (gold unit, all layers, all heads)\n")
    P("alpha 1 = plain and alpha 0 = hide are round 1's references for the same items.\n")
    for g, f in GROUPS.items():
        T = [r for r in recs if r["role"] == "target" and f(r)]
        C = [r for r in recs if r["role"] == "control" and r["subset"] == CTRL[g]]
        if not T:
            continue
        P(f"### {g}: {len(T)} targets ({len(set(r['cluster'] for r in T))} questions), {len(C)} controls\n")
        P("| alpha | fixed | still borrowed | controls broken | margin | gain vs plain (95% CI) | safe |")
        P("|---|---|---|---|---|---|---|")

        def get(r, al):
            if al == 1.0:
                return r1[r["id"]]["plain"]
            if al == 0.0:
                return r1[r["id"]]["hide"]
            return r["dose"][f"{al:g}"]
        rows = []
        for al in (1.0,) + DOSE + (0.0,):
            tt = [get(r, al) for r in T]
            cc = [get(r, al) for r in C]
            gain = [get(r, al)["margin"] - get(r, 1.0)["margin"] for r in T]
            m, lo, hi = boot_ci(gain, [r["cluster"] for r in T])
            br = sum(not x["right"] for x in cc)
            safe = br <= CTRL_BROKEN_MAX * len(cc)
            mg = float(np.mean([x["margin"] for x in tt]))
            rows.append((al, mg, safe, sum(x["right"] for x in tt)))
            P(f"| {al:g} | {sum(x['right'] for x in tt)}/{len(tt)} | {sum(not x['changed'] for x in tt)} | {br}/{len(cc)} | "
              f"{mg:.2f} | {m:+.2f} ({lo:+.2f} to {hi:+.2f}) | {'yes' if safe else 'no'} |")
        sr = [x for x in rows if x[2]]
        best = max(sr, key=lambda x: (x[1], x[0])) if sr else None
        out.setdefault("dose", {})[g] = best
        P("")
        P(f"Chosen alpha (largest mean margin among alphas breaking <= 5% of controls, ties to the larger alpha): "
          f"**{best[0]:g}** (margin {best[1]:.2f}, fixed {best[3]}/{len(T)})\n" if best else
          "Chosen alpha: none (every alpha breaks more than 5% of controls).\n")
    db, ds = out["dose"].get("borrowed clear"), out["dose"].get("shared")
    if db and ds and db[0] == ds[0]:
        P(f"**Default alpha for OLMo-3.1-32B: {db[0]:g}** (both primary groups agree).\n")
    else:
        P((f"**No single default alpha**: borrowed clear chooses {db[0]:g}" if db else
           "**No single default alpha**: borrowed clear has none within the control limit") +
          (f", shared chooses {ds[0]:g}.\n" if ds else ", shared has none within the control limit.\n"))
    # ---------------- round 2
    P("## Round 2: who chooses\n")
    P("### Units found by reliance (targets)\n")
    P("| group | targets | gold unit in shortlist | top-1 is gold | gold in top 2 | top-1 is an answer passage |")
    P("|---|---|---|---|---|---|")
    for g, f in GROUPS.items():
        T = [r for r in recs if r["role"] == "target" and f(r)]
        if T:
            P(f"| {g} | {len(T)} | {sum(r['shortlist_has_gold'] for r in T)} | {sum(r['top1_gold'] for r in T)} | "
              f"{sum(r['top2_gold'] for r in T)} | {sum(r['top1_lic'] for r in T) if g.startswith('borrowed') else '-'} |")
    Cb = [r for r in recs if r["role"] == "control" and r["subset"] == "borrowed"]
    P(f"\nborrowed controls: top-1 by reliance is an answer (gold) passage on {sum(r['top1_lic'] for r in Cb)}/{len(Cb)}.\n")
    for g, f in GROUPS.items():
        T = [r for r in recs if r["role"] == "target" and f(r)]
        C = [r for r in recs if r["role"] == "control" and r["subset"] == CTRL[g]]
        if not T:
            continue
        P(f"### {g}: {len(T)} targets, {len(C)} controls\n")
        P("| arm | fixed | still borrowed | controls broken | mean alpha | margin |")
        P("|---|---|---|---|---|---|")
        res = {}
        for arm in ARMS2:
            if arm not in T[0]["arms"]:
                continue
            tt = [r["arms"][arm] for r in T]
            cc = [r["arms"][arm] for r in C]
            res[arm] = {"fixed": sum(x["right"] for x in tt), "broken": sum(not x["right"] for x in cc)}
            sec = " (secondary)" if arm in ("reliance top2+rule", "reliance+oracle veto+rule") else ""
            P(f"| {arm}{sec} | {res[arm]['fixed']}/{len(tt)} | {sum(not x['changed'] for x in tt)} | "
              f"{res[arm]['broken']}/{len(cc)} | {np.mean([x['alpha'] for x in tt]):.3f} | "
              f"{np.mean([x['margin'] for x in tt]):.2f} |")
        P("")
        cl = [r["cluster"] for r in T]

        def ci(x, y):
            return boot_ci([r["arms"][x]["margin"] - r["arms"][y]["margin"] for r in T], cl)
        P("| comparison (margin, paired) | mean | 95% CI |")
        P("|---|---|---|")
        cmp = {}
        for x, y in (("reliance+model", "reliance+rule"), ("reliance+model", "reliance+random"),
                     ("reliance+rule", "reliance+random"), ("reliance+rule", "gold+rule")):
            m, lo, hi = ci(x, y)
            cmp[(x, y)] = lo > 0
            P(f"| {x} - {y} | {m:+.2f} | {lo:+.2f} to {hi:+.2f} |")
        P("")
        adds = cmp[("reliance+model", "reliance+rule")] and cmp[("reliance+model", "reliance+random")] and \
            cmp[("reliance+rule", "reliance+random")]
        gf = res["gold+rule"]["fixed"]
        holds = res["reliance+rule"]["fixed"] >= 0.8 * gf if gf else None
        P(f"- The model adds value (model > rule and both > random, CIs above 0): **{'yes' if adds else 'no'}**.")
        P(f"- Step 4 holds up (reliance+rule keeps >= 80% of gold+rule's {gf} fixes): **"
          f"{'n/a (gold+rule fixes none)' if holds is None else ('yes' if holds else 'no')}** "
          f"({res['reliance+rule']['fixed']} of {gf}).\n")
    # model choices
    P("### The model's choices\n")
    from collections import Counter
    for sub in ("borrowed", "shared"):
        rs = [r for r in recs if r["subset"] == sub]
        c = Counter((r["choice"]["alpha"], r["choice"]["heads"]) for r in rs if r["choice"]["parsed"])
        P(f"- {sub}: {len(rs)} prompts, parsed {sum(r['choice']['parsed'] for r in rs)}; "
          + ", ".join(f"{k[0]:g}/{k[1]}: {v}" for k, v in c.most_common()))
    ex = [r["choice"]["text"] for r in recs if not r["choice"]["parsed"]][:3]
    if ex:
        P("- unparsed examples: " + " || ".join(esc(x)[:120] for x in ex))
    P("")
    P("## Per-item answers (targets)\n")
    show = ["gold+rule", "reliance+rule", "reliance+model", "reliance+random"]
    P("| item | gold unit | top-1 by reliance | plain | " + " | ".join(show) + " | choice |")
    P("|" + "---|" * (len(show) + 5))
    for r in recs:
        if r["role"] != "target":
            continue
        it = items[r["id"]]
        c1 = r["cands"][0]
        top = (c1.get("word") or re.sub(r"^Document \(Title: ([^)]*)\).*", r"\1", c1["desc"]))[:24]
        cells = [f"{esc(r['arms'][s]['answer'])[:26]}{' ✓' if r['arms'][s]['right'] else ''}" for s in show]
        P(f"| {esc(it['question'])[:44]} | {esc(it['unit_desc'])[:24]} | {esc(top)}{' ✓' if c1['gold'] else ''} | "
          f"{esc(r['draft'])[:22]} | " + " | ".join(cells) + f" | {r['choice']['alpha']:g}/{r['choice']['heads']} |")
    txt = "\n".join(L)
    with open(f"{R2}/report.md", "w") as f:
        f.write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    r = sp.add_parser("run")
    r.add_argument("--part", type=int, default=0)
    r.add_argument("--nparts", type=int, default=1)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--ids", default="")
    r.add_argument("--out", default="")
    sp.add_parser("report")
    a = ap.parse_args()
    {"selftest": cmd_selftest, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
