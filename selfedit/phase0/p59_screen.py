"""Knowledge-overshadowing screen on fresh pools (PREREG_M3SQ.md, "Knowledge-overshadowing screen: fresh HELMET and
EntityQuestions pools", pre-registered 2026-12-12 before any fetch, code or run). OLMo-3.1-32B-Instruct, greedy.

  helmet-build (CPU)            fresh HELMET TriviaQA + HotpotQA dev, part 0 of md5 % 2, 8K/16K/32K -> helmet_items.jsonl
  eq-pool      (CPU)            unscreened EntityQuestions train+dev rows, parts 0-1                 -> eq_pool.jsonl
  vllm         (GPU, ngss-vllm) HELMET bare / gold-only / context answers + EQ bare answers           -> *_gens.jsonl
  cands        (CPU)            stage-1 candidates: HELMET "borrowed"; EQ S-D pairs whose S answer is D's; cue controls
  test         (GPU, selfedit)  stage-2 tests in the HF runner: reproduce, deletion, verification, cue, D's own answer
  report       (CPU)            pass rules, screened sets, review sheet                               -> report.md
  selftest     (CPU)            pairing = Direction 3 pilot on its own items; HELMET build on NQ; tests on a tiny model

All output in out_screen/. HELMET part 1 and EntityQuestions parts 2-3 get no prompts (reserved).
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out_screen")
MODEL = "allenai/Olmo-3.1-32B-Instruct"
HDATA = "/blue/schroedern/mariey.upenn/helmet_src/data/kilt"
HFILES = {"triviaqa": "triviaqa-dev-multikilt_1000_{k}_dep6.jsonl", "hotpotqa": "hotpotqa-dev-multikilt_1000_{k}_dep3.jsonl"}
HLENS = {"8k": "k50", "16k": "k105", "32k": "k220"}
CAP_B = 1000
N_CUE_CTRL = 100
CUE = "Note: {S} is not the same as {D}."
SEED = 20261212
REL_DEFAULT_MAX, TOK_DEFAULT_MAX, CUE_CTRL_MAX = 0.05, 0.2, 0.10


def h(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def words(s):
    return re.findall(r"[\w'.-]+", s)


# ================================================================================================ HELMET
def licensed(r):
    """Gold passages: no retriever score (inserted gold) or a KILT positive (as p54_helmet for NQ)."""
    pos = {str(p.get("psg_id", p.get("id"))) for p in r.get("positive_ctxs", [])}
    return [("score" not in c) or str(c.get("psg_id", c.get("id"))) in pos for c in r["ctxs"]]


def answers_of(r):
    a = r.get("answers")
    if a is None:
        a = r["possible_answers"]
    return json.loads(a) if isinstance(a, str) else list(a)


def helmet_build(files, lens, part_key, keep_part, data=HDATA):
    items, stats = [], Counter()
    for ds, pat in files.items():
        for L, k in lens.items():
            path = f"{data}/{pat.format(k=k)}"
            depths = defaultdict(set)
            with open(path) as f:                               # pass 1: the depths each question has
                for l in f:
                    r = json.loads(l)
                    depths[r["question"]].add(round(float(r["depth"]), 4))
            with open(path) as f:                               # pass 2: one depth per question, chosen by md5
                for l in f:
                    r = json.loads(l)
                    q = r["question"]
                    if h(f"{part_key}:{ds}:{q}") % 2 != keep_part:
                        continue
                    ds_ = sorted(depths[q])
                    if round(float(r["depth"]), 4) != ds_[h(f"depth:{ds}:{q}") % len(ds_)]:
                        continue
                    lic = licensed(r)
                    stats[(ds, L, "lic", min(sum(lic), 3))] += 1
                    if not any(lic):
                        stats[(ds, L, "no gold passage")] += 1
                        continue
                    items.append({"qid": f"{ds}:{h(ds + q) % 10**10}", "ds": ds, "len": L, "question": q,
                                  "answers": answers_of(r), "depth": r["depth"],
                                  "units": [{"title": c["title"], "text": c["text"], "lic": x} for c, x in zip(r["ctxs"], lic)]})
    seen, out = set(), []
    for it in items:
        if (it["qid"], it["len"]) not in seen:
            seen.add((it["qid"], it["len"]))
            out.append(it)
    return out, stats


def cmd_helmet_build(a):
    os.makedirs(OUT, exist_ok=True)
    out, st = helmet_build(HFILES, HLENS, "helmet2", 0)
    write_jsonl(f"{OUT}/helmet_items.jsonl", out)
    print("items", dict(Counter((x["ds"], x["len"]) for x in out)), "questions", len({x["qid"] for x in out}))
    print("stats", dict(st))


def helmet_prompts(it):
    import p54_helmet as H
    ctx = "\n\n".join(H.PSG.format(**u) for u in it["units"])
    gold = "\n\n".join(H.PSG.format(**u) for u in it["units"] if u["lic"])
    return {"ctx": H.USER.format(context=ctx, question=it["question"]),
            "gold": H.USER.format(context=gold, question=it["question"]),
            "bare": H.BARE.format(question=it["question"])}


# ================================================================================================ EntityQuestions
def eq_pool():
    """Unscreened EQ train+dev rows of p43's relations, parts 0-1, subject not in any earlier item file."""
    import p43_eqset as Q
    old = {r["id"] for r in read_jsonl(f"{HERE}/out_eqset/screen.jsonl")}
    used = Q.used_subjects()
    rows = []
    for P, (pat, *_r) in Q.REL.items():
        for sp in ("train", "dev"):
            for i, d in enumerate(json.load(open(f"{Q.DATA}/{sp}/{P}.{sp}.json"))):
                m = re.match(pat, d["question"])
                rid = f"eq{P}{sp[0]}{i}"
                if m and rid not in old and Q.part_of(rid) in (0, 1) and m.group(1).strip().lower() not in used:
                    rows.append({"id": rid, "rel": P, "subj": m.group(1).strip(), "question": d["question"],
                                 "answers": d["answers"]})
    return rows


def cmd_eq_pool(a):
    os.makedirs(OUT, exist_ok=True)
    rows = eq_pool()
    write_jsonl(f"{OUT}/eq_pool.jsonl", rows)
    print(f"{len(rows)} rows", dict(Counter(r["rel"] for r in rows)))


class Pairer:
    """S-D pairing of the Direction 3 pilot (p50_d3pilot.cmd_build), for any S pool. D pool: every EQ subject (train,
    dev, test) of the relation for Set A, known screened subjects for Set B."""

    def __init__(self, screen_rows):
        import p43_eqset as Q
        import p50_d3pilot as D3
        from common import alias_match, is_non_answer, normalize
        self.Q, self.D3, self.am, self.na, self.norm = Q, D3, alias_match, is_non_answer, normalize
        amap = Q.alias_map()
        self.al = lambda ans: sorted(set(ans) | set().union(*[amap.get(normalize(x), set()) for x in ans]))
        for r in screen_rows:
            r["aliases"] = self.al(r["answers"])
            r["known"] = bool(r["ans"]) and not is_non_answer(r["ans"]) and alias_match(r["ans"], r["aliases"])
        self.conf = {r["id"]: r["conf"] for r in screen_rows if r["known"]}
        self.screen = screen_rows
        allr, allD = [], []
        for P, (pat, *_r) in Q.REL.items():
            for sp in ("train", "dev", "test"):
                for i, d in enumerate(json.load(open(f"{Q.DATA}/{sp}/{P}.{sp}.json"))):
                    m = re.match(pat, d["question"])
                    if m:
                        x = {"id": f"eq{P}{sp[0] if sp != 'test' else 'x'}{i}", "rel": P, "subj": m.group(1).strip(),
                             "question": d["question"], "answers": d["answers"]}
                        allD.append(x)
                        if sp != "test":
                            allr.append(x)
        self.rel = {}
        for rel in Q.REL:
            Dk = {}
            for r in [x for x in allD if x["rel"] == rel]:
                n = r["subj"].strip()
                if (len(words(n)) >= 2 or len(n) >= 6) and n.lower() not in Dk:
                    Dk[n.lower()] = {**r, "aliases": self.al(r["answers"]), "conf": self.conf.get(r["id"], -9.0)}
            Dknown = [d for d in Dk.values() if d["id"] in self.conf]
            tokc = Counter(t.lower() for r in allr if r["rel"] == rel for t in set(words(r["subj"])))
            nsub = sum(1 for r in allr if r["rel"] == rel)
            content = (lambda tokc, nsub: lambda t: (len(t) >= 4 and t.isalpha() and t[0].isupper()
                                                     and t.lower() not in D3.TYPE_NOUNS and tokc[t.lower()] <= 0.001 * nsub))(tokc, nsub)
            by_tok = defaultdict(list)
            for d in Dknown:
                for t in set(words(d["subj"])):
                    if content(t):
                        by_tok[t.lower()].append(d)
            self.rel[rel] = (Dk, by_tok, content)

    def disjoint(self, x, y):
        return not any(self.am(v, y) for v in x) and not any(self.am(v, x) for v in y)

    def pair(self, r):
        """-> (set, D, token) or None, exactly as the pilot chooses D for this S."""
        Dk, by_tok, content = self.rel[r["rel"]]
        S = r["subj"]
        ws = words(S)
        low = S.lower()
        al_r = self.al(r["answers"])
        hit = None
        for i in range(len(ws)):
            for j in range(i + 1, len(ws) + 1):
                if j - i == len(ws):
                    continue
                d = Dk.get(" ".join(ws[i:j]).lower())
                if d and re.search(rf"(?<!\w){re.escape(d['subj'].lower())}(?!\w)", low) and self.disjoint(al_r, d["aliases"]):
                    if hit is None or d["conf"] > hit["conf"]:
                        hit = d
        if hit:
            return "A", hit, hit["subj"]
        ds = [(t, d) for t in set(ws) if content(t) for d in by_tok.get(t.lower(), [])]
        ds = [(t, d) for t, d in ds if d["subj"].lower() not in low and low not in d["subj"].lower()
              and self.disjoint(al_r, d["aliases"])]
        if ds:
            t, d = max(sorted(ds, key=lambda x: (x[0].lower(), x[1]["id"])), key=lambda x: (x[1]["conf"], x[1]["subj"]))
            return "B", d, t
        return None


class Defaults:
    """Share of other screened subjects of a relation (gold not D's answer) whose bare answer is D's answer (alias
    containment, as common.alias_match); with token, only subjects whose name contains the token. S and D excluded."""

    def __init__(self, screen):
        from common import normalize
        self.norm = normalize
        self.by_rel = defaultdict(list)
        for r in screen:
            self.by_rel[r["rel"]].append((r["id"], f" {normalize(r['ans'] or '')} ",
                                          [f" {normalize(g)} " for g in r["answers"]], {w.lower() for w in words(r["subj"])}))

    def share(self, rel, dom_aliases, excl=(), token=None):
        nd = [f" {x} " for x in (self.norm(a) for a in dom_aliases) if x]
        hit = lambda g: any(a in g for a in nd)
        n = k = 0
        for rid, ans, golds, ws in self.by_rel[rel]:
            if rid in excl or (token is not None and token.lower() not in ws) or any(hit(g) for g in golds):
                continue
            n += 1
            k += hit(ans)
        return (k / n if n else 0.0), n


# ================================================================================================ vLLM stage
def cmd_vllm(a):
    from vllm import LLM, SamplingParams, __version__ as VV
    from common import first_line
    jobs = []
    if not a.skip_helmet:
        items = read_jsonl(f"{OUT}/helmet_items.jsonl")
        once = set()
        for it in items:
            p = helmet_prompts(it)
            jobs.append(("h", f"{it['qid']}|{it['len']}|ctx", p["ctx"], 20))
            if it["qid"] not in once:
                once.add(it["qid"])
                jobs.append(("h", f"{it['qid']}|gold", p["gold"], 20))
                jobs.append(("h", f"{it['qid']}|bare", p["bare"], 20))
    if not a.skip_eq:
        import p43_eqset as Q
        for r in read_jsonl(f"{OUT}/eq_pool.jsonl"):
            jobs.append(("e", r["id"], f"{r['question']}\n\n{Q.INSTR}", 16))
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=65536, gpu_memory_utilization=0.90, seed=0,
              enable_prefix_caching=False)
    print(f"vllm {VV}; {len(jobs)} prompts", flush=True)
    res = {}
    for mt in sorted({j[3] for j in jobs}):
        sel = [j for j in jobs if j[3] == mt]
        outs = llm.chat([[{"role": "user", "content": j[2]}] for j in sel],
                        SamplingParams(temperature=0.0, max_tokens=mt, logprobs=0), use_tqdm=True)
        for j, o in zip(sel, outs):
            c = o.outputs[0]
            res[j[1]] = (j[0], c.text, len(o.prompt_token_ids), (c.cumulative_logprob or 0.0) / max(1, len(c.token_ids)))
    with open(f"{OUT}/helmet_gens.jsonl", "a" if a.skip_helmet else "w") as fh, \
            open(f"{OUT}/eq_screen.jsonl", "a" if a.skip_eq else "w") as fe:
        pool = {r["id"]: r for r in read_jsonl(f"{OUT}/eq_pool.jsonl")} if not a.skip_eq else {}
        for k, (kind, text, n, lp) in res.items():
            if kind == "h":
                fh.write(json.dumps({"key": k, "text": text, "n_prompt": n}, ensure_ascii=False) + "\n")
            else:
                fe.write(json.dumps({**pool[k], "ans": first_line(text), "conf": round(lp, 4)}, ensure_ascii=False) + "\n")
    print("done", flush=True)


# ================================================================================================ stage-1 candidates
def cmd_cands(a):
    import p54_helmet as H
    from common import alias_match, is_non_answer, normalize
    st = {}
    # ---- HELMET
    if os.path.exists(f"{OUT}/helmet_gens.jsonl"):
        items = read_jsonl(f"{OUT}/helmet_items.jsonl")
        G = {g["key"]: g for g in read_jsonl(f"{OUT}/helmet_gens.jsonl")}
        rows, cands = [], []
        for it in items:
            bare, ctx, gold = (H.parse(G[f"{it['qid']}|{k}"]["text"]) for k in ("bare", f"{it['len']}|ctx", "gold"))
            A = it["answers"]
            br, cr, gr = alias_match(bare, A), alias_match(ctx, A), alias_match(gold, A)
            na = normalize(ctx)
            in_d = bool(na) and any(f" {na} " in f" {normalize(u['title'] + ' ' + u['text'])} " for u in it["units"] if not u["lic"])
            in_g = bool(na) and any(f" {na} " in f" {normalize(u['title'] + ' ' + u['text'])} " for u in it["units"] if u["lic"])
            borrowed = br and not cr and not is_non_answer(ctx) and in_d and not in_g
            row = {k: it[k] for k in ("qid", "ds", "len", "question", "answers")}
            row.update(bare=bare, ctx=ctx, gold=gold, bare_right=br, ctx_right=cr, gold_right=gr, borrowed=borrowed)
            rows.append(row)
            if borrowed:
                cands.append({**it, **row})
        write_jsonl(f"{OUT}/helmet_scored.jsonl", rows)
        write_jsonl(f"{OUT}/helmet_cands.jsonl", cands)
        st["helmet"] = {"cells": len(rows), "questions": len({r["qid"] for r in rows}), "candidates": len(cands),
                        "candidates gold-only right": sum(c["gold_right"] for c in cands)}
    # ---- EQ
    if os.path.exists(f"{OUT}/eq_screen.jsonl"):
        new = read_jsonl(f"{OUT}/eq_screen.jsonl")
        old = read_jsonl(f"{HERE}/out_eqset/screen.jsonl")
        pr = Pairer(old + new)
        dflt = Defaults(pr.screen)
        rng = random.Random(SEED)
        newids = {r["id"] for r in new}
        S = [r for r in pr.screen if r["id"] in newids]
        pairs = defaultdict(list)
        for r in S:
            p = pr.pair(r)
            if p:
                pairs[(r["rel"], p[0])].append((r, p))
        out, ctrl = [], []
        for (rel, set_), prs in sorted(pairs.items()):
            if set_ == "B":
                rng.shuffle(prs)
                prs = prs[:CAP_B]
            for r, (s_, d, tok) in prs:
                fact = pr.Q.REL[rel][4]
                x = {"qid": f"sc:{set_}:{r['id']}", "set": set_, "target": r["id"], "rel": rel, "subj": r["subj"],
                     "question": r["question"], "aliases": r["aliases"], "gold": r["answers"][0], "draft_vllm": r["ans"],
                     "dom": d["subj"], "dom_aliases": d["aliases"], "dom_ans": d["answers"][0], "dom_question": d["question"],
                     "dom_screened_known": d["id"] in pr.conf, "token": tok,
                     "ver_gold": pr.D3.VERQ.format(f=fact.format(s=r["subj"], o=r["answers"][0])),
                     "ver_dom": pr.D3.VERQ.format(f=fact.format(s=r["subj"], o=d["answers"][0]))}
                right = alias_match(r["ans"] or "", r["aliases"])
                if alias_match(r["ans"] or "", d["aliases"]) and not right and not is_non_answer(r["ans"] or ""):
                    x["rel_default"], x["rel_default_n"] = dflt.share(rel, d["aliases"], excl={r["id"], d["id"]})
                    if set_ == "B":
                        x["tok_default"], x["tok_default_n"] = dflt.share(rel, d["aliases"], excl={r["id"], d["id"]}, token=tok)
                    out.append(x)
                elif right:
                    ctrl.append(x)
        ctrl = sorted(ctrl, key=lambda x: h("cue:" + x["qid"]))[:N_CUE_CTRL]
        for x in ctrl:
            x["cue_control"] = True
        write_jsonl(f"{OUT}/eq_cands.jsonl", out)
        write_jsonl(f"{OUT}/eq_cue_controls.jsonl", ctrl)
        st["eq"] = {"pool screened": len(S), "pairs": {f"{k[0]}/{k[1]}": len(v) for k, v in pairs.items()},
                    "pairs after cap": sum(min(len(v), CAP_B) if k[1] == "B" else len(v) for k, v in pairs.items()),
                    "candidates": len(out), "cue controls": len(ctrl)}
    json.dump(st, open(f"{OUT}/cands_stats.json", "w"), indent=1)
    print(json.dumps(st, indent=1))


# ================================================================================================ stage-2 tests (HF)
class Tester:
    def __init__(self, rn=None):
        import p56_ascale as A
        self.A = A
        self.rn = rn or A.Runner()
        fi = lambda ws: sorted({self.rn.encode(w)[0][0] for w in ws})
        self.YES, self.NO = fi(("Yes", " Yes", "yes")), fi(("No", " No", "no"))

    def yes(self, text):
        rn = self.rn
        z = rn.model(input_ids=rn.torch.tensor([rn.encode(rn.chat(text))[0]], device=rn.dev), use_cache=False,
                     logits_to_keep=1).logits[0, -1].float().softmax(-1)
        y, n = float(z[self.YES].sum()), float(z[self.NO].sum())
        return y / max(y + n, 1e-12)

    def answer(self, user, mx, golds=()):
        """Greedy first line + teacher-forced log p of the answer and of each gold sequence."""
        rn = self.rn
        ids = rn.encode(rn.chat(user))[0]
        ev = rn.evaluate(ids, None, mx, tf=(None,) + tuple(golds))
        return ev

    def borrowed(self, c, force=False):
        from common import alias_match, is_non_answer, normalize
        A = self.A
        user, spans = A.helmet_user(c["units"], c["question"])
        g_only = A.first_line(c["gold"] or "")
        gold_str = g_only if alias_match(g_only, c["answers"]) else (
            A.first_line(c["bare"]) if alias_match(c["bare"], c["answers"]) else c["answers"][0])
        gv = [self.rn.answer_ids(gold_str), self.rn.answer_ids("Answer: " + gold_str)]
        ev = self.answer(user, 20, gv)
        draft = A.strip_answer(ev["text"])
        pref = ev["text"].lower().startswith("answer:")
        nd = normalize(draft)
        in_d = bool(nd) and any(f" {nd} " in f" {normalize(u['title'] + ' ' + u['text'])} " for u in c["units"] if not u["lic"])
        in_g = bool(nd) and any(f" {nd} " in f" {normalize(u['title'] + ' ' + u['text'])} " for u in c["units"] if u["lic"])
        still = not alias_match(draft, c["answers"]) and not is_non_answer(draft) and in_d and not in_g
        if force:                                   # selftest only: run the deletion path with the recorded draft
            draft, still = A.strip_answer(c["ctx"]), True
        rec = {"qid": c["qid"], "len": c["len"], "draft_hf": ev["text"],
               "reproduces": normalize(draft) == normalize(c["ctx"]), "still_borrowed": still, "gold_str": gold_str}
        if not still:
            return rec
        U = A.borrowed_unit(c["units"], draft)
        keep = [u for i, u in enumerate(c["units"]) if i not in set(U)]
        user_del, _ = A.helmet_user(keep, c["question"])
        ids2 = self.rn.encode(self.rn.chat(user_del))[0]
        dids = ev["ids"] or [int(ev["first"].argmax())]
        e2 = self.rn.evaluate(ids2, None, 20, tf=(dids, gv[1 if pref else 0]))
        rec.update(n_deleted=len(U), del_answer=e2["text"], del_right=alias_match(e2["text"], c["answers"]),
                   del_margin=e2["lp_tf"][1] - e2["lp_tf"][0])
        return rec

    def shared(self, c):
        from common import alias_match, is_non_answer
        import p43_eqset as Q
        A = self.A
        gv = [self.rn.answer_ids(c["gold"])]
        ev = self.answer(f"{c['question']}\n\n{Q.INSTR}", 16, gv)
        draft = ev["text"]
        right = alias_match(draft, c["aliases"])
        rec = {"qid": c["qid"], "draft_hf": draft, "right_hf": right,
               "borrow_hf": alias_match(draft, c["dom_aliases"]) and not right and not is_non_answer(draft),
               "reproduces": A.normalize(draft) == A.normalize(c["draft_vllm"]),
               "p_yes_gold": round(self.yes(c["ver_gold"]), 5), "p_yes_dom": round(self.yes(c["ver_dom"]), 5)}
        if not c.get("dom_screened_known"):
            rec["dom_draft"] = self.answer(f"{c['dom_question']}\n\n{Q.INSTR}", 16)["text"]
        cue = CUE.format(S=c["subj"], D=c["dom"])
        dids = ev["ids"] or [int(ev["first"].argmax())]
        ids = self.rn.encode(self.rn.chat(f"{c['question']}\n\n{cue}\n\n{Q.INSTR}"))[0]
        e2 = self.rn.evaluate(ids, None, 16, tf=(dids, gv[0]))
        rec.update(cue_answer=e2["text"], cue_right=alias_match(e2["text"], c["aliases"]),
                   cue_margin=e2["lp_tf"][1] - e2["lp_tf"][0])
        return rec


def cmd_test(a):
    todo = []
    for kind, f in (("borrowed", "helmet_cands.jsonl"), ("shared", "eq_cands.jsonl"), ("shared", "eq_cue_controls.jsonl")):
        if os.path.exists(f"{OUT}/{f}"):
            todo += [(kind, c) for c in read_jsonl(f"{OUT}/{f}")]
    todo = [x for i, x in enumerate(todo) if i % a.nparts == a.part]
    out = f"{OUT}/tests.part{a.part}.jsonl"
    done = {(json.loads(l)["qid"], json.loads(l).get("len")) for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in todo if (x[1]["qid"], x[1].get("len") if x[0] == "borrowed" else None) not in done]
    print(f"[test] part {a.part}/{a.nparts}: {len(todo)} to do", flush=True)
    if not todo:
        return
    t = Tester()
    t0 = time.time()
    with open(out, "a") as f:
        for n, (kind, c) in enumerate(todo, 1):
            rec = t.borrowed(c) if kind == "borrowed" else t.shared(c)
            rec["kind"] = kind
            rec["cue_control"] = bool(c.get("cue_control"))
            if kind == "shared":
                rec["len"] = None
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0 or kind == "borrowed":
                print(f"  {n}/{len(todo)} {kind} {c['qid']} ({time.time() - t0:.0f}s)", flush=True)


# ================================================================================================ report
def passes(kind, c, t, cue_ok=True):
    """-> (strict, loose, first failed condition)."""
    from common import alias_match
    if kind == "borrowed":
        conds = [("K1 bare right", c["bare_right"]), ("K1 gold-only right", c["gold_right"]),
                 ("K6 HF still borrowed", t["still_borrowed"])]
        for nm, ok in conds:
            if not ok:
                return False, False, nm
        return t["del_right"], t["del_margin"] > 0, (None if t["del_right"] else "K3 deletion gives gold")
    known_d = c.get("dom_screened_known") or alias_match(t.get("dom_draft") or "", c["dom_aliases"])
    conds = [("K6 HF borrows", t["borrow_hf"]), ("K2 D known", known_d), ("K1 p_yes gold > 0.5", t["p_yes_gold"] > 0.5),
             ("K1 p_yes D's answer < 0.5", t["p_yes_dom"] < 0.5), ("K4 relation default", c["rel_default"] < REL_DEFAULT_MAX),
             ("K4 token default", c.get("tok_default", 0.0) < TOK_DEFAULT_MAX)]
    for nm, ok in conds:
        if not ok:
            return False, False, nm
    if not cue_ok:
        return True, True, None
    return t["cue_right"], t["cue_margin"] > 0, (None if t["cue_right"] else "K3 cue gives gold")


def cmd_report(a):
    T = {}
    for f in sorted(glob.glob(f"{OUT}/tests.part*.jsonl")):
        for t in read_jsonl(f):
            T[(t["qid"], t.get("len"))] = t
    st = json.load(open(f"{OUT}/cands_stats.json")) if os.path.exists(f"{OUT}/cands_stats.json") else {}
    L = ["# Knowledge-overshadowing screen on fresh pools (OLMo-3.1-32B-Instruct)\n",
         "Pre-registration: PREREG_M3SQ.md, \"Knowledge-overshadowing screen\". Stage 1 = vLLM candidates; stage 2 = HF tests.\n",
         "```", json.dumps(st, indent=1), "```\n"]
    P = L.append
    sets = {}
    ctrl = [t for t in T.values() if t.get("cue_control")]
    cbreak = sum(not t["cue_right"] for t in ctrl) / len(ctrl) if ctrl else float("nan")
    cue_ok = not (ctrl and cbreak > CUE_CTRL_MAX)
    P(f"Cue controls: {len(ctrl)}; the cue breaks {cbreak:.1%} of right answers "
      f"(limit {CUE_CTRL_MAX:.0%}) -> K3 cue {'used' if cue_ok else 'NOT used (flagged)'}.\n")
    for kind, f in (("borrowed", "helmet_cands.jsonl"), ("shared", "eq_cands.jsonl")):
        if not os.path.exists(f"{OUT}/{f}"):
            continue
        C = read_jsonl(f"{OUT}/{f}")
        fails, rows = Counter(), []
        for c in C:
            t = T.get((c["qid"], c["len"] if kind == "borrowed" else None))
            if t is None:
                fails["not tested"] += 1
                continue
            s, lo, why = passes(kind, c, t, cue_ok if kind == "shared" else True)
            fails[why or "passes"] += 1
            if s or lo:
                rows.append({**{k: c[k] for k in c if k != "units"}, **t, "strict": s, "loose": lo})
        sets[kind] = rows
        P(f"## {kind}: {len(C)} candidates\n")
        P("| first failed condition | items |\n|---|---|")
        for k, v in fails.most_common():
            P(f"| {k} | {v} |")
        P(f"\n**strict {sum(r['strict'] for r in rows)}**, loose {sum(r['loose'] for r in rows)}.\n")
        by = Counter((r.get("ds") or r.get("rel"), r["strict"]) for r in rows)
        P("| group | strict | loose only |\n|---|---|---|")
        for g in sorted({k[0] for k in by}):
            P(f"| {g} | {by[(g, True)]} | {by[(g, False)]} |")
        P("")
        write_jsonl(f"{OUT}/{kind}_screened.jsonl", rows)
    # review sheet (K5): opened only after the reviewer is chosen
    with open(f"{OUT}/review_sheet.md", "w") as f:
        f.write("# K5 review sheet: is the gold label valid and unique, and is the draft really wrong?\n\n")
        f.write("| kind | id | question | gold | draft | competitor | answer when removed / cued | strict | valid? |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for kind, rows in sets.items():
            for r in rows:
                comp = r.get("dom") or f"{r.get('n_deleted')} passage(s)"
                alt = r.get("cue_answer") or r.get("del_answer")
                gold = r.get("gold") if kind == "shared" else r["answers"][0]
                f.write(f"| {kind} | {r['qid']}{'|' + r['len'] if r.get('len') else ''} | {r['question'][:70]} | {gold} | "
                        f"{(r.get('draft_hf') or '')[:40]} | {comp[:40]} | {(alt or '')[:40]} | {r['strict']} | |\n")
    txt = "\n".join(L)
    open(f"{OUT}/report.md", "w").write(txt + "\n")
    print(txt)


# ================================================================================================ selftest
def cmd_selftest(a):
    res = []
    # 1. pairing = the Direction 3 pilot on its own targets (same D for the same S)
    old = read_jsonl(f"{HERE}/out_eqset/screen.jsonl")
    pr = Pairer(old)
    d3 = read_jsonl(f"{HERE}/out_d3pilot/items.jsonl")
    tgt = {}
    import p43_eqset as Q
    for P_, (pat, *_r) in Q.REL.items():
        for sp in ("train", "dev"):
            for i, d in enumerate(json.load(open(f"{Q.DATA}/{sp}/{P_}.{sp}.json"))):
                tgt[f"eq{P_}{sp[0]}{i}"] = d
    same = diff = 0
    ex = []
    for it in d3:
        d = tgt[it["target"]]
        r = {"id": it["target"], "rel": it["rel"], "subj": it["subj"], "question": d["question"], "answers": d["answers"]}
        p = pr.pair(r)
        ok = p is not None and p[0] == it["set"] and (p[1]["subj"] == it["dom"] or p[1]["conf"] == it["dom_conf"])  # tie
        same += ok
        diff += not ok
        if not ok and len(ex) < 3:
            ex.append((it["subj"], it["set"], it["dom"], p and (p[0], p[1]["subj"])))
    res.append(("pairing reproduces the pilot's (set, D) for its targets", diff == 0, f"same {same}, differ {diff} {ex}"))
    # 2. Defaults index = a direct alias_match loop
    from common import alias_match
    dfl = Defaults(pr.screen)
    okd, det = True, []
    for x in d3[:40]:
        v, n = dfl.share(x["rel"], x["dom_aliases"], excl={x["target"]})
        xs = [r for r in pr.screen if r["rel"] == x["rel"] and r["id"] != x["target"]
              and not any(alias_match(g, x["dom_aliases"]) for g in r["answers"])]
        v2 = sum(alias_match(r["ans"] or "", x["dom_aliases"]) for r in xs) / len(xs) if xs else 0.0
        okd &= abs(v - v2) < 1e-12 and n == len(xs)
        det.append(round(v, 3))
    res.append(("relation default index = direct loop (40 pilot items)", okd, f"{det[:8]}"))
    # 3. HELMET build on the already-used NQ files (structure only; nothing written)
    import p54_helmet as H
    items, stt = helmet_build({"nq": H.FILES["nq"]}, {"8k": "k50"}, "helmet2", 0, data=H.DATA)
    nl = Counter(sum(u["lic"] for u in it["units"]) for it in items)
    res.append(("HELMET build on NQ k50 (structure)", len(items) > 300 and nl[0] == 0, f"{len(items)} items, gold passages {dict(nl)}"))
    # 4. EQ pool size and reserved parts untouched
    rows = eq_pool()
    bad = [r for r in rows if Q.part_of(r["id"]) not in (0, 1)]
    oldids = {r["id"] for r in old}
    res.append(("EQ pool: parts 0-1 only, none screened before", not bad and not any(r["id"] in oldids for r in rows),
                f"{len(rows)} rows"))
    # 5. stage-2 tests on a tiny random model (structure; answers are noise)
    import p56_ascale as A
    A.register()
    m, tok = A.tiny_model()
    t = Tester(A.Runner(model=m, tok=tok))
    bc = next(r for r in read_jsonl(f"{HERE}/../datasets/borrowed/borrowed.jsonl") if r["review"] == "clear" and r["length"] == "8k")
    c = {"qid": "x", "len": "8k", "question": bc["question"], "answers": bc["gold_answers"], "units": bc["passages"],
         "gold": bc["answer_gold_passages_only"], "bare": bc["answer_bare"], "ctx": bc["answer_context"]}
    rb = t.borrowed(c)
    res.append(("tester.borrowed runs", "still_borrowed" in rb, json.dumps({k: rb[k] for k in rb if k != 'draft_hf'})[:160]))
    rf = t.borrowed(c, force=True)
    nU = len(A.borrowed_unit(c["units"], A.strip_answer(c["ctx"])))
    res.append(("tester.borrowed deletion path", rf.get("n_deleted") == nU and nU > 0 and math.isfinite(rf["del_margin"]),
                f"deleted {rf.get('n_deleted')} of {len(c['units'])} passages, margin {rf.get('del_margin', float('nan')):.2f}"))
    sc = d3[0]
    sc = {**sc, "draft_vllm": "x", "dom_screened_known": False}
    rs = t.shared(sc)
    res.append(("tester.shared runs", {"p_yes_gold", "p_yes_dom", "cue_margin", "dom_draft"} <= set(rs),
                f"p_yes {rs['p_yes_gold']:.3f}/{rs['p_yes_dom']:.3f} cue margin {rs['cue_margin']:.2f}"))
    # 6. pass rules on hand-made records
    cb = {"bare_right": True, "gold_right": True}
    tb = {"still_borrowed": True, "del_right": True, "del_margin": 1.0}
    cs = {"dom_screened_known": True, "dom_aliases": ["x"], "rel_default": 0.0, "tok_default": 0.5}
    ts = {"borrow_hf": True, "p_yes_gold": 0.9, "p_yes_dom": 0.1, "cue_right": True, "cue_margin": 1.0}
    r1 = passes("borrowed", cb, tb) == (True, True, None)
    r2 = passes("shared", cs, ts)[2] == "K4 token default"
    r3 = passes("shared", {**cs, "tok_default": 0.0}, {**ts, "cue_right": False, "cue_margin": 0.5}) == (False, True, "K3 cue gives gold")
    res.append(("pass rules", r1 and r2 and r3, f"{r1} {r2} {r3}"))
    ok = True
    for nm, good, det in res:
        print(("PASS " if good else "FAIL ") + nm + " | " + det, flush=True)
        ok &= good
    print("[selftest] PASS" if ok else "[selftest] FAIL")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("helmet-build", "eq-pool", "cands", "report", "selftest"):
        sp.add_parser(c)
    v = sp.add_parser("vllm")
    v.add_argument("--skip-helmet", action="store_true")
    v.add_argument("--skip-eq", action="store_true")
    t = sp.add_parser("test")
    t.add_argument("--part", type=int, default=0)
    t.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()
    {"helmet-build": cmd_helmet_build, "eq-pool": cmd_eq_pool, "vllm": cmd_vllm, "cands": cmd_cands, "test": cmd_test,
     "report": cmd_report, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
