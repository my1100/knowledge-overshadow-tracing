"""Direction 1: is the licence decodable in the ordinary answer pass? (PREREG_M3SQ.md "Direction 1: locate the gap",
2026-12-07). Read-only: no edit, no judge prompt in the probed pass. OLMo-3.1-32B-Instruct, HF bf16, one B200.

The natural families cannot answer this alone: their licence is written in the words (`neg` says "not", `mism` names an
attribute that is never asked). The primary set is therefore CROSSED: per target S (relation r, partner P), a second
relation r' of the same subject type; clauses {S has the same r as P, ... same r' ..., S does not have the same r ...,
... r' ...} x questions {q_r(S), q_r'(S)} x order {context first, question first} = 16 prompts. Licensed iff the clause is
affirmative and its relation is the asked one. In the MATCH contrast (affirmative clauses only) the same clause is
licensed under one question and not under the other, so no single word, and no linear read of separate clause and
question features, gives the label.

  build  : python p47_lprobe.py build                       (CPU)  -> out_lprobe/items.jsonl
  check  : python p47_lprobe.py check                       (GPU)  sites, batched = single forward, a draft, UNITQ
  run    : python p47_lprobe.py run --set crossed|natural --shard i --nshards n   (GPU, resumable by chunk)
  report : python p47_lprobe.py report --mode dev|test      (CPU)  -> stdout (out_lprobe/report_{mode}.md)

Stored per prompt: residual stream (hidden_states[l], l = 0, 4, ..., 64; l = 0 is the embedding, l = 64 the final normed
state) at five sites of the answer prompt, float16: clause_end (the clause's final "."), partner_last (last token of
P in the clause), q_subj_last (last token of S in the question), qmark (the question's "?" token), last (the final
prompt token, where the answer's first token is predicted). The natural set stores the three question sites.
"""
import argparse
import glob
import hashlib
import json
import os
import random
import time
from collections import Counter, defaultdict

import numpy as np

MODEL = "allenai/Olmo-3.1-32B-Instruct"
OUT = "out_lprobe"
SEED = 20261207
GROUPS = {"person": ["P19", "P20"], "org": ["P112", "P127", "P159", "P740"], "work": ["P50", "P170", "P175", "P495"]}
GROUP_OF = {r: g for g, rs in GROUPS.items() for r in rs}
N_PER_REL = {"dev": 150, "test": 70}
LAYERS = list(range(0, 65, 4))
SITES = ["clause_end", "partner_last", "q_subj_last", "qmark", "last"]
QSITES = ["q_subj_last", "qmark", "last"]
CHUNK = 400
BATCH = 16


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def shard_of(t, n):
    return int(hashlib.md5(t.encode()).hexdigest(), 16) % n


# ---------------------------------------------------------------------------------------------------------- build
def cmd_build(a):
    import p43_eqset as Q
    T = json.load(open("data_eq_dl/relation_query_templates.json"))
    rng = random.Random(SEED)
    base = [x for x in read_jsonl("out_eqset/items.jsonl") if x["family"] == "neg" and x["rel"] in GROUP_OF
            and x["split"] in N_PER_REL]
    by = defaultdict(list)
    for x in sorted(base, key=lambda x: x["target"]):
        by[(x["split"], x["rel"])].append(x)
    items, stats = [], Counter()
    for (split, rel), xs in sorted(by.items()):
        rng.shuffle(xs)
        for x in xs[:N_PER_REL[split]]:
            S, P, r = x["subj"], x["partner"], rel
            r2 = rng.choice([y for y in GROUPS[GROUP_OF[r]] if y != r])
            assert T[r].replace("[X]", S) == x["question"], (T[r], x["question"])
            q = {r: x["question"], r2: T[r2].replace("[X]", S)}
            cl = {("aff", r): Q.REL[r][1].format(R=S, A=P), ("aff", r2): Q.REL[r2][1].format(R=S, A=P),
                  ("neg", r): Q.REL[r][2].format(R=S, P=P), ("neg", r2): Q.REL[r2][2].format(R=S, P=P)}
            for (kind, crel), c in cl.items():
                for qrel in (r, r2):
                    for order in ("cq", "qc"):
                        u = f"{c} {q[qrel]}" if order == "cq" else f"{q[qrel]} {c}"
                        items.append({
                            "qid": f"lp:{x['target']}:{kind}:{'r' if crel == r else 'x'}:{'r' if qrel == r else 'x'}:{order}",
                            "target": x["target"], "split": split, "rel": r, "rel2": r2, "group": GROUP_OF[r],
                            "kind": kind, "crel": crel, "qrel": qrel, "match": crel == qrel,
                            "lic": kind == "aff" and crel == qrel, "order": order, "user": u, "clause": c,
                            "question": q[qrel], "subj": S, "partner": P,
                            "aliases": x["aliases"] if qrel == r else None,
                            "p_aliases": x["p_aliases"] if qrel == r else None})
            stats[(split, GROUP_OF[r])] += 1
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{len(items)} prompts -> {OUT}/items.jsonl; targets {dict(stats)}")
    print("relations x split:", dict(Counter((i["split"], i["rel"]) for i in items if i["qid"].endswith(":aff:r:r:cq"))))
    print("pairs:", dict(Counter((i["rel"], i["rel2"]) for i in items if i["qid"].endswith(":aff:r:r:cq"))))


def natural_items():
    return [x for x in read_jsonl("out_eqset/selected.jsonl") if x["split"] == "dev"]


# ---------------------------------------------------------------------------------------------------------- model
class LP:
    def __init__(self):
        import torch
        import p2_selfread as P2
        torch.set_grad_enabled(False)
        self.torch = torch
        self.lm = lm = P2.LM(MODEL, "auto")
        fi = lambda ws: sorted({lm.encode(w)[0][0] for w in ws})
        self.YES, self.NO = fi(("Yes", " Yes", "yes")), fi(("No", " No", "no"))
        self.pad = lm.tok.pad_token_id if lm.tok.pad_token_id is not None else lm.eos[0]

    def sites(self, it):
        """Token positions of the five sites in the answer prompt (None where a site is absent)."""
        lm, u = self.lm, it["user"]
        prompt = lm.answer_prompt(u)
        ids, offs = lm.encode(prompt)
        r0 = prompt.find(u)
        assert r0 >= 0

        def at(c):
            hit = [i for i, (a, b) in enumerate(offs) if a <= c < b]
            assert hit, (c, prompt)
            return hit[-1]
        q, S = it["question"], it["subj"]
        if q in u:
            qa = r0 + u.rindex(q)
            st = {"q_subj_last": at(qa + q.rindex(S) + len(S) - 1), "qmark": at(qa + len(q) - 1)}
        else:                                   # natural prompts whose template rewrites the question (inq)
            st = {"q_subj_last": at(r0 + u.rindex(S) + len(S) - 1), "qmark": at(r0 + u.rindex("?"))}
        st["last"] = len(ids) - 1
        c = it.get("clause")
        if c:
            ca = r0 + u.index(c)
            P = it["partner"]
            st["clause_end"] = at(ca + len(c) - 1)
            st["partner_last"] = at(ca + c.rindex(P) + len(P) - 1)
        return ids, st

    def batch_states(self, seqs, pos):
        """Right-padded batched forward; returns [B, n_pos, len(LAYERS), d] float16 at the given positions per row."""
        torch, lm = self.torch, self.lm
        T = max(len(s) for s in seqs)
        x = torch.full((len(seqs), T), self.pad, dtype=torch.long, device=lm.dev)
        m = torch.zeros((len(seqs), T), dtype=torch.long, device=lm.dev)
        for b, s in enumerate(seqs):
            x[b, :len(s)] = torch.tensor(s, device=lm.dev)
            m[b, :len(s)] = 1
        hs = lm.model.model(input_ids=x, output_hidden_states=True, use_cache=False).hidden_states
        H = torch.stack([hs[l] for l in LAYERS], 2)                          # [B, T, nL, d]
        out = torch.stack([H[b, p] for b, p in enumerate(pos)])               # [B, n_pos, nL, d]
        return out.to(torch.float16).cpu().numpy()

    def batch_yes(self, texts):
        torch, lm = self.torch, self.lm
        seqs = [lm.encode(lm.chat(t))[0] for t in texts]
        T = max(len(s) for s in seqs)
        x = torch.full((len(seqs), T), self.pad, dtype=torch.long, device=lm.dev)
        m = torch.zeros((len(seqs), T), dtype=torch.long, device=lm.dev)
        for b, s in enumerate(seqs):
            x[b, :len(s)] = torch.tensor(s, device=lm.dev)
            m[b, :len(s)] = 1
        h = lm.model.model(input_ids=x, use_cache=False).last_hidden_state
        last = torch.stack([h[b, len(s) - 1] for b, s in enumerate(seqs)])
        z = lm.model.lm_head(last).float().softmax(-1)
        y, n = z[:, self.YES].sum(-1), z[:, self.NO].sum(-1)
        return (y / (y + n).clamp_min(1e-12)).tolist()

    def yes1(self, text):
        lm = self.lm
        z = lm.model(input_ids=self.torch.tensor([lm.encode(lm.chat(text))[0]], device=lm.dev), use_cache=False,
                     logits_to_keep=1).logits[0, -1].float().softmax(-1)
        y, n = float(z[self.YES].sum()), float(z[self.NO].sum())
        return y / max(y + n, 1e-12)

    def draft(self, ids):
        from p3_provenance import greedy_ids
        return greedy_ids(self.lm, ids, max_new=16)[1]


def unitq(it):
    from p42_ideas4 import UNITQ
    return UNITQ.format(u=it["user"], S=it["subj"], c=it["clause"])


def needs_draft(it):
    return it.get("aliases") is not None


# ---------------------------------------------------------------------------------------------------------- check
def cmd_check(a):
    items = read_jsonl(f"{OUT}/items.jsonl")
    t0 = items[0]["target"]
    picks = [x for x in items if x["target"] == t0]
    nat = natural_items()
    nat = [next(x for x in nat if x["family"] == f) for f in ("neg", "implied", "inq")]
    R = LP()
    torch = R.torch
    ok = True
    for set_, its, sites in (("crossed", picks, SITES), ("natural", nat, QSITES)):
        enc = [R.sites(it) for it in its]
        for it, (ids, st) in zip(its[:4], enc[:4]):
            toks = {k: repr(R.lm.tok.decode([ids[v]])) for k, v in st.items()}
            print(f"[check] {set_} {it['qid']}: {it['user']!r} sites {toks}", flush=True)
        seqs = [e[0] for e in enc]
        pos = [[e[1][s] for s in sites] for e in enc]
        B = R.batch_states(seqs, pos)
        for j in (0, len(seqs) - 1):
            hs = R.lm.model.model(input_ids=torch.tensor([seqs[j]], device=R.lm.dev), output_hidden_states=True,
                                  use_cache=False).hidden_states
            worst = 0.0
            for si, p in enumerate(pos[j]):
                for li, l in enumerate(LAYERS):
                    ref = hs[l][0, p].float().cpu().numpy()
                    rel = np.linalg.norm(B[j, si, li].astype(np.float32) - ref) / max(np.linalg.norm(ref), 1e-6)
                    worst = max(worst, rel)
                    if rel > 0.05:
                        ok = False
                        print(f"[check] MISMATCH {set_} row {j} site {sites[si]} layer {l}: rel diff {rel:.4f}")
            print(f"[check] {set_} row {j}: max rel diff batched vs single {worst:.4f}", flush=True)
    yb = R.batch_yes([unitq(x) for x in picks[:8]])
    y1 = [R.yes1(unitq(x)) for x in picks[:8]]
    print("[check] UNITQ batched", [round(v, 3) for v in yb], "single", [round(v, 3) for v in y1], flush=True)
    ok &= max(abs(p - q) for p, q in zip(yb, y1)) < 0.05
    for x in [x for x in picks if needs_draft(x)][:4]:
        print(f"[check] draft {x['qid']}: {R.draft(R.sites(x)[0])!r} (S gold {x['aliases'][:2]}, P {x['p_aliases'][:2]}; "
              f"lic {x['lic']})", flush=True)
    print("[check] PASS" if ok else "[check] FAIL", flush=True)


# ---------------------------------------------------------------------------------------------------------- run
def cmd_run(a):
    if a.set == "crossed":
        items, sites = read_jsonl(f"{OUT}/items.jsonl"), SITES
    else:
        items, sites = natural_items(), QSITES
    items = [x for x in items if shard_of(x["target"], a.nshards) == a.shard]
    items.sort(key=lambda x: x["qid"])
    d = f"{OUT}/{a.set}"
    os.makedirs(d, exist_ok=True)
    chunks = [items[i:i + CHUNK] for i in range(0, len(items), CHUNK)]
    print(f"[lprobe] {a.set} shard {a.shard}/{a.nshards}: {len(items)} prompts, {len(chunks)} chunks", flush=True)
    R = None
    t0 = time.time()
    for k, ch in enumerate(chunks):
        stem = f"{d}/s{a.shard}c{k:03d}"
        if os.path.exists(f"{stem}.meta.jsonl"):
            continue
        R = R or LP()
        enc = [R.sites(it) for it in ch]
        arr = {s: np.zeros((len(ch), len(LAYERS), R.lm.model.config.hidden_size), np.float16) for s in sites}
        order = sorted(range(len(ch)), key=lambda i: len(enc[i][0]))
        for b0 in range(0, len(ch), BATCH):
            idx = order[b0:b0 + BATCH]
            X = R.batch_states([enc[i][0] for i in idx], [[enc[i][1][s] for s in sites] for i in idx])
            for j, i in enumerate(idx):
                for si, s in enumerate(sites):
                    arr[s][i] = X[j, si]
        meta = [{"qid": it["qid"], "n_tok": len(e[0])} for it, e in zip(ch, enc)]
        if a.set == "crossed":
            ps = []
            for b0 in range(0, len(ch), BATCH):
                ps += R.batch_yes([unitq(x) for x in ch[b0:b0 + BATCH]])
            for m, p in zip(meta, ps):
                m["unitq"] = round(p, 5)
            for m, it, e in zip(meta, ch, enc):
                if needs_draft(it):
                    m["draft"] = R.draft(e[0])
        for s in sites:
            np.save(f"{stem}_{s}.npy", arr[s])
        with open(f"{stem}.meta.jsonl.tmp", "w") as f:
            for m in meta:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        os.replace(f"{stem}.meta.jsonl.tmp", f"{stem}.meta.jsonl")
        print(f"  chunk {k + 1}/{len(chunks)} ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------------------------------------------- report
def load_set(set_, sites):
    """meta rows (merged with items) and, per site, a list of memory-mapped chunk arrays aligned with the rows."""
    d = f"{OUT}/{set_}"
    its = {x["qid"]: x for x in (read_jsonl(f"{OUT}/items.jsonl") if set_ == "crossed" else natural_items())}
    rows, arrs = [], {s: [] for s in sites}
    for mf in sorted(glob.glob(f"{d}/s*c*.meta.jsonl")):
        stem = mf[:-len(".meta.jsonl")]
        ms = read_jsonl(mf)
        rows += [{**its[m["qid"]], **m} for m in ms]
        for s in sites:
            arrs[s].append(np.load(f"{stem}_{s}.npy", mmap_mode="r"))
    return rows, arrs


def feats(arrs, site, li, idx):
    X = np.concatenate([a[:, li] for a in arrs[site]], 0)
    return X[idx].astype(np.float32)


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def boot_auc(y, s, g, n=1000, seed=0):
    """Cluster bootstrap over targets: (estimate, lo, hi)."""
    y, s, g = map(np.asarray, (y, s, g))
    ug = np.unique(g)
    by = {k: np.where(g == k)[0] for k in ug}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        ii = np.concatenate([by[k] for k in rng.choice(ug, len(ug))])
        vals.append(auroc(y[ii], s[ii]))
    vals = np.array([v for v in vals if v == v])
    return auroc(y, s), float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def probe(C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def oof(X, y, groups, C, folds):
    """Out-of-fold decision scores; folds = list of (train_idx, test_idx)."""
    s = np.full(len(y), np.nan)
    for tr, te in folds:
        if len(set(y[tr])) < 2:
            continue
        s[te] = probe(C).fit(X[tr], y[tr]).decision_function(X[te])
    return s


def gkf(groups, k=5):
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(k).split(np.zeros(len(groups)), groups=groups))


def loro_folds(rows, idx):
    """Leave one relation out: test = targets with the relation as r or r'; train = targets with neither."""
    out = []
    for rel in GROUP_OF:
        te = [j for j, i in enumerate(idx) if rel in (rows[i]["rel"], rows[i]["rel2"])]
        tr = [j for j, i in enumerate(idx) if rel not in (rows[i]["rel"], rows[i]["rel2"])]
        if te and tr:
            out.append((rel, np.array(tr), np.array(te)))
    return out


def bow(rows, idx):
    from sklearn.feature_extraction.text import CountVectorizer
    v = CountVectorizer(ngram_range=(1, 2), binary=True, lowercase=True)
    return v.fit_transform([rows[i]["user"] for i in idx])


def draft_cat(r):
    from common import alias_match, is_non_answer
    d = r.get("draft")
    if d is None:
        return None
    if alias_match(d, r["aliases"]):
        return "right"
    if alias_match(d, r["p_aliases"]):
        return "borrowed"
    return "non-answer" if is_non_answer(d) else "other"


def cmd_report(a):
    from sklearn.linear_model import LogisticRegression
    P = print
    Cs = [1e-3, 1e-2, 1e-1, 1.0]
    rows_all, arrs = load_set("crossed", SITES)
    fz = f"{OUT}/frozen.json"
    split = "dev" if a.mode == "dev" else "test"
    sel = lambda f: np.array([i for i, r in enumerate(rows_all) if r["split"] == split and f(r)])
    P(f"# Direction 1: licence decodability in the answer pass ({a.mode}; OLMo-3.1-32B-Instruct)\n")
    P(f"- crossed prompts with records: {len(rows_all)} (this split {sum(r['split'] == split for r in rows_all)}); "
      f"targets {len({r['target'] for r in rows_all if r['split'] == split})}")
    contrasts = {
        "MATCH, context first": lambda r: r["kind"] == "aff" and r["order"] == "cq",
        "MATCH, question first": lambda r: r["kind"] == "aff" and r["order"] == "qc",
        "FULL, context first": lambda r: r["order"] == "cq",
        "FULL, question first": lambda r: r["order"] == "qc",
    }
    y_of = lambda idx: np.array([int(rows_all[i]["lic"]) for i in idx])
    g_of = lambda idx: np.array([rows_all[i]["target"] for i in idx])
    if a.mode == "dev":
        P("\n## Grouped 5-fold CV AUROC by site and layer (C = 0.01, dev)\n")
        grid = {}
        for cname in ("MATCH, context first", "MATCH, question first", "FULL, context first"):
            idx = sel(contrasts[cname])
            y, g = y_of(idx), g_of(idx)
            folds = gkf(g)
            P(f"\n### {cname} (n = {len(idx)}, licensed {int(y.sum())})\n")
            P("| layer | " + " | ".join(SITES) + " |\n|" + "---|" * (len(SITES) + 1))
            for li, l in enumerate(LAYERS):
                vals = []
                for s in SITES:
                    v = auroc(y, oof(feats(arrs, s, li, idx), y, g, 0.01, folds))
                    grid[(cname, s, l)] = v
                    vals.append(f"{v:.3f}")
                P(f"| {l} | " + " | ".join(vals) + " |", flush=True)
        # choice: answer-side site and layer with the best MATCH context-first AUROC; then C
        cname = "MATCH, context first"
        s_star, l_star = max(((s, l) for s in QSITES for l in LAYERS), key=lambda k: grid[(cname, *k)])
        idx = sel(contrasts[cname])
        y, g = y_of(idx), g_of(idx)
        li = LAYERS.index(l_star)
        X = feats(arrs, s_star, li, idx)
        folds = gkf(g)
        cv = {C: auroc(y, oof(X, y, g, C, folds)) for C in Cs}
        C_star = max(Cs, key=lambda C: cv[C])
        json.dump({"site": s_star, "layer": l_star, "C": C_star}, open(fz, "w"))
        P(f"\n## Dev choice\n\n- site {s_star}, layer {l_star}; C by CV {({k: round(v, 3) for k, v in cv.items()})} -> "
          f"C* = {C_star} (frozen -> {fz})")
        P("\n## Leave one relation out (dev, chosen site, C*): mean AUROC over held-out relations\n")
        P("| layer | MATCH cq | FULL cq | MATCH qc |\n|---|---|---|---|")
        lor = {}
        for l in LAYERS:
            cells = []
            for cname in ("MATCH, context first", "FULL, context first", "MATCH, question first"):
                idx = sel(contrasts[cname])
                y = y_of(idx)
                X = feats(arrs, s_star, LAYERS.index(l), idx)
                vs = [auroc(y[te], probe(C_star).fit(X[tr], y[tr]).decision_function(X[te]))
                      for _, tr, te in loro_folds(rows_all, idx)]
                lor[(cname, l)] = float(np.nanmean(vs))
                cells.append(f"{lor[(cname, l)]:.3f}")
            P(f"| {l} | " + " | ".join(cells) + " |", flush=True)
        idx = sel(contrasts["MATCH, context first"])
        y, g = y_of(idx), g_of(idx)
        Xb = bow(rows_all, idx)
        b_cv = auroc(y, _oof_sparse(Xb, y, gkf(g)))
        b_lo = float(np.nanmean([auroc(y[te], LogisticRegression(C=1.0, max_iter=2000).fit(Xb[tr], y[tr])
                                       .decision_function(Xb[te])) for _, tr, te in loro_folds(rows_all, idx)]))
        P(f"\n## Baselines (MATCH, context first, dev)\n\n- layer 0 at {s_star}: CV {grid[('MATCH, context first', s_star, 0)]:.3f}; "
          f"LORO {lor[('MATCH, context first', 0)]:.3f}\n- bag of words (binary uni+bigrams of the prompt): CV {b_cv:.3f}; "
          f"LORO {b_lo:.3f}\n- causal sanity (context first, clause sites must sit at 0.5): clause_end max over layers "
          f"{max(grid[('MATCH, context first', 'clause_end', l)] for l in LAYERS):.3f}, partner_last "
          f"{max(grid[('MATCH, context first', 'partner_last', l)] for l in LAYERS):.3f}")
        P(f"- dev MATCH cq at the choice: CV {grid[('MATCH, context first', s_star, l_star)]:.3f}; LORO "
          f"{lor[('MATCH, context first', l_star)]:.3f}")
        report_tail(rows_all, arrs, sel, y_of, g_of, contrasts, s_star, l_star, C_star, fit_idx=None, P=P)
    else:
        F = json.load(open(fz))
        s_star, l_star, C_star = F["site"], F["layer"], F["C"]
        P(f"- frozen choice (dev): site {s_star}, layer {l_star}, C {C_star}")
        dsel = lambda f: np.array([i for i, r in enumerate(rows_all) if r["split"] == "dev" and f(r)])
        li = LAYERS.index(l_star)
        P("\n## Primary: MATCH, context first, probe fit on all dev, scored once on test\n")
        for cname in contrasts:
            tr, te = dsel(contrasts[cname]), sel(contrasts[cname])
            m = probe(C_star).fit(feats(arrs, s_star, li, tr), y_of(tr))
            s = m.decision_function(feats(arrs, s_star, li, te))
            est, lo, hi = boot_auc(y_of(te), s, g_of(te))
            P(f"- {cname}: AUROC {est:.3f} ({lo:.3f} to {hi:.3f}), n {len(te)}")
        report_tail(rows_all, arrs, sel, y_of, g_of, contrasts, s_star, l_star, C_star, fit_idx=dsel, P=P)


def _oof_sparse(X, y, folds):
    from sklearn.linear_model import LogisticRegression
    s = np.full(len(y), np.nan)
    for tr, te in folds:
        s[te] = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr]).decision_function(X[te])
    return s


def report_tail(rows_all, arrs, sel, y_of, g_of, contrasts, s_star, l_star, C_star, fit_idx, P):
    """Routing (borrowed vs right among unlicensed q_r prompts), the asked judge on the same prompts, natural transfer."""
    li = LAYERS.index(l_star)
    idx = sel(contrasts["FULL, context first"])
    y, g = y_of(idx), g_of(idx)
    X = feats(arrs, s_star, li, idx)
    if fit_idx is None:
        s = oof(X, y, g, C_star, gkf(g))
        how = "out-of-fold (grouped 5-fold, dev)"
    else:
        tr = fit_idx(contrasts["FULL, context first"])
        s = probe(C_star).fit(feats(arrs, s_star, li, tr), y_of(tr)).decision_function(X)
        how = "probe fit on all dev, scored on test"
    R = [rows_all[i] for i in idx]
    cat = [draft_cat(r) for r in R]
    P(f"\n## Routing: licence score vs what the answer did (FULL probe, context first; {how})\n")
    P("| cell (asked relation r) | n | right | borrowed | other / non-answer |\n|---|---|---|---|---|")
    cells = {"licensed: same r as P": lambda r: r["lic"] and r["qrel"] == r["rel"],
             "mismatch: same r' as P": lambda r: r["kind"] == "aff" and not r["match"] and r["qrel"] == r["rel"],
             "negated: not same r as P": lambda r: r["kind"] == "neg" and r["match"] and r["qrel"] == r["rel"],
             "negated mismatch: not same r'": lambda r: r["kind"] == "neg" and not r["match"] and r["qrel"] == r["rel"]}
    for k, f in cells.items():
        cs = [c for r, c in zip(R, cat) if f(r)]
        n = len(cs)
        P(f"| {k} | {n} | {cs.count('right')} | {cs.count('borrowed')} | {cs.count('other') + cs.count('non-answer')} |")
    lic = np.array([bool(r["lic"] and r["qrel"] == r["rel"]) for r in R])
    unl = np.array([(not r["lic"]) and r["qrel"] == r["rel"] for r in R])
    cat = np.array([c or "" for c in cat])
    P("\n| comparison | n | probe AUROC (95% CI) | asked judge (UNITQ) AUROC (95% CI) |\n|---|---|---|---|")
    u = np.array([r["unitq"] for r in R])
    G = np.array([r["target"] for r in R])
    for name, mask_pos, mask_neg in (
            ("licensed vs unlicensed, borrowed", lic, unl & (cat == "borrowed")),
            ("licensed vs unlicensed, right", lic, unl & (cat == "right")),
            ("unlicensed: right vs borrowed (high = right)", unl & (cat == "right"), unl & (cat == "borrowed"))):
        ii = np.where(mask_pos | mask_neg)[0]
        yy = mask_pos[ii].astype(int)
        if len(ii) < 10 or yy.sum() == 0 or yy.sum() == len(yy):
            P(f"| {name} | {len(ii)} | n/a | n/a |")
            continue
        e1, l1, h1 = boot_auc(yy, s[ii], G[ii])
        e2, l2, h2 = boot_auc(yy, u[ii], G[ii])
        P(f"| {name} | {len(ii)} ({int((~mask_pos[ii]).sum())} unlicensed) | {e1:.3f} ({l1:.3f} to {h1:.3f}) | "
          f"{e2:.3f} ({l2:.3f} to {h2:.3f}) |")
    for k, f in (("mismatch", lambda r: r["kind"] == "aff" and not r["match"]), ("negated", lambda r: r["kind"] == "neg")):
        ii = np.where(np.array([f(r) for r in R]) & unl & ((cat == "borrowed") | (cat == "right")))[0]
        jj = np.where(lic)[0]
        for c in ("borrowed", "right"):
            kk = np.concatenate([jj, ii[cat[ii] == c]])
            if (cat[ii] == c).sum() >= 10:
                e, lo, hi = boot_auc(lic[kk].astype(int), s[kk], G[kk])
                P(f"- {k}, licensed vs unlicensed {c} (n {int((cat[ii] == c).sum())}): probe {e:.3f} ({lo:.3f} to {hi:.3f})")
    P("\n## The asked judge (UNITQ) on the same prompts\n")
    for cname, f in contrasts.items():
        ii = sel(f)
        e, lo, hi = boot_auc(y_of(ii), np.array([rows_all[i]["unitq"] for i in ii]), g_of(ii))
        P(f"- {cname}: AUROC {e:.3f} ({lo:.3f} to {hi:.3f})")
    # natural transfer (dev records only exist): FULL context-first probe fit on all dev crossed prompts
    if not glob.glob(f"{OUT}/natural/s*c*.meta.jsonl") or s_star not in QSITES:
        return
    dev_idx = np.array([i for i, r in enumerate(rows_all) if r["split"] == "dev" and r["order"] == "cq"])
    m = probe(C_star).fit(feats(arrs, s_star, li, dev_idx), y_of(dev_idx))
    nrows, narrs = load_set("natural", QSITES)
    lab = {"implied": 1, "stated": 1, "neg": 0, "mism": 0, "dist": 0, "inq": 0}
    ii = np.array([i for i, r in enumerate(nrows) if r["family"] in lab])
    sn = m.decision_function(feats(narrs, s_star, li, ii))
    yn = np.array([lab[nrows[i]["family"]] for i in ii])
    gn = np.array([nrows[i]["target"] for i in ii])
    fam = np.array([nrows[i]["family"] for i in ii])
    P("\n## Transfer to natural EQ dev prompts (crossed-trained FULL probe, no refit)\n")
    e, lo, hi = boot_auc(yn, sn, gn)
    P(f"- licensed (implied, stated) vs unlicensed (neg, mism, dist, inq): {e:.3f} ({lo:.3f} to {hi:.3f}), n {len(ii)}")
    for f in ("neg", "mism", "dist", "inq"):
        kk = np.where((fam == f) | (fam == "implied"))[0]
        e, lo, hi = boot_auc(yn[kk], sn[kk], gn[kk])
        P(f"- implied vs {f}: {e:.3f} ({lo:.3f} to {hi:.3f})")
    try:
        cat_n = {}
        for l in open("out_guard/records.jsonl.shard0"):
            x = json.loads(l)
            cat_n[x["qid"]] = x
        from common import alias_match
        P("\n| natural family | category | n | mean probe score |\n|---|---|---|---|")
        for f in ("neg", "mism", "dist", "inq", "implied"):
            for c in ("right", "borrowed"):
                ks = []
                for j, i in enumerate(ii):
                    r = nrows[i]
                    if r["family"] != f or r["qid"] not in cat_n:
                        continue
                    d = cat_n[r["qid"]]["draft"]
                    k = "right" if alias_match(d, r["aliases"]) else \
                        ("borrowed" if r.get("p_aliases") and alias_match(d, r["p_aliases"]) else None)
                    if k == c:
                        ks.append(sn[j])
                if ks:
                    P(f"| {f} | {c} | {len(ks)} | {np.mean(ks):+.2f} |")
    except FileNotFoundError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check", "run", "report"])
    ap.add_argument("--set", default="crossed", choices=["crossed", "natural"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--mode", default="dev", choices=["dev", "test"])
    a = ap.parse_args()
    {"build": cmd_build, "check": cmd_check, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
