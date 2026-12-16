"""Analysis of the p7_internal.py mechanism check. Gold spans and labels are used here only, to measure
which internal signals (all computable in the single forward pass) find the subject and the
overshadower, which separate overshadowed from right answers, and where the partner must be blocked.

  python p7_analyze.py --trace out_internal/trace.jsonl --out out_internal/report.md
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from common import alias_match

BAND = {"layers 0-15": range(0, 4), "layers 16-31": range(4, 8), "layers 32-63": range(8, 16), "all layers": range(16)}


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def load(path):
    rs, seen = [], set()
    for f in sorted(glob.glob(path + ".shard*")):
        for l in open(f):
            r = json.loads(l)
            if r["qid"] not in seen:
                seen.add(r["qid"]); rs.append(r)
    return rs


def user_region(r):
    """token positions of the user message up to and excluding its final '?'"""
    qe = r["qend"]
    return [i for i, (s, e) in enumerate(r["offs"]) if s >= r["r0"] and i < qe and e > s]


def sig(r):
    """signal vectors over prompt positions, all computed in the single pass"""
    S = np.array(r["s_bins"])
    out = {f"direct supply, {b}": S[list(rg)].sum(0) for b, rg in BAND.items()}
    out["two-hop supply"] = np.array(r["s2"])
    if r["bind_q"]:
        B = np.array(r["bind_q"])
        out["'?' reads, layers 0-15"] = B[0:4].sum(0)
        out["'?' reads, all layers"] = B.sum(0)
    if r["early_sfx"]:
        out["suffix rollout, layers 0-15"] = np.array(r["early_sfx"])
    if r["early_q"]:
        out["'?' rollout, layers 0-15"] = np.array(r["early_q"])
    return out


def share(v, idx, region):
    v = np.clip(np.asarray(v, float), 0, None)
    tot = v[region].sum()
    return float(v[[i for i in idx if i in set(region)]].sum() / tot) if tot > 0 and idx else float("nan")


def familiarity(r, idx):
    """mean p(x_t | x_<t) over a name's tokens after its first: high for names the model knows"""
    p = [r["p_next"][i] for i in idx[1:] if r["p_next"][i] is not None]
    return float(np.mean(p)) if p else float("nan")


def analyze(args):
    rs = load(args.trace)
    prov = [r for r in rs if r["src"] == "prov"]
    over = [r for r in prov if r["group"] in ("overshadowed", "enriched")]
    right = [r for r in prov if r["group"] == "right"]
    ground = [r for r in rs if r["src"] == "ground"]
    ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
    L = ["# Mechanism check: single-pass internal signals (Qwen3.5-27B)\n",
         f"{len(rs)} prompts: {len(over)} overshadowed (natural + enriched), {len(right)} right drafts, "
         f"{sum(r['group'] == 'coincidence' for r in prov)} coincidence, {len(ground)} context-condition prompts "
         "(A distractor, B informative, D misleading fact, E informative with pronoun). Gold spans are used only "
         "to score the signals.\n",
         f"Decomposition exactness: the per-token parts rebuild every mixer's output at the answer position with "
         f"median relative error {np.median([r['recon_err_max'] for r in rs]):.2%} "
         f"(max {max(r['recon_err_max'] for r in rs):.2%}, bf16 rounding).\n"]

    # ---- subject from the '?' token's reads
    L += ["## 1. Finding the subject internally\n",
          "R̂ = the user-message token the question's '?' reads most (contribution norms). Hit = R̂ is a token of the gold subject.\n",
          "| reads used | hit, prov prompts | hit, context prompts |", "|---|---|---|"]
    for name, key in (("layers 0-15", slice(0, 4)), ("all layers", slice(0, 16))):
        hits = defaultdict(list)
        for r in rs:
            if not r["bind_q"] or not r["gold"].get("R"):
                continue
            reg = user_region(r)
            v = np.array(r["bind_q"])[key].sum(0)
            top = max(reg, key=lambda i: v[i])
            hits[r["src"]].append(top in r["gold"]["R"])
        L.append(f"| {name} | {np.mean(hits['prov']):.0%} (n={len(hits['prov'])}) | "
                 f"{np.mean(hits['ground']):.0%} (n={len(hits['ground'])}) |")

    # ---- overshadower signals
    L += ["\n## 2. Which internal signal points at the overshadower?\n",
          "For each signal: share of the user-message mass on the gold partner (P) and subject (R) tokens; "
          "*P top* = the top non-subject token is a partner token; AUROC = how well (P share − R share) separates "
          "overshadowed from right answers.\n",
          "| signal | P share, overshadowed | P share, right | R share, overshadowed | R share, right | P top, overshadowed | AUROC |",
          "|---|---|---|---|---|---|---|"]
    names = list(sig(over[0]).keys()) if over else []
    for nm in names:
        vals = {}
        for grp, rows in (("o", over), ("r", right)):
            ps, rs_, tops, diffs = [], [], [], []
            for r in rows:
                v = sig(r).get(nm)
                if v is None or not r["gold"].get("P") or not r["gold"].get("R"):
                    continue
                reg = user_region(r)
                p, q = share(v, r["gold"]["P"], reg), share(v, r["gold"]["R"], reg)
                ps.append(p); rs_.append(q); diffs.append(p - q)
                nonr = [i for i in reg if i not in r["gold"]["R"]]
                if nonr:
                    tops.append(max(nonr, key=lambda i: v[i]) in r["gold"]["P"])
            vals[grp] = (np.nanmean(ps), np.nanmean(rs_), np.mean(tops) if tops else np.nan, diffs)
        L.append(f"| {nm} | {vals['o'][0]:.2f} | {vals['r'][0]:.2f} | {vals['o'][1]:.2f} | {vals['r'][1]:.2f} | "
                 f"{vals['o'][2]:.0%} | {auroc(vals['o'][3], vals['r'][3]):.2f} |")
    fo = [familiarity(r, r["gold"]["P"]) - familiarity(r, r["gold"]["R"]) for r in over if r["gold"].get("P") and r["gold"].get("R")]
    fr = [familiarity(r, r["gold"]["P"]) - familiarity(r, r["gold"]["R"]) for r in right if r["gold"].get("P") and r["gold"].get("R")]
    L.append(f"| name familiarity gap, P − R (output logits) | – | – | – | – | – | {auroc(fo, fr):.2f} |")
    L.append(f"| answer confidence (lower = flag) | – | – | – | – | – | "
             f"{auroc([-r['p_star'] for r in over], [-r['p_star'] for r in right]):.2f} |")

    # ---- copy vs recall on context prompts
    L += ["\n## 3. Copy vs recall (context prompts)\n",
          "Share of direct answer supply (all layers) and two-hop supply on the stated-answer span (ANS) and on the partner (P).\n",
          "| condition | n | direct supply on ANS | direct supply on P | two-hop on ANS | two-hop on P |",
          "|---|---|---|---|---|---|"]
    for c in ("A", "B", "D", "E"):
        xs = [r for r in ground if r["group"] == c]
        if not xs:
            continue
        def m(key, span):
            out = []
            for r in xs:
                idx = r["gold"].get(span)
                if not idx:
                    continue
                v = sig(r)[key]
                out.append(share(v, idx, user_region(r)))
            return f"{np.nanmean(out):.2f}" if out else "–"
        L.append(f"| {c} | {len(xs)} | {m('direct supply, all layers', 'ANS')} | {m('direct supply, all layers', 'P')} | "
                 f"{m('two-hop supply', 'ANS')} | {m('two-hop supply', 'P')} |")

    # ---- mediation
    med_o = [r for r in over if r.get("mediation")]
    med_r = [r for r in right if r.get("mediation")]
    L += ["\n## 4. Where must the partner be blocked? (gold partner span)\n",
          f"Overshadowed n = {len(med_o)}, right drafts n = {len(med_r)}. *fixed* = correct after the block; "
          "*broken* = a right answer made wrong.\n",
          "| block | fixed (overshadowed) | broken (right drafts) |", "|---|---|---|"]
    rows = [("answer position only, all layers", "ans"), ("suffix after the '?', all layers", "sfx"),
            ("every later position, from layer 0", "all"), ("every later position, from layer 16", "all_L16"),
            ("every later position, from layer 32", "all_L32")]
    for title, k in rows:
        fx = sum(ok(r["mediation"][k], r) for r in med_o)
        br = sum(not ok(r["mediation"][k], r) for r in med_r)
        L.append(f"| {title} | {fx}/{len(med_o)} ({fx / max(1, len(med_o)):.0%}) | {br}/{len(med_r)} |")
    fx = sum(ok(r["E3L0"], r) for r in med_o if r.get("E3L0"))
    L.append(f"| reference: filler knockout (earlier run) | {fx}/{len(med_o)} ({fx / max(1, len(med_o)):.0%}) | – |")
    # ---- fully internal pipeline (no gold spans in the method)
    L += ["\n## 5. Fully internal Stage 1 (gold spans used only to score it)\n",
          "Spans: a token joins the previous one if its early predecessor-read share is ≥ 0.12 or the model "
          "predicted it with p ≥ 0.5 (thresholds set from shard 0's name-internal vs boundary distributions). "
          "R̂ = span of the token the '?' reads most (layers 0-15). P̂ = span of the top two-hop answer supplier "
          "outside R̂. Copy = a P̂ token (≥ 4 characters) is the answer's first token. "
          "Flag = two-hop share(P̂) > share(R̂) and not a copy.\n",
          "| group | n | R̂ overlaps gold subject | P̂ overlaps gold partner | P̂ overlaps stated answer | copy | flagged |",
          "|---|---|---|---|---|---|---|"]
    def internal(r):
        reg = user_region(r)
        if not reg or not r["bind_q"]:
            return None
        span_of, cur = {}, [reg[0]]
        for t in reg[1:]:
            pn = r["p_next"][t] or 0.0
            if t == cur[-1] + 1 and (r["pred"][t] >= 0.12 or pn >= 0.5):
                cur.append(t)
            else:
                for j in cur:
                    span_of[j] = tuple(cur)
                cur = [t]
        for j in cur:
            span_of[j] = tuple(cur)
        bq = np.array(r["bind_q"])[0:4].sum(0)
        Rh = span_of[max(reg, key=lambda i: bq[i])]
        s2 = np.array(r["s2"])
        cand = [i for i in reg if i not in Rh]
        if not cand:
            return None
        Ph = span_of[max(cand, key=lambda i: s2[i])]
        ts = r["t_star"].strip().lower()
        copy = len(ts) >= 4 and any(r["tokens"][i].strip().lower() == ts for i in Ph)
        score = share(s2, list(Ph), reg) - share(s2, list(Rh), reg)
        return {"R": Rh, "P": Ph, "copy": copy, "score": score, "flag": score > 0 and not copy}
    groups = [("overshadowed + enriched", over), ("right drafts", right),
              ("coincidence", [r for r in prov if r["group"] == "coincidence"])] + \
             [(f"context {c}", [r for r in ground if r["group"] == c]) for c in ("A", "B", "D", "E")]
    sc = {}
    for gname, rows in groups:
        res = [(r, internal(r)) for r in rows]
        res = [(r, x) for r, x in res if x]
        if not res:
            continue
        ov = lambda key, span: np.mean([bool(set(x[key]) & set(r["gold"].get(span, []))) for r, x in res])
        L.append(f"| {gname} | {len(res)} | {ov('R', 'R'):.0%} | {ov('P', 'P'):.0%} | "
                 f"{ov('P', 'ANS') if any(r['gold'].get('ANS') for r, _ in res) else float('nan'):.0%} | "
                 f"{np.mean([x['copy'] for _, x in res]):.0%} | {sum(x['flag'] for _, x in res)}/{len(res)} |")
        sc[gname] = [x["score"] if not x["copy"] else -1.0 for _, x in res]
    if "overshadowed + enriched" in sc and "right drafts" in sc:
        L.append(f"\nAUROC of the internal score (copies set to −1), overshadowed vs right drafts: "
                 f"{auroc(sc['overshadowed + enriched'], sc['right drafts']):.2f}.")

    # ---- operating point: threshold set on dev (<= 2% of right drafts flagged), reported on test
    import hashlib

    def tid(r):
        q = r["qid"]
        return q.split("|")[0].split(":")[-1] if q.startswith("pair:") else q.split(":")[-1]
    split = lambda r: "dev" if int(hashlib.md5(tid(r).encode()).hexdigest()[:8], 16) % 2 == 0 else "test"
    L += ["\n## 6. Operating point (threshold chosen on dev so ≤ 2% of right drafts are flagged; reported on test)\n",
          "| detector | threshold | test: overshadowed flagged | test: right flagged | context B flagged | context E flagged | test AUROC |",
          "|---|---|---|---|---|---|---|"]
    def score_fn(kind):
        def f(r):
            x = internal(r)
            if not x or x["copy"]:
                return -9.0
            reg = user_region(r)
            v = np.array(r["s2"]) if kind == "two-hop" else np.array(r["s_bins"])[8:16].sum(0)
            return share(v, list(x["P"]), reg) - share(v, list(x["R"]), reg)
        return f
    for kind in ("two-hop", "late direct (layers 32-63)"):
        f = score_fn(kind)
        S = {id(r): f(r) for r in over + right + ground}
        dev_r = sorted([S[id(r)] for r in right if split(r) == "dev"])
        if not dev_r:
            continue
        thr = float(np.quantile(dev_r, 0.98)) if len(dev_r) > 1 else dev_r[0]
        to = [r for r in over if split(r) == "test"]
        tr_ = [r for r in right if split(r) == "test"]
        cb = [r for r in ground if r["group"] == "B"]
        ce = [r for r in ground if r["group"] == "E"]
        fl = lambda rows: f"{sum(S[id(r)] > thr for r in rows)}/{len(rows)}" if rows else "–"
        L.append(f"| {kind} | {thr:+.3f} | {fl(to)} | {fl(tr_)} | {fl(cb)} | {fl(ce)} | "
                 f"{auroc([S[id(r)] for r in to], [S[id(r)] for r in tr_]):.2f} |")
    L.append(f"\nMean seconds per prompt: {np.mean([r['seconds'] for r in rs]):.1f} "
             f"(with mediation: {np.mean([r['seconds'] for r in rs if r.get('mediation')] or [0]):.1f}).")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print(f"[analyze] wrote {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True); ap.add_argument("--out", required=True)
    analyze(ap.parse_args())
