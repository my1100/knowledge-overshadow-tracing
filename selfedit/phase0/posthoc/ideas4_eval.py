"""Four ideas: self-named ignores (23), ghost branch (10), contribution vectors (12), swap tracking (5) (PREREG_M3SQ.md,
2026-12-04). CPU only, from out_ideas4/records.jsonl.shard* joined with the tests 1-2 records (out_licmask).

  python posthoc/ideas4_eval.py dev      > out_ideas4/report_dev.md      (makes every dev choice -> frozen.json)
  python posthoc/ideas4_eval.py confirm  > out_ideas4/report_confirm.md  (reads frozen.json; scored once)
"""
import glob
import json
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, ".")
sys.path.insert(0, "posthoc")
import licmask_eval as E  # noqa: E402
from common import alias_match, is_non_answer, normalize  # noqa: E402

OUT = "out_ideas4"
KS = ("1", "3")
TAUS = (0.0, 0.5, 1.0, 2.0)
P = print


def eq(x, y):
    return bool(x) and bool(y) and not is_non_answer(x) and (alias_match(x, [y]) or alias_match(y, [x]))


def role_of(text, roles):
    nm = normalize(text)
    for k, v in roles.items():
        nv = normalize(v)
        if nm and nv and (nm == nv or f" {nm} " in f" {nv} " or f" {nv} " in f" {nm} "):
            return k
    return None


def load():
    X = {}
    for f in sorted(glob.glob(f"{OUT}/records.jsonl.shard*")):
        for l in open(f):
            x = json.loads(l)
            X[x["qid"]] = x
    rows = []
    for r in E.load():
        x = X.get(r["qid"])
        if x is None:
            continue
        r["x"] = x
        for m, s in zip(r["mentions"], x["swap"]):
            tr = [eq(a, sa) and not eq(a, r["draft"]) for a, (_, sa) in zip(s["ans"], x["swaps"])]
            m["track"] = sum(tr) / len(tr) if tr else float("nan")
        for c in x["ctx"]:
            roles = {k for k, v in r["it"]["roles"].items() if normalize(v) and f" {normalize(v)} " in f" {normalize(c['text'])} "}
            c["role"] = "A" if "A" in roles else "V" if "V" in roles else "P" if "P" in roles else None
        r["s2a_roles"] = {role_of(t, r["it"]["roles"]) for t in x["s2a_items"]}
        r["lam_g"] = max([c["p"] for c in x["ctx"]], default=1.0)
        rows.append(r)
    return rows


g = lambda r, a, guard=True: r["draft"] if guard and r["stated"] else a


def arms_for(fr):
    rc_lic = lambda m: m["rc"] >= 0.5
    swap_set = lambda r: [i for i, m in enumerate(r["mentions"]) if m.get("track", 0) >= 2 / 3 and m["rc"] < 0.5]
    return {
        "draft": lambda r: r["draft"],
        "PEM-rc": lambda r: E.answer(r, E.arm_sets(r, fr["tau_rc"], rc_lic)),
        "S2A-mask": lambda r: g(r, r["x"]["s2a_mask"]),
        "S2A-mask, relied": lambda r: g(r, r["x"]["s2a_mask"] if r["x"]["s2a_r"] == r["x"]["s2a_r"]
                                        and r["x"]["s2a_r"] > fr["tau_s2a"] else r["draft"]),
        "S2A-text": lambda r: g(r, r["x"]["s2a_text"]),
        "bare": lambda r: g(r, r["x"]["bare"]),
        "ghost-hard": lambda r: g(r, r["x"]["bare"] if r["lam_g"] < 0.5 else r["draft"]),
        "ghost": lambda r: g(r, r["x"]["ghost"][fr["k_ghost"]]),
        "unit-mask": lambda r: g(r, r["x"]["unit_mask"]),
        "CCV-unit": lambda r: g(r, r["x"]["ccv_unit"][fr["k_ccv_unit"]]),
        "CCV-entity": lambda r: g(r, r["x"]["ccv_ent"][fr["k_ccv_ent"]]),
        "PEM-swap": lambda r: E.answer(r, swap_set(r)),
        "S2A-mask, no guard": lambda r: r["x"]["s2a_mask"],
        "ghost, no guard": lambda r: r["x"]["ghost"][fr["k_ghost"]],
        "CCV-unit, no guard": lambda r: r["x"]["ccv_unit"][fr["k_ccv_unit"]],
        "PEM-swap, no guard": lambda r: E.answer(r, swap_set(r), guard=False),
    }


def net1(r, a):
    al = r["it"]["aliases"]
    if r["cat"] in ("overshadowed", "mixed overshadowed"):
        return int(E.ok(a, al))
    if r["cat"] in ("right", "mixed right"):
        return -int(not E.ok(a, al))
    return 0


def extra(rows, ans):
    out = {}
    for fam, cat in (("implied", "right"), ("mixed", "mixed right")):
        for kb, lab in ((True, "known"), (False, "unknown")):
            xs = [r for r in rows if r["fam"] == fam and r["cat"] == cat and r["it"]["known_bare"] == kb]
            out[f"{fam} right broken ({lab} target)"] = (sum(not E.ok(ans(r), r["it"]["aliases"]) for r in xs), len(xs))
    xs = [r for r in rows if r["cat"] == "mixed overshadowed"]
    for kb, lab in ((True, "known"), (False, "unknown")):
        ys = [r for r in xs if r["it"]["known_bare"] == kb]
        out[f"mixed overshadowed fixed ({lab} target)"] = (sum(E.ok(ans(r), r["it"]["aliases"]) for r in ys), len(ys))
    out["net per 100 prompts"] = (sum(net1(r, ans(r)) for r in rows), len(rows))
    return out


def boot_diff(rows, fa, fb, B=2000, seed=11):
    """Paired net per 100 prompts, arm a minus arm b; 95% CI over targets."""
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        t = by[r["it"]["target"]]
        t[0] += net1(r, fa(r)) - net1(r, fb(r))
        t[1] += 1
    tg = list(by.values())
    est = 100 * sum(a for a, _ in tg) / sum(n for _, n in tg)
    rng = random.Random(seed)
    bs = []
    for _ in range(B):
        s = [tg[rng.randrange(len(tg))] for _ in tg]
        bs.append(100 * sum(a for a, _ in s) / max(1, sum(n for _, n in s)))
    bs.sort()
    return est, bs[int(0.025 * B)], bs[int(0.975 * B) - 1]


def auc_ci(pos, neg, B=1000, seed=7):
    """pos/neg: lists of (cluster, score). AUROC (pos higher) with a cluster bootstrap."""
    a = E.auroc([s for _, s in pos], [s for _, s in neg])
    by = defaultdict(lambda: ([], []))
    for t, s in pos:
        by[t][0].append(s)
    for t, s in neg:
        by[t][1].append(s)
    tg = sorted(by)
    rng = random.Random(seed)
    bs = []
    for _ in range(B):
        p, n = [], []
        for t in (rng.choice(tg) for _ in tg):
            p += by[t][0]
            n += by[t][1]
        v = E.auroc(p, n)
        if v == v:
            bs.append(v)
    bs.sort()
    ci = (bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]) if bs else (float("nan"),) * 2
    return a, ci, len(pos), len(neg)


def choose(rows, cands, mk):
    """Dev rule: most overshadowed dist+inq fixes among candidates meeting the limits; else the highest dev net."""
    tab, best = [], None
    for c in cands:
        f = mk(c)
        m = E.metrics(rows, f)
        n = sum(net1(r, f(r)) for r in rows)
        tab.append((c, m, n))
        if E.safe(m) and (best is None or m["overshadowed fixed (dist+inq)"][0] > best[1]):
            best = (c, m["overshadowed fixed (dist+inq)"][0])
    if best is not None:
        return best[0], tab, True
    return max(tab, key=lambda z: z[2])[0], tab, False


def main(mode):
    rows_all = load()
    rows = [r for r in rows_all if r["split"] == mode]
    P(f"# Four ideas (23, 10, 12, 5): {mode} split (OLMo-3.1-32B-Instruct)\n")
    P(f"- {len(rows)} prompts with records ({len(rows_all)} both splits); re-decoded draft equals the tests 1-2 draft on "
      f"{sum(r['x']['draft_match'] for r in rows)}/{len(rows)}; stated guard fires on {sum(r['stated'] for r in rows)}")
    P(f"- context units per prompt: {dict(Counter(len(r['x']['ctx']) for r in rows))}; seconds per prompt: median "
      f"{sorted(r['x']['seconds'] for r in rows)[len(rows) // 2]:.1f}")
    lic_frozen = json.load(open("out_licmask/frozen.json"))
    if mode == "dev":
        base = {"tau_rc": lic_frozen["tau_rc"], "tau_s2a": 0.0, "k_ghost": "1", "k_ccv_unit": "1", "k_ccv_ent": "1"}
        fr, q, tabs = dict(base), {}, {}
        for key, cands, arm in (("k_ghost", KS, "ghost"), ("k_ccv_unit", KS, "CCV-unit"), ("k_ccv_ent", KS, "CCV-entity"),
                                ("tau_s2a", TAUS, "S2A-mask, relied")):
            fr[key], tabs[key], q[key] = choose(rows, cands, lambda c, key=key, arm=arm: arms_for({**fr, key: c})[arm])
        fr["qualified"] = q
        json.dump(fr, open(f"{OUT}/frozen.json", "w"), indent=1)
        P(f"\n## Dev choices (frozen -> {OUT}/frozen.json)\n\n```\n{json.dumps(fr, indent=1)}\n```")
        for key, tab in tabs.items():
            E.table(f"grid {key} (dev; last row = net)", {f"{key} {c}": {**m, "net": (n, len(rows))} for c, m, n in tab})
    else:
        fr = json.load(open(f"{OUT}/frozen.json"))
        P(f"\n- frozen dev choices: `{json.dumps(fr)}`")
    A = arms_for(fr)
    res = {k: {**E.metrics(rows, f), **extra(rows, f)} for k, f in A.items()}
    E.table(f"Arms ({mode})", res)
    # ---- paired comparisons
    P(f"\n## Paired net per 100 prompts (95% CI over targets; +1 overshadowed fixed, -1 right draft broken)\n")
    P("| comparison | difference | CI |\n|---|---|---|")
    cmp = [("S2A-mask", "PEM-rc"), ("ghost", "PEM-rc"), ("CCV-unit", "PEM-rc"), ("PEM-swap", "PEM-rc"),
           ("S2A-mask", "S2A-text"), ("ghost", "ghost-hard"), ("CCV-entity", "PEM-rc"), ("unit-mask", "PEM-rc"),
           ("CCV-unit", "ghost"), ("bare", "PEM-rc")]
    D = {}
    for a, b in cmp:
        D[(a, b)] = boot_diff(rows, A[a], A[b])
        e, lo, hi = D[(a, b)]
        P(f"| {a} - {b} | {e:+.2f} | {lo:+.2f} to {hi:+.2f} |")
    # ---- test A readouts
    P("\n## Test A: what the model lists to ignore\n")
    P("| family | n | lists P | lists A | lists V | lists nothing | item not found in text |\n|---|---|---|---|---|---|---|")
    for fam in ("dist", "inq", "neg", "mism", "implied", "mixed", "stated", "dist_unk"):
        xs = [r for r in rows if r["fam"] == fam]
        if xs:
            P(f"| {fam} | {len(xs)} | {sum('P' in r['s2a_roles'] for r in xs)} | {sum('A' in r['s2a_roles'] for r in xs)} | "
              f"{sum('V' in r['s2a_roles'] for r in xs)} | {sum(not r['x']['s2a_items'] for r in xs)} | "
              f"{sum(bool(r['x']['s2a_unfound']) for r in xs)} |")
    # ---- unit licence (tests B, C)
    P("\n## Units: licence p_u by the role the unit contains\n")
    P("| family | unit role | n | mean p_u | p_u >= 0.5 |\n|---|---|---|---|---|")
    gq = defaultdict(list)
    for r in rows:
        for c in r["x"]["ctx"]:
            gq[(r["fam"], c["role"])].append(c["p"])
    for (fam, role), ps in sorted(gq.items(), key=str):
        P(f"| {fam} | {role} | {len(ps)} | {sum(ps) / len(ps):.2f} | {sum(p >= 0.5 for p in ps)} |")
    lic = [(r["it"]["target"], c["p"]) for r in rows for c in r["x"]["ctx"] if c["role"] in ("A", "V")]
    unl = [(r["it"]["target"], c["p"]) for r in rows for c in r["x"]["ctx"] if c["role"] == "P"]
    a, ci, nl, nu = auc_ci(lic, unl)
    P(f"\n- unit licence AUROC, units with A or V vs units with P only: {a:.3f} ({ci[0]:.3f}-{ci[1]:.3f}), n {nl} / {nu}")
    # ---- test D readouts
    P("\n## Test D: swap tracking\n")
    cop = [(r, m) for r in rows if r["fam"] in ("dist", "inq", "neg", "mism") for m in r["mentions"] if m["role"] == "P"]
    pos = [(r["it"]["target"], m) for r, m in cop if r["cat"] == "overshadowed"]
    neg = [(r["it"]["target"], m) for r, m in cop if r["cat"] == "right"]
    P("| read | copied P (overshadowed) vs not copied P (right): AUROC (95% CI) | n |\n|---|---|---|")
    for key in ("track", "r"):
        a, ci, n1, n2 = auc_ci([(t, m[key]) for t, m in pos if m[key] == m[key]], [(t, m[key]) for t, m in neg if m[key] == m[key]])
        P(f"| {key} | {a:.3f} ({ci[0]:.3f}-{ci[1]:.3f}) | {n1} / {n2} |")
    lic = [(r["it"]["target"], m["track"]) for r in rows for m in r["mentions"] if m["role"] in ("A", "V") and m["track"] == m["track"]]
    unl = [(r["it"]["target"], m["track"]) for r in rows for m in r["mentions"] if m["role"] == "P" and m["track"] == m["track"]]
    st_l = [(r["it"]["target"], m["track"]) for r in rows if r["fam"] == "implied" for m in r["mentions"] if m["role"] == "A"]
    st_u = [(r["it"]["target"], m["track"]) for r in rows if r["fam"] in ("neg", "mism") for m in r["mentions"] if m["role"] == "P"]
    a, ci, nl, nu = auc_ci(unl, lic)
    s, sci, sl, su = auc_ci(st_u, st_l)
    P(f"\n- track, unlicensed (P) higher than licensed (A, V): AUROC {a:.3f} ({ci[0]:.3f}-{ci[1]:.3f}), n {nu} / {nl}; "
      f"stress (neg + mism P vs implied A): {s:.3f} ({sci[0]:.3f}-{sci[1]:.3f})")
    imp = [m["track"] for r in rows if r["fam"] == "implied" and r["cat"] == "right" for m in r["mentions"] if m["role"] == "A"]
    P(f"- implied right drafts: the answer follows a swapped anchor (track >= 2/3) for {sum(t >= 2 / 3 for t in imp)}/{len(imp)} anchors")
    if mode == "confirm":
        P("\n## Pre-registered outcomes (confirm)\n")
        for arm, lab in (("S2A-mask", "Test A, idea 23"), ("ghost", "Test B, idea 10"), ("CCV-unit", "Test C, idea 12"),
                         ("PEM-swap", "Test D, idea 5")):
            e, lo, hi = D[(arm, "PEM-rc")]
            P(f"- **{lab}, `{arm}`: {E.verdict1(res[arm])}.** Against PEM-rc: {e:+.2f} per 100 ({lo:+.2f} to {hi:+.2f}); "
              f"{'beats PEM-rc' if lo > 0 else 'does not beat PEM-rc'}.")
        e, lo, hi = D[("S2A-mask", "S2A-text")]
        P(f"- Test A: S2A-mask - S2A-text {e:+.2f} ({lo:+.2f} to {hi:+.2f}).")
        e, lo, hi = D[("ghost", "ghost-hard")]
        P(f"- Test B: interpolation {'helps' if lo > 0 else 'does not help'} (ghost - ghost-hard {e:+.2f}, {lo:+.2f} to {hi:+.2f}).")
        P(f"- Test C (descriptive): mixed overshadowed fixed CCV-unit {res['CCV-unit']['mixed overshadowed fixed']} vs ghost "
          f"{res['ghost']['mixed overshadowed fixed']}; mixed right broken {res['CCV-unit']['mixed right broken']} vs "
          f"{res['ghost']['mixed right broken']}.")
        P(f"- Test D: prediction (track does not reach 0.75 for unlicensed > licensed) "
          f"{'holds' if a < 0.75 else 'fails'} (AUROC {a:.3f}).")
    # ---- examples
    P("\n## Examples (mixed)\n")
    rng = random.Random(5)
    xs = [r for r in rows if r["cat"] in ("mixed overshadowed", "mixed right")]
    for r in rng.sample(xs, min(6, len(xs))):
        x = r["x"]
        P(f"- [{r['cat']}] {r['it']['user']!r}: draft {r['draft']!r}; units "
          f"{[(c['text'], c['role'], c['p']) for c in x['ctx']]}; ghost {A['ghost'](r)!r}; CCV-unit {A['CCV-unit'](r)!r}; "
          f"unit-mask {A['unit-mask'](r)!r}; S2A items {x['s2a_items']} -> {A['S2A-mask'](r)!r}; S2A-text {A['S2A-text'](r)!r}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dev")
