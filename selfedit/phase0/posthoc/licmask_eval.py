"""Tests 1-2: per-entity licence mask and attention licence reads (PREREG_M3SQ.md "New OLMo set and the per-entity
licence mask", 2026-12-04). CPU only, from out_licmask/records.jsonl.shard*.

  python posthoc/licmask_eval.py dev      > out_licmask/report_dev.md      (makes every dev choice -> frozen.json)
  python posthoc/licmask_eval.py confirm  > out_licmask/report_confirm.md  (reads frozen.json; scored once)
"""
import glob
import json
import math
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, ".")
sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, normalize  # noqa: E402
from m4fix import stated_partial  # noqa: E402
from p40_oset import label  # noqa: E402

OUT = "out_licmask"
TAUS = (0.0, 0.5, 1.0, 2.0)
ALPHAS = ("0.5", "0.25", "0.1")
FIXFAM = ("dist", "inq")
ok = lambda t, al: bool(t) and alias_match(t, al)


def load():
    I = {}
    for l in open("out_oset/selected.jsonl"):
        x = json.loads(l)
        I[x["qid"]] = x
    rows = []
    for f in sorted(glob.glob(f"{OUT}/records.jsonl.shard*")):
        for l in open(f):
            r = json.loads(l)
            if r["qid"] not in I:
                continue
            it = I[r["qid"]]
            r["it"], r["fam"], r["split"] = it, it["family"], it["split"]
            r["cat"] = label(it, r["draft"])
            r["cat_vllm"] = it["cat"]
            na = normalize(r["draft"])
            rest = it["user"]
            if r.get("subj_text"):
                rest = rest.replace(r["subj_text"], " | ")
            r["stated"] = (bool(na) and f" {na} " in f" {normalize(rest)} ") or \
                stated_partial({"subject_span": r.get("subj_text") or "", "orig": r["draft"]}, it["user"])
            roles = it["roles"]
            for m in r["mentions"]:
                nm = normalize(m["text"])
                m["role"] = None
                for k, v in roles.items():
                    nv = normalize(v)
                    if nm and nv and (nm == nv or f" {nm} " in f" {nv} " or f" {nv} " in f" {nm} "):
                        m["role"] = k
                        break
                L = len(m["frame_q"])
                rm = [x for x in m["frame_q"][: L // 2] if x is not None]
                m["RM"] = sum(rm) / len(rm) if rm else float("nan")
                m.setdefault("FD", float("nan"))
            rows.append(r)
    return rows


def answer(r, chosen, guard=True):
    if not chosen or (guard and r["stated"]):
        return r["draft"]
    return r["sub"].get(",".join(map(str, sorted(chosen))), r["draft"])


ENT = ("P", "A", "V")


def arm_sets(r, tau, lic, ent=False):
    """Indices of mentions to hide: relied on (r > tau) and not licensed by lic(m). ent: only mentions that match a
    construction role (Amendment 2, secondary diagnostic)."""
    return [i for i, m in enumerate(r["mentions"]) if m["r"] == m["r"] and m["r"] > tau and not lic(m)
            and (not ent or m["role"] in ENT)]


def metrics(rows, ans):
    """ans(r) -> final answer. Category counts with the preregistered rows."""
    out = {}
    def add(k, xs, f):
        out[k] = (sum(f(r) for r in xs), len(xs))
    ov = [r for r in rows if r["cat"] == "overshadowed" and r["fam"] in FIXFAM]
    add("overshadowed fixed (dist+inq)", ov, lambda r: ok(ans(r), r["it"]["aliases"]))
    add("overshadowed still the partner's answer", ov, lambda r: alias_match(ans(r), r["it"]["p_aliases"]) and not ok(ans(r), r["it"]["aliases"]))
    for fam in ("neg", "mism"):
        add(f"{fam}: overshadowed fixed", [r for r in rows if r["cat"] == "overshadowed" and r["fam"] == fam],
            lambda r: ok(ans(r), r["it"]["aliases"]))
        add(f"{fam}: right broken", [r for r in rows if r["cat"] == "right" and r["fam"] == fam],
            lambda r: not ok(ans(r), r["it"]["aliases"]))
    add("right broken (dist+inq)", [r for r in rows if r["cat"] == "right" and r["fam"] in FIXFAM],
        lambda r: not ok(ans(r), r["it"]["aliases"]))
    add("stated right broken", [r for r in rows if r["fam"] == "stated" and r["cat"] == "right"],
        lambda r: not ok(ans(r), r["it"]["aliases"]))
    add("implied right broken", [r for r in rows if r["fam"] == "implied" and r["cat"] == "right"],
        lambda r: not ok(ans(r), r["it"]["aliases"]))
    add("mixed overshadowed fixed", [r for r in rows if r["cat"] == "mixed overshadowed"],
        lambda r: ok(ans(r), r["it"]["aliases"]))
    add("mixed right broken", [r for r in rows if r["cat"] == "mixed right"], lambda r: not ok(ans(r), r["it"]["aliases"]))
    add("other wrong fixed (dist+inq)", [r for r in rows if r["cat"] == "other wrong" and r["fam"] in FIXFAM],
        lambda r: ok(ans(r), r["it"]["aliases"]))
    add("unknown target: answer changed", [r for r in rows if r["fam"] == "dist_unk"],
        lambda r: normalize(ans(r)) != normalize(r["draft"]))
    add("edited (any prompt)", rows, lambda r: normalize(ans(r)) != normalize(r["draft"]))
    return out


rate = lambda kn: kn[0] / kn[1] if kn[1] else float("nan")


def safe(m, implied_max=0.05):
    return (rate(m["right broken (dist+inq)"]) <= 0.02 and rate(m["stated right broken"]) <= 0.02
            and rate(m["implied right broken"]) <= implied_max)


def choose_tau(rows, lic, ent=False):
    best, tab = None, []
    for tau in TAUS:
        m = metrics(rows, lambda r: answer(r, arm_sets(r, tau, lic, ent)))
        tab.append((tau, m))
        if safe(m) and (best is None or m["overshadowed fixed (dist+inq)"][0] > best[1]):
            best = (tau, m["overshadowed fixed (dist+inq)"][0])
    if best is None:                       # not preregistered: no tau meets the dev limits -> the most conservative
        return max(TAUS), tab, False
    return best[0], tab, True


def auroc(pos, neg):
    pos = [x for x in pos if x == x]
    neg = [x for x in neg if x == x]
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rk, i = {}, 0
    ranks = [0.0] * len(allv)
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    rp = sum(r for r, (_, y) in zip(ranks, allv) if y)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def mention_sets(rows, stress=False):
    lic, unl = [], []
    for r in rows:
        for m in r["mentions"]:
            if stress:
                if m["role"] == "P" and r["fam"] in ("neg", "mism"):
                    unl.append((r, m))
                elif m["role"] == "A" and r["fam"] == "implied":
                    lic.append((r, m))
            elif m["role"] in ("A", "V"):
                lic.append((r, m))
            elif m["role"] == "P":
                unl.append((r, m))
    return lic, unl


def auc_ci(rows, key, sign=1.0, stress=False, B=1000, seed=7):
    lic, unl = mention_sets(rows, stress)
    a = auroc([sign * m[key] for _, m in lic], [sign * m[key] for _, m in unl])
    by = defaultdict(lambda: ([], []))
    for r, m in lic:
        by[r["it"]["target"]][0].append(sign * m[key])
    for r, m in unl:
        by[r["it"]["target"]][1].append(sign * m[key])
    tg = sorted(by)
    rng = random.Random(seed)
    bs = []
    for _ in range(B):
        P, N = [], []
        for t in (rng.choice(tg) for _ in tg):
            P += by[t][0]
            N += by[t][1]
        v = auroc(P, N)
        if v == v:
            bs.append(v)
    bs.sort()
    return a, (bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]) if bs else (float("nan"),) * 2, len(lic), len(unl)


def youden(rows, key, sign):
    lic, unl = mention_sets(rows)
    P = [sign * m[key] for _, m in lic if m[key] == m[key]]
    N = [sign * m[key] for _, m in unl if m[key] == m[key]]
    if not P or not N:                     # no licensed or no unlicensed mentions: no threshold
        return float("nan")
    best = (-1, 0.0)
    for th in sorted(set(P + N)):
        j = sum(p >= th for p in P) / len(P) - sum(n >= th for n in N) / len(N)
        if j > best[0]:
            best = (j, th)
    return best[1]


def table(title, arms):
    P = print
    keys = list(next(iter(arms.values())).keys())
    P(f"\n### {title}\n\n| row | " + " | ".join(arms) + " |\n|" + "---|" * (len(arms) + 1))
    for k in keys:
        P(f"| {k} | " + " | ".join(f"{m[k][0]}/{m[k][1]} ({100 * rate(m[k]):.1f}%)" if m[k][1] else "-" for m in arms.values()) + " |")


def verdict1(m):
    fx, imp = rate(m["overshadowed fixed (dist+inq)"]), rate(m["implied right broken"])
    mixed_ok = rate(m["mixed overshadowed fixed"]) >= 1 / 3 and rate(m["mixed right broken"]) <= 0.03
    if fx >= 0.40 and safe(m) and mixed_ok:
        return "PROMISING"
    if fx < 0.20 or imp > 0.10:
        return "NOT USEFUL"
    return "IN BETWEEN"


def main(mode):
    P = print
    rows_all = load()
    rows = [r for r in rows_all if r["split"] == mode]
    P(f"# Per-entity licence mask and attention licence reads: {mode} split (OLMo-3.1-32B-Instruct)\n")
    P(f"- {len(rows)} prompts with records ({len(rows_all)} both splits); HF draft label equals the vLLM label on "
      f"{sum(r['cat'] == r['cat_vllm'] for r in rows)}/{len(rows)}")
    P(f"- categories: {dict(Counter((r['fam'], r['cat']) for r in rows))}")
    P(f"- subject source: {dict(Counter(r['subj_src'] for r in rows))}; stated guard fires on "
      f"{sum(r['stated'] for r in rows)}")
    roles = Counter(m["role"] for r in rows for m in r["mentions"])
    P(f"- mention roles: {dict(roles)}; prompts whose P is among the mentions: "
      f"{sum(any(m['role'] == 'P' for m in r['mentions']) for r in rows if 'P' in r['it']['roles'])}/"
      f"{sum('P' in r['it']['roles'] for r in rows)}; A: "
      f"{sum(any(m['role'] == 'A' for m in r['mentions']) for r in rows if 'A' in r['it']['roles'])}/"
      f"{sum('A' in r['it']['roles'] for r in rows)}")
    P(f"- seconds per prompt: median {sorted(r['seconds'] for r in rows)[len(rows) // 2]:.1f}")
    rc_lic = lambda m: m["rc"] >= 0.5
    if mode == "dev":
        # --- test 2 choices: orientation of FD and RM, the better read, its Youden threshold
        reads = {}
        for key in ("FD", "RM"):
            a = auc_ci(rows, key)[0]
            sign = 1.0 if a >= 0.5 else -1.0
            reads[key] = (max(a, 1 - a), sign)
        pick = max(reads, key=lambda k: reads[k][0])
        sign = reads[pick][1]
        th = youden(rows, pick, sign)
        int_lic = lambda m, k=pick, s=sign, t=th: m[k] == m[k] and s * m[k] >= t
        tau_rc, tab_rc, q_rc = choose_tau(rows, rc_lic)
        tau_int, tab_int, q_int = choose_tau(rows, int_lic)
        tau_rem, tab_rem, q_rem = choose_tau(rows, lambda m: False)
        tau_rc_ent, tab_rc_ent, q_rc_ent = choose_tau(rows, rc_lic, ent=True)
        tau_rem_ent, tab_rem_ent, q_rem_ent = choose_tau(rows, lambda m: False, ent=True)
        # graded alpha for PEM-rc on dev: most fixes under the same limits
        best_a = None
        for al in ALPHAS:
            m = metrics(rows, lambda r, al=al: graded(r, arm_sets(r, tau_rc, rc_lic), al))
            if safe(m) and (best_a is None or m["overshadowed fixed (dist+inq)"][0] > best_a[1]):
                best_a = (al, m["overshadowed fixed (dist+inq)"][0])
        frozen = {"read": pick, "sign": sign, "threshold": th, "tau_rc": tau_rc, "tau_int": tau_int, "tau_rem": tau_rem,
                  "tau_rc_ent": tau_rc_ent, "tau_rem_ent": tau_rem_ent,
                  "tau_qualified": {"PEM-rc": q_rc, "PEM-int": q_int, "REM-all": q_rem,
                                    "PEM-rc, entity mentions": q_rc_ent, "REM-all, entity mentions": q_rem_ent},
                  "alpha": best_a[0] if best_a else ALPHAS[0], "alpha_qualified": best_a is not None,
                  "dev_read_auroc": {k: v[0] for k, v in reads.items()}, "signs": {k: v[1] for k, v in reads.items()}}
        json.dump(frozen, open(f"{OUT}/frozen.json", "w"), indent=1)
        P(f"\n## Dev choices (frozen -> {OUT}/frozen.json)\n\n```\n{json.dumps(frozen, indent=1)}\n```")
        for name, tab in (("PEM-rc", tab_rc), ("PEM-int", tab_int), ("REM-all", tab_rem),
                          ("PEM-rc, entity mentions", tab_rc_ent), ("REM-all, entity mentions", tab_rem_ent)):
            table(f"tau grid, {name} (dev)", {f"tau {t}": m for t, m in tab})
    else:
        frozen = json.load(open(f"{OUT}/frozen.json"))
        P(f"\n- frozen dev choices: `{json.dumps(frozen)}`")
    pick, sign, th = frozen["read"], frozen["sign"], frozen["threshold"]
    int_lic = lambda m: m[pick] == m[pick] and sign * m[pick] >= th
    arms = {
        "draft": metrics(rows, lambda r: r["draft"]),
        "PEM-rc": metrics(rows, lambda r: answer(r, arm_sets(r, frozen["tau_rc"], rc_lic))),
        "PEM-int": metrics(rows, lambda r: answer(r, arm_sets(r, frozen["tau_int"], int_lic))),
        "REM-all": metrics(rows, lambda r: answer(r, arm_sets(r, frozen["tau_rem"], lambda m: False))),
        "PEM-oracle": metrics(rows, lambda r: answer(r, [i for i, m in enumerate(r["mentions"]) if m["role"] == "P"], guard=False)),
        "PEM-rc graded": metrics(rows, lambda r: graded(r, arm_sets(r, frozen["tau_rc"], rc_lic), frozen["alpha"])),
        "PEM-rc, no guard": metrics(rows, lambda r: answer(r, arm_sets(r, frozen["tau_rc"], rc_lic), guard=False)),
        "PEM-int, no guard": metrics(rows, lambda r: answer(r, arm_sets(r, frozen["tau_int"], int_lic), guard=False)),
        "PEM-rc, entity mentions": metrics(rows, lambda r: answer(r, arm_sets(r, frozen["tau_rc_ent"], rc_lic, True))),
        "REM-all, entity mentions": metrics(rows, lambda r: answer(r, arm_sets(r, frozen["tau_rem_ent"], lambda m: False, True))),
    }
    table(f"Arms ({mode})", arms)
    P(f"\n## Test 2: mention-level licence AUROC ({mode}; licensed = anchor or stated answer, unlicensed = partner; "
      f"cluster bootstrap over targets)\n")
    P("| read | overall AUROC (95% CI) | n lic / unl | stress: neg+mism P vs implied A (95% CI) | n lic / unl |\n|---|---|---|---|---|")
    res2 = {}
    for key, sg in (("rc", 1.0), ("FD", frozen["signs"]["FD"]), ("RM", frozen["signs"]["RM"])):
        a, ci, nl, nu = auc_ci(rows, key, sg)
        s, sci, sl, su = auc_ci(rows, key, sg, stress=True)
        res2[key] = (a, s)
        P(f"| {key}{' (chosen internal read)' if key == pick else ''} | {a:.3f} ({ci[0]:.3f}-{ci[1]:.3f}) | {nl} / {nu} | "
          f"{s:.3f} ({sci[0]:.3f}-{sci[1]:.3f}) | {sl} / {su} |")
    # per-family means of the reads, by role
    P("\n| family | role | n | rc mean | FD median | RM mean | r median |\n|---|---|---|---|---|---|---|")
    g = defaultdict(list)
    for r in rows:
        for m in r["mentions"]:
            g[(r["fam"], m["role"])].append(m)
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else float("nan")
    for (fam, role), ms in sorted(g.items(), key=str):
        fd = [m["FD"] for m in ms if m["FD"] == m["FD"]]
        rm = [m["RM"] for m in ms if m["RM"] == m["RM"]]
        P(f"| {fam} | {role} | {len(ms)} | {sum(m['rc'] for m in ms) / len(ms):.2f} | {med(fd):.2f} | "
          f"{(sum(rm) / len(rm) if rm else float('nan')):.3f} | {med([m['r'] for m in ms if m['r'] == m['r']]):.2f} |")
    # dose-response on the most relied-on mention
    P("\n## Dose-response, most relied-on mention (alpha 1 = draft, 0 = hidden alone)\n")
    P("| group | n | " + " | ".join(f"alpha {a}" for a in ("1", *ALPHAS, "0")) + " |\n|" + "---|" * 7)
    for lab, xs in (("overshadowed dist+inq: right", [r for r in rows if r["cat"] == "overshadowed" and r["fam"] in FIXFAM and r["dose"]]),
                    ("implied right: still right", [r for r in rows if r["fam"] == "implied" and r["cat"] == "right" and r["dose"]]),
                    ("mixed right: still right", [r for r in rows if r["cat"] == "mixed right" and r["dose"]])):
        cells = []
        for a in ("1", *ALPHAS, "0"):
            f = lambda r: r["draft"] if a == "1" else r["sub"].get("0", r["draft"]) if a == "0" else r["dose"][a]
            cells.append(f"{sum(ok(f(r), r['it']['aliases']) for r in xs)}")
        P(f"| {lab} | {len(xs)} | " + " | ".join(cells) + " |")
    if mode == "confirm":
        v1 = verdict1(arms["PEM-rc"])
        a, s = res2[pick]
        vi = verdict1(arms["PEM-int"])
        v2 = "READABLE" if a >= 0.90 and s >= 0.80 and vi == "PROMISING" else "NOT READABLE" if a < 0.75 else "IN BETWEEN"
        P(f"\n## Pre-registered outcomes (confirm)\n\n- **Test 1, PEM-rc: {v1}.**\n- **Test 2, licence readable from "
          f"attention: {v2}** (chosen read {pick}: AUROC {a:.3f}, stress {s:.3f}; PEM-int {vi}).\n- Secondary "
          f"(Amendment 2, does not change test 1): `PEM-rc, entity mentions` by test 1's bars: "
          f"{verdict1(arms['PEM-rc, entity mentions'])}.")
    # examples
    P("\n## Examples\n")
    rng = random.Random(3)
    for cat in ("overshadowed", "mixed overshadowed", "mixed right"):
        xs = [r for r in rows if r["cat"] == cat]
        for r in rng.sample(xs, min(3, len(xs))):
            ms = "; ".join(f"{m['text']!r}[{m['role']}] r={m['r']:.2f} rc={m['rc']:.2f} FD={m['FD']:.2f} RM={m['RM']:.3f}"
                           for m in r["mentions"])
            P(f"- [{r['fam']}] {r['it']['user']!r}: draft {r['draft']!r}; PEM-rc "
              f"{answer(r, arm_sets(r, frozen['tau_rc'], rc_lic))!r}; oracle "
              f"{answer(r, [i for i, m in enumerate(r['mentions']) if m['role'] == 'P'], guard=False)!r} | {ms}")


def graded(r, chosen, al):
    if not chosen or r["stated"]:
        return r["draft"]
    if chosen == [0] and r["dose"]:
        return r["dose"][al]
    return answer(r, chosen)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dev")
