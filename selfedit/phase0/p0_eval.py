"""
Shared evaluation for the follow-up experiments (voting, verifier, sharp testbed).

Every method maps an item to a final answer. Outcomes:
  wrong-draft items  -> fixed  if the final answer is correct
  right-draft items  -> broken if the final answer is wrong
  net per 100 queries = 100 * (pi * fix_rate - (1 - pi) * harm_rate)
with pi the natural prevalence of wrong drafts in that population.

Hyper-parameters (switching margins) are tuned on a DEV split and reported on
a TEST split. The split is by target subject so that the same target never
appears on both sides (matched paired items share a target).
"""
import hashlib
import re

import numpy as np

from common import is_non_answer, read_jsonl

HALLUC = {"induced": True, "natural_wrong": True, "paired_correct": False, "natural_correct": False}
POPULATIONS = {"paired": ("induced", "paired_correct"), "natural": ("natural_wrong", "natural_correct")}


def target_id(qid):
    """pair:{R}|{P}|{T} -> R ; R_solo:{R} -> R"""
    m = re.match(r"pair:(\d+)\|", qid)
    if m:
        return m.group(1)
    return qid.split(":", 1)[-1]


def split_of(qid):
    h = int(hashlib.md5(target_id(qid).encode()).hexdigest()[:8], 16)
    return "dev" if h % 2 == 0 else "test"


def prevalence(pairs_path, stage1_path, partner_only=False):
    pairs = read_jsonl(pairs_path)
    if partner_only:
        pp = float(np.mean([bool(p.get("is_partner_answer")) and not p["correct"] for p in pairs]))
    else:
        pp = float(np.mean([(not p["correct"]) and not is_non_answer(p["answer"]) for p in pairs]))
    solo = [r for r in read_jsonl(stage1_path) if r["kind"] == "R_solo"]
    pn = float(np.mean([(not r["correct"]) and not is_non_answer(r["answer"]) for r in solo]))
    return {"paired": pp, "natural": pn}


def rates(items, chosen_correct):
    """items: records with 'group'; chosen_correct: parallel bools (final answer correct)"""
    hal = [c for r, c in zip(items, chosen_correct) if HALLUC[r["group"]]]
    cor = [c for r, c in zip(items, chosen_correct) if not HALLUC[r["group"]]]
    fix = float(np.mean(hal)) if hal else float("nan")
    harm = float(np.mean([not c for c in cor])) if cor else float("nan")
    return fix, harm, len(hal), len(cor)


def net(fix, harm, pi):
    return 100 * (pi * fix - (1 - pi) * harm)


def boot_net(items, chosen_correct, pi, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    hal = np.array([c for r, c in zip(items, chosen_correct) if HALLUC[r["group"]]], float)
    cor = np.array([c for r, c in zip(items, chosen_correct) if not HALLUC[r["group"]]], float)
    if not len(hal) or not len(cor):
        return (float("nan"), float("nan"))
    out = [net(rng.choice(hal, len(hal)).mean(), 1 - rng.choice(cor, len(cor)).mean(), pi) for _ in range(n)]
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def tune_and_test(items, method, grid, pi):
    """method(rec, g) -> bool (final answer correct). Pick g on dev by net, report on test."""
    dev = [r for r in items if r["_split"] == "dev"]
    test = [r for r in items if r["_split"] == "test"]
    best = None
    for g in grid:
        f, h, _, _ = rates(dev, [method(r, g) for r in dev])
        n_ = net(f, h, pi)
        if best is None or n_ > best[0] + 1e-12:
            best = (n_, g)
    g = best[1]
    cc = [method(r, g) for r in test]
    f, h, nh, nc = rates(test, cc)
    return {"g": g, "dev_net": best[0], "fix": f, "harm": h, "n_wrong": nh, "n_right": nc,
            "net": net(f, h, pi), "ci": boot_net(test, cc, pi)}


def table(rows, title, pi):
    L = [f"**{title}** (π = {pi:.1%}; margin tuned on dev, reported on test)\n",
         "| method | dev-chosen margin | fix rate (wrong→right) | harm rate (right→wrong) | net per 100 | 95% CI |",
         "|---|---|---|---|---|---|"]
    for name, r in rows:
        L.append(f"| {name} | {r['g']} | {r['fix']:.0%} of {r['n_wrong']} | {r['harm']:.0%} of {r['n_right']} | "
                 f"{r['net']:+.2f} | {r['ci'][0]:+.2f} to {r['ci'][1]:+.2f} |")
    return "\n".join(L) + "\n"
