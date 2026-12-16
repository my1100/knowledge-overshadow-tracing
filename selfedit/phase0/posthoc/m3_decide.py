"""Dev only: compare decision rules (Phase 1) and edits (Phase 2) on the p11_m3.py records.

Decision = for each candidate span (M2's two, optionally the joint removal) a conjunction of checks; the edit is the
passing candidate with the highest LLR. Building blocks (written before the run):
  changes      removing the span changes the top token (always required: otherwise nothing to edit)
  llr          LLR = log p(t*|subject removed) - log p(t*|span removed) > 0                        (M2)
  indep        M2:  log p(t*|subject removed) >= log p(t*)
               top: the draft token stays the top token when the subject is removed
  text         M2's two text checks: span is not a copy of the draft; draft not stated outside the subject
  accept       Phase 2 acceptance: the edited answer is at least as confident as the draft
               conf1: first-token probability;  confseq: mean token log-probability of the whole answer
  joint        also try both candidates removed together
dev  : fixed / broken per labelled group (flagged in brackets)
dev2 : natural pairs. known-target net per 100 (overshadowed + right), right broken, unknown-target edits.
       Halves A / B split by target: rules are compared on A, B is the check.
  python posthoc/m3_decide.py > posthoc/m3_decide.md
"""
import glob, hashlib, itertools, json, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, ".")
from common import alias_match, is_non_answer

h100 = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % 100


def load(pat):
    d = {}
    for f in sorted(glob.glob(pat)):
        for l in open(f):
            r = json.loads(l); d.setdefault(r["qid"], r)
    return list(d.values())


dev, dev2 = load("out_m3/dev.jsonl.shard*"), load("out_m3/dev2.jsonl.shard*")
ok = lambda t, r: bool(t) and alias_match(t, r["aliases"])
for r in dev:
    r["c0"] = ok(r["orig"], r); r["cat"] = {"enriched": "overshadowed"}.get(r["cond"], r["cond"])
for r in dev2:
    r["c0"] = ok(r["orig"], r)
    over = alias_match(r["orig"], r["p_aliases"]) and not r["c0"] and not is_non_answer(r["orig"])
    r["cat"] = "unknown target" if not r["known"] else "overshadowed" if over else "right" if r["c0"] else "other wrong"
    r["half"] = "A" if h100(str(r["target"])) < 50 else "B"

RULES = {}


def rule(name, llr=True, indep="M2", text=True, accept=None, joint=False):
    RULES[name] = dict(llr=llr, indep=indep, text=text, accept=accept, joint=joint)


rule("M2")
rule("M2 + joint", joint=True)
rule("indep = top token", indep="top")
rule("indep = top token + joint", indep="top", joint=True)
rule("no indep", indep=None)
rule("M2 + accept conf1", accept="conf1")
rule("M2 + accept confseq", accept="confseq")
rule("indep top + accept conf1", indep="top", accept="conf1")
rule("indep top + accept confseq", indep="top", accept="confseq")
rule("indep top + accept confseq + joint", indep="top", accept="confseq", joint=True)
rule("no indep + accept conf1", indep=None, accept="conf1")
rule("no indep + accept confseq", indep=None, accept="confseq")
rule("no indep + accept confseq + joint", indep=None, accept="confseq", joint=True)
rule("no indep, no llr + accept confseq", indep=None, llr=False, accept="confseq")
rule("no text: M2 checks", text=False)
rule("no text: indep top + accept confseq", indep="top", accept="confseq", text=False)
rule("no text: no indep + accept confseq", indep=None, accept="confseq", text=False)
rule("no text: no indep, no llr + accept confseq", indep=None, llr=False, accept="confseq", text=False)


def decide(r, c):
    """-> chosen trial or None"""
    if c["text"] and r["stated"]:
        return None
    if c["indep"] == "M2" and not r["indep"]:
        return None
    if c["indep"] == "top" and not r["R_keeps"]:
        return None
    best = None
    for x in r["trials"]:
        if x["name"] == "joint" and not c["joint"]:
            continue
        if not x["changes"] or (c["text"] and x["copy"]) or (c["llr"] and x["llr"] <= 0):
            continue
        if c["accept"] == "conf1" and x["p_rem"] < r["p_star"]:
            continue
        if c["accept"] == "confseq" and (x.get("lp_mean") is None or r["orig_lp_mean"] is None or x["lp_mean"] < r["orig_lp_mean"]):
            continue
        # single candidates before the joint one (smaller edit); then highest LLR
        k = (x["name"] != "joint", x["llr"])
        if best is None or k > best[0]:
            best = (k, x)
    return best[1] if best else None


def outcome(rows, c):
    o = Counter()
    for r in rows:
        x = decide(r, c)
        if x is None:
            continue
        o["flag"] += 1
        c1 = ok(x["answer"], r)
        o["fixed"] += c1 and not r["c0"]; o["broken"] += r["c0"] and not c1
    return o


rng = np.random.default_rng(0)


def net(rows, c, B=1000):
    d = np.array([(int(ok(x["answer"], r)) - int(r["c0"])) if (x := decide(r, c)) else 0 for r in rows], float)
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["target"]].append(i)
    ts = sorted(by)
    bs = [100 * d[np.concatenate([by[t] for t in rng.choice(ts, len(ts))])].mean() for _ in range(B)]
    return 100 * d.mean(), np.percentile(bs, [2.5, 97.5])


print(f"# M3 development: decision rules and edits (dev only)\n\ndev {len(dev)} prompts, dev2 {len(dev2)} prompts "
      f"({dict(Counter(r['cat'] for r in dev2))}; half A {sum(r['half'] == 'A' for r in dev2)}).\n")

# ---- regression: M2 rebuilt from these records vs the M2 dev run
old = {}
for f in sorted(glob.glob("out_icp_dev/results.jsonl.shard*")):
    for l in open(f):
        x = json.loads(l); old[x["qid"]] = x
same_flag = same_ans = n = 0
for r in dev:
    o = old.get(r["qid"])
    if not o:
        continue
    n += 1
    x = decide(r, RULES["M2"])
    same_flag += (x is not None) == o["flag"]; same_ans += (x["answer"] if x else r["orig"]) == o["M2"]
print(f"Regression: M2 rebuilt from these records agrees with the M2 dev run on the flag for {same_flag}/{n} prompts and on "
      f"the answer for {same_ans}/{n}.\n")

G = ("overshadowed", "right", "coincidence", "B", "E")
print("## dev (labelled groups): flagged / fixed / broken\n")
print("| rule | " + " | ".join(f"{g} ({sum(r['cat'] == g for r in dev)})" for g in G) + " |\n|---|" + "---|" * len(G))
for nm, c in RULES.items():
    cells = []
    for g in G:
        o = outcome([r for r in dev if r["cat"] == g], c)
        cells.append(f"{o['flag']} / {o['fixed']} / {o['broken']}")
    print(f"| {nm} | " + " | ".join(cells) + " |")

for half in ("A", "B", "A+B"):
    rows = [r for r in dev2 if half == "A+B" or r["half"] == half]
    kn = [r for r in rows if r["cat"] in ("overshadowed", "right")]
    nov = sum(r["cat"] == "overshadowed" for r in rows)
    print(f"\n## dev2 half {half}: known-target pairs n = {len(kn)} ({nov} overshadowed), unknown-target n = "
          f"{sum(r['cat'] == 'unknown target' for r in rows)}\n")
    print("| rule | net per 100 known-target (95% CI) | overshadowed flagged / fixed | right flagged / broken | "
          "other wrong flagged / fixed | unknown target edited / fixed / broken |\n|---|---|---|---|---|---|")
    for nm, c in RULES.items():
        m, ci = net(kn, c)
        o = {g: outcome([r for r in rows if r["cat"] == g], c) for g in ("overshadowed", "right", "other wrong", "unknown target")}
        print(f"| {nm} | {m:+.2f} ({ci[0]:+.2f} to {ci[1]:+.2f}) | {o['overshadowed']['flag']} / {o['overshadowed']['fixed']} | "
              f"{o['right']['flag']} / {o['right']['broken']} | {o['other wrong']['flag']} / {o['other wrong']['fixed']} | "
              f"{o['unknown target']['flag']} / {o['unknown target']['fixed']} / {o['unknown target']['broken']} |")

# ---- Phase 2: graded edit. Same first token as full removal = same edit outcome (first-token proxy).
print("\n## Phase 2: graded scaling of the span instead of removal (first-token proxy)\n")
print("'flips' = the top token is no longer the draft token; 'as removal' = the top token equals the one full removal gives.\n")
print("| span | n | α = 0.5 flips / as removal | α = 0.25 flips / as removal | α_att flips / as removal (median α_att) | removal flips |")
print("|---|---|---|---|---|---|")


def graded_row(label, xs):
    """xs: list of (record, trial) with trial['changes'] and 'graded'"""
    xs = [(r, x) for r, x in xs if x.get("graded")]
    if not xs:
        print(f"| {label} | 0 | – | – | – | – |"); return
    cells = []
    for i in range(3):
        fl = np.mean([x["graded"][i]["t"] != r["t_star"] for r, x in xs]); sm = np.mean([x["graded"][i]["t"] == x["t_rem"] for r, x in xs])
        cells.append(f"{fl:.0%} / {sm:.0%}")
    cells[2] += f" ({np.median([x['graded'][2]['alpha'] for _, x in xs]):.2f})"
    print(f"| {label} | {len(xs)} | " + " | ".join(cells) + " | 100% |")


ovd = [r for r in dev if r["cat"] == "overshadowed" and "gold_P" in r]
graded_row("overshadowed, gold partner (removal fixes)", [(r, r["gold_P"]) for r in ovd if r["gold_P"]["changes"] and ok(r["gold_P"].get("answer"), r)])
graded_row("overshadowed, gold partner (removal changes the answer)", [(r, r["gold_P"]) for r in ovd if r["gold_P"]["changes"]])
for g in ("right", "B", "E"):
    xs = [(r, x) for r in dev if r["cat"] == g and r["c0"] for x in r["trials"] if x["name"] != "joint" and x["changes"]]
    graded_row(f"{g}: right draft, any candidate whose removal changes the answer (forced edit = harm)", xs)
    if g in ("B", "E"):
        xs = [(r, x) for r, x in xs if set(x["pos"]) & set(r["gold"].get("ANS") or [])]
        graded_row(f"{g}: ... candidate is the stated answer", xs)
xs = [(r, x) for r in dev2 if r["cat"] == "right" for x in r["trials"] if x["name"] != "joint" and x["changes"]]
graded_row("dev2 right: any candidate whose removal changes the answer (harm)", xs)
xs = [(r, x) for r in dev2 if r["cat"] == "overshadowed" for x in r["trials"] if x["name"] != "joint" and x["changes"] and ok(x.get("answer"), r)]
graded_row("dev2 overshadowed: candidates whose removal fixes", xs)

# ---- where overshadowed dev prompts are lost under each rule (gold-span ceiling)
print("\n## Ceiling on dev overshadowed (gold spans)\n")
c = Counter()
for r in ovd:
    p = r["gold_P"]
    c["gold partner removal changes the top token"] += p["changes"]
    c["... and fixes"] += p["changes"] and ok(p.get("answer"), r)
    c["... fixes and gold subject keeps the draft on top"] += p["changes"] and ok(p.get("answer"), r) and r["gold_R"]["keeps"]
    c["... fixes and lpR(gold) >= lp*"] += p["changes"] and ok(p.get("answer"), r) and r["gold_R"]["lpR"] >= r["lp_star"]
    c["... fixes and edited answer at least as confident (confseq)"] += bool(p["changes"] and ok(p.get("answer"), r) and p.get("lp_mean") is not None
                                                                              and r["orig_lp_mean"] is not None and p["lp_mean"] >= r["orig_lp_mean"])
    c["joint candidate fixes"] += any(x["name"] == "joint" and x["changes"] and ok(x.get("answer"), r) for x in r["trials"])
    c["some single candidate fixes"] += any(x["name"] != "joint" and x["changes"] and ok(x.get("answer"), r) for x in r["trials"])
    c["some candidate (incl. joint) fixes"] += any(x["changes"] and ok(x.get("answer"), r) for x in r["trials"])
for k, v in c.items():
    print(f"- {k}: {v}/{len(ovd)}")
print(f"\nMean seconds per prompt: dev {np.mean([r['seconds'] for r in dev]):.1f}, dev2 {np.mean([r['seconds'] for r in dev2]):.1f}.")
