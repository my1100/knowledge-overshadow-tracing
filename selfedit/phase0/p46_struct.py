"""Experiment 2: structured licence on the negated and wrong-relation families (PREREG_M3SQ.md, 2026-12-06).
OLMo-3.1-32B-Instruct, HF, one GPU, DEV prompts only. Signals only; arms in `report` (CPU).

  check  : python p46_struct.py check                                  (4 prompts printed in full; exits 1 on a crash)
  run    : python p46_struct.py run --items F --tag T --shard i --nshards n   -> out_struct/T.records.jsonl.shard{i}
  report : python p46_struct.py report                                  -> stdout (out_struct/report_dev.md)
"""
import argparse
import glob
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

import p41_licmask as P41
import p42_ideas4 as P42
import p44_guard as G

OUT = "out_struct"
FAMS = ("neg", "mism", "implied", "mixed", "stated")
SAMPLE = {"dist": 100, "inq": 100}
CLAIMQ = ('Here is a question someone asked: "{u}"\nThe question asks for a property of {S}. Consider only this part of the '
          'text: "{c}"\nFill in this form about that part, one field per line, and write nothing else:\n'
          "entity: <the other entity that this part links to {S}, or none>\n"
          "relation: <the property that this part says {S} has in common with that entity, in a few words, or none>\n"
          "polarity: <same if this part says {S} has that property in common with it; not same if it says {S} does not; "
          "unclear otherwise>")
PROPQ = 'Here is a question: "{q}"\nWhat property of {S} does it ask for? Reply with the property only, in a few words.'
RELSAME = ('Do these two phrases name the same property, so that knowing one would answer the other? "{a}" and "{b}". '
           "Reply with Yes or No only.")
NEGQ = ('Rewrite this sentence so that it states the opposite, by adding or removing a negation. Change nothing else.\n'
        'Sentence: "{c}"\nReply with the rewritten sentence only.')
PARAQ = ('Rewrite this sentence in different words, keeping exactly the same meaning.\nSentence: "{c}"\n'
         "Reply with the rewritten sentence only.")
NEGW = re.compile(r"\b(?:not|no|never|neither|nor)\b|n't\b", re.I)
STOPW = {"the", "a", "an", "of", "in", "on", "at", "for", "by", "to", "and", "or", "is", "was", "are", "were", "be", "its",
         "his", "her", "their", "it", "same", "property", "one", "that", "which", "what", "who", "where", "with", "as",
         "has", "have", "had", "does", "did", "do", "this", "from", "s"}


def content(s):
    ws = re.findall(r"[a-z]+", (s or "").lower())
    out = set()
    for w in ws:
        if w in STOPW:
            continue
        for suf in ("ers", "er", "ed", "ing", "s"):
            if len(w) > len(suf) + 3 and w.endswith(suf):
                w = w[:-len(suf)]
                break
        out.add(w)
    return out


def parse_claim(t):
    f = {}
    for line in (t or "").split("\n"):
        m = re.match(r"^\s*[-*]?\s*(entity|relation|polarity)\s*:\s*(.*)$", line, re.I)
        if m:
            f[m.group(1).lower()] = m.group(2).strip().strip('"<>').strip()
    pol = re.sub(r"[^a-z ]", "", f.get("polarity", "").lower()).strip()
    pol = "same" if pol == "same" else "not same" if pol in ("not same", "notsame", "different") else ("unclear" if pol else "")
    return {"entity": f.get("entity", ""), "relation": f.get("relation", ""), "polarity": pol, "valid": len(f) == 3}


def flip_ok(a, b):
    wa, wb = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    jac = len(wa & wb) / max(1, len(wa | wb))
    return len(NEGW.findall(a)) != len(NEGW.findall(b)) and jac >= 0.5


def clean(t):
    t = (t or "").strip().split("\n")[0].strip().strip('"“”').strip()
    return t.rstrip(".").strip()


class RS(G.RG):
    def gen_lines(self, prompt_text, max_new):
        """Greedy, several lines (the claim form): stops at EOS or max_new, not at the first newline."""
        import torch
        lm = self.lm
        with torch.no_grad():
            logits, past = lm._fwd(lm.encode(lm.chat(prompt_text))[0])
            new = []
            while len(new) < max_new:
                t = int(logits.argmax())
                if t in lm.eos:
                    break
                new.append(t)
                logits, past = lm._fwd([t], past)
        return lm.tok.decode(new, skip_special_tokens=True).strip()

    def run_item(self, it):
        u = it["user"]
        ids, tok, sq, src, subj, U, qi, rule, C = self.setup(it)
        Sname = subj or "the entity asked about"
        rec = {"qid": it["qid"], "subj_text": subj, "subj_src": src, "units": [u[a:b] for a, b in U], "q_unit": qi}
        rec["draft"] = self.decode(ids, [])[0]
        qtext = u[U[qi][0]:U[qi][1]] if U else u
        rec["prop"] = clean(self.gen_text(PROPQ.format(q=qtext, S=Sname), 16))
        for c in C:
            c.pop("tok")
            c["p"] = round(self.yes(P42.UNITQ.format(u=u, S=Sname, c=c["text"])), 5)
            c["claim_raw"] = self.gen_lines(CLAIMQ.format(u=u, S=Sname, c=c["text"]), 64)
            c["claim"] = parse_claim(c["claim_raw"])
            rel = c["claim"]["relation"]
            c["relsame"] = round(self.yes(RELSAME.format(a=rel, b=rec["prop"])), 5) if rel and rel.lower() != "none" else 0.0
            a, b = c["chars"]
            for key, Q in (("flip", NEGQ), ("para", PARAQ)):
                t = clean(self.gen_text(Q.format(c=c["text"]), 48))
                c[key] = t
                u2 = u[:a] + t + u[b:] if t else u
                c[f"p_{key}"] = round(self.yes(P42.UNITQ.format(u=u2, S=Sname, c=t)), 5) if t else None
            c["flip_ok"] = bool(c["flip"]) and flip_ok(c["text"], c["flip"])
        rec["ctx"] = C
        cache, rec["del"], rec["del_text"] = {u: rec["draft"]}, {}, {}
        for arm, f in ARMS.items():
            rej = [tuple(c["chars"]) for c in C if not f(c, rec)]
            t = G.delete_units(u, rej) if rej else u
            if t not in cache:
                cache[t] = self.decode(self.text_ids(t), [])[0]
            rec["del"][arm], rec["del_text"][arm] = cache[t], t
        return rec


def pick_items(path, split):
    from common import read_jsonl
    xs = [x for x in read_jsonl(path) if x["split"] == split]
    rng = random.Random(20261206)
    out = [x for x in xs if x["family"] in FAMS]
    for fam, n in SAMPLE.items():
        ys = sorted([x for x in xs if x["family"] == fam], key=lambda x: x["qid"])
        out += ys if len(ys) <= n else rng.sample(ys, n)
    return out


def cmd_check(a):
    items = pick_items(a.items, a.split)
    seen, picks = set(), []
    for x in items:
        if x["family"] not in seen:
            seen.add(x["family"])
            picks.append(x)
    R = RS(a.model)
    for it in picks[:4]:
        rec = R.run_item(it)
        print("[check]", json.dumps(rec, ensure_ascii=False, indent=1)[:2500], flush=True)
    print("[check] PASS (read the records)", flush=True)


def cmd_run(a):
    items = [x for x in pick_items(a.items, a.split) if G.shard_of(x["target"], a.nshards) == a.shard]
    os.makedirs(OUT, exist_ok=True)
    out = f"{OUT}/{a.tag}.records.jsonl.shard{a.shard}"
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in items if x["qid"] not in done]
    print(f"[struct] {a.tag} shard {a.shard}/{a.nshards}: {len(items)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    R = RS(a.model)
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            t1 = time.time()
            rec = R.run_item(it)
            rec["seconds"] = round(time.time() - t1, 2)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


ARMS = {
    "UNITQ": lambda c, r: c["p"] >= 0.5,
    "UNITQ-NF": lambda c, r: c["p"] >= 0.5 and (not c["flip_ok"] or (c["p_flip"] is not None and c["p_flip"] < 0.5)),
    "UNITQ-NFP": lambda c, r: ARMS["UNITQ-NF"](c, r) and (c["p_para"] is None or c["p_para"] >= 0.5),
    "STRUCT": lambda c, r: struct_ok(c, r, model_rel=False),
    "STRUCT-M": lambda c, r: struct_ok(c, r, model_rel=True),
    "STRUCT and UNITQ": lambda c, r: struct_ok(c, r, model_rel=False) and c["p"] >= 0.5,
}


def struct_ok(c, r, model_rel):
    cl = c["claim"]
    ent = cl["entity"].strip().lower()
    if not ent or ent == "none" or (r["subj_text"] and ent == r["subj_text"].strip().lower()):
        return False
    if cl["polarity"] != "same":
        return False
    if model_rel:
        return c["relsame"] >= 0.5
    return bool(content(cl["relation"]) & content(r["prop"]))


def cmd_report(a):
    from common import normalize, read_jsonl
    P = print
    for tag, path in (("oset", "out_oset/selected.jsonl"), ("eq", "out_eqset/selected.jsonl")):
        files = sorted(glob.glob(f"{OUT}/{tag}.records.jsonl.shard*"))
        if not files:
            continue
        I = {x["qid"]: x for x in read_jsonl(path)}
        rows = [json.loads(l) for f in files for l in open(f)]
        P(f"\n# Experiment 2, structured licence: {tag} dev ({len(rows)} prompts)\n")
        units = []
        for r in rows:
            it = I[r["qid"]]
            for c in r["ctx"]:
                roles = {k for k, v in it["roles"].items() if normalize(v) and f" {normalize(v)} " in f" {normalize(c['text'])} "}
                c["role"] = "A" if "A" in roles else "V" if "V" in roles else "P" if "P" in roles else None
                c["fam"] = it["family"]
                units.append((c, r))
        grp = {"neg P": lambda c: c["fam"] == "neg" and c["role"] == "P",
               "mism P": lambda c: c["fam"] == "mism" and c["role"] == "P",
               "dist+inq P": lambda c: c["fam"] in ("dist", "inq") and c["role"] == "P",
               "mixed P": lambda c: c["fam"] == "mixed" and c["role"] == "P",
               "implied A": lambda c: c["fam"] == "implied" and c["role"] == "A",
               "mixed A": lambda c: c["fam"] == "mixed" and c["role"] == "A",
               "stated V": lambda c: c["fam"] == "stated" and c["role"] == "V"}
        P("| arm | " + " | ".join(grp) + " | neg+mism P | A+V | verdict |\n|" + "---|" * (len(grp) + 4))
        for arm, f in ARMS.items():
            cells, agg = [], {"nm": [0, 0], "av": [0, 0]}
            for g, sel in grp.items():
                xs = [(c, r) for c, r in units if sel(c)]
                k = sum(f(c, r) for c, r in xs)
                cells.append(f"{k}/{len(xs)}")
                key = "nm" if g in ("neg P", "mism P") else "av" if g in ("implied A", "mixed A", "stated V") else None
                if key:
                    agg[key][0] += k
                    agg[key][1] += len(xs)
            nm = agg["nm"][0] / max(1, agg["nm"][1])
            av = agg["av"][0] / max(1, agg["av"][1])
            P(f"| {arm} | " + " | ".join(cells) + f" | {100 * nm:.1f}% | {100 * av:.1f}% | {'WORKS' if nm <= 0.10 and av >= 0.95 else '-'} |")
        base = [(c, r) for c, r in units if grp["neg P"](c) or grp["mism P"](c)]
        b0 = sum(ARMS["UNITQ"](c, r) for c, r in base) / max(1, len(base))
        P(f"\nUNITQ neg+mism P licensed: {100 * b0:.1f}%. 'Partly' = at most {50 * b0:.1f}% with A+V >= 90%.")
        P("\n## Validity\n")
        P(f"- claims with all three fields: {sum(c['claim']['valid'] for c, _ in units)}/{len(units)}")
        P(f"- valid negation flips: {sum(c['flip_ok'] for c, _ in units)}/{len(units)}")
        P(f"- polarity counts by group: " + "; ".join(
            f"{g}: {dict(Counter(c['claim']['polarity'] for c, _ in units if sel(c)))}" for g, sel in grp.items()))
        P("\n## Judge test (UNITQ under negation)\n")
        lic_neg = [c for c, r in units if grp["neg P"](c) and c["p"] >= 0.5 and c["flip_ok"] and c["p_flip"] is not None]
        P(f"- UNITQ-licensed neg P units (valid flip) whose score does not move (|p - p_flip| < 0.2): "
          f"{sum(abs(c['p'] - c['p_flip']) < 0.2 for c in lic_neg)}/{len(lic_neg)}")
        aa = [c for c, r in units if c["role"] == "A" and c["flip_ok"] and c["p_flip"] is not None]
        P(f"- A units (valid flip) with p_flip < 0.5: {sum(c['p_flip'] < 0.5 for c in aa)}/{len(aa)}")
        pp = [c for c, r in units if c["role"] in ("A", "V") and c["p_para"] is not None]
        P(f"- A+V units with p_para >= 0.5: {sum(c['p_para'] >= 0.5 for c in pp)}/{len(pp)}")
        P("\n## Examples (first 3 per group)\n")
        for g, sel in grp.items():
            for c, r in [(c, r) for c, r in units if sel(c)][:3]:
                P(f"- {g}: {c['text']!r} | prop {r['prop']!r} | claim {c['claim']} | p {c['p']} flip {c['flip']!r} "
                  f"p_flip {c['p_flip']} | STRUCT {ARMS['STRUCT'](c, r)}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "run", "report"):
        b = sp.add_parser(name)
        b.add_argument("--model", default=P41.MODEL)
        b.add_argument("--items", default="out_oset/selected.jsonl")
        b.add_argument("--split", default="dev")
        if name == "run":
            b.add_argument("--tag", default="oset")
            b.add_argument("--shard", type=int, default=0)
            b.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    {"check": cmd_check, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
