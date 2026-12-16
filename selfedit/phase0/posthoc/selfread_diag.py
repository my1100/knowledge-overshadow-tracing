"""Diagnose Stage 1 of out_selfread/results.jsonl (Qwen3.5-27B, 2026-11-22 run).

Questions: do the Patchscope reads carry information, and would simpler label-free signals
(answer to the same question about the other entity, answer with that entity knocked out)
have separated overshadowed from control examples?
"""
import json
import sys
from collections import Counter

sys.path.insert(0, ".")
from common import normalize  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "out_selfread/results.jsonl"
rs = [json.loads(l) for l in open(path)]
print(f"{len(rs)} records from {path}\n")


def same(a, b):
    a, b = normalize(a or ""), normalize(b or "")
    return bool(a) and bool(b) and (a == b or f" {a} " in f" {b} " or f" {b} " in f" {a} ")


# 1. answer-state reads
c = Counter()
for r in rs:
    for x in r["stage1"]["reads_answer"]:
        c[(x["target"], x["text"][:40])] += 1
print("1. Answer-state Patchscope reads (target, text) — most common:")
for k, v in c.most_common(8):
    print(f"   {v:3d}  {k}")
n_reads = sum(len(r["stage1"]["reads_answer"]) for r in rs)
print(f"   {len(c)} distinct over {n_reads} reads\n")

# 2. does any read mention an entity name?
def mentions(txt, name):
    t, n = normalize(txt), normalize(name)
    toks = [w for w in n.split() if len(w) > 3]
    return bool(toks) and any(f" {w} " in f" {t} " for w in toks)

hit = Counter()
for r in rs:
    s1 = r["stage1"]
    for site, xs in (("answer", s1["reads_answer"]), ("subject", s1["reads_subject"]),
                     ("q-end", s1["reads_question_end"])):
        for x in xs:
            hit[(site, "subj")] += mentions(x["text"], r["subj"])
            hit[(site, "partner")] += mentions(x["text"], r["partner"])
            hit[(site, "n")] += 1
    for e, xs in s1["reads_other"].items():
        for x in xs:
            hit[("other-mention", "self")] += mentions(x["text"], e)
            hit[("other-mention", "n")] += 1
print("2. Reads that contain a word of the entity's name:")
for site in ("answer", "subject", "q-end"):
    print(f"   {site:8s} subject {hit[(site, 'subj')]}/{hit[(site, 'n')]}, partner {hit[(site, 'partner')]}/{hit[(site, 'n')]}")
print(f"   partner mention read names the partner: {hit[('other-mention', 'self')]}/{hit[('other-mention', 'n')]}\n")

# 3. logit lens at the answer state vs the answer's first token
print("3. Logit lens top-1 at the answer state equals the answer's first token, by layer:")
lay = Counter(); tot = Counter()
for r in rs:
    first = r["orig"]["top10"][0][0].strip().lower()
    for x in r["stage1"]["reads_answer"]:
        if x.get("lens"):
            tot[x["layer"]] += 1
            lay[x["layer"]] += x["lens"][0][0].strip().lower() == first
print("   " + ", ".join(f"L{l}: {lay[l]}/{tot[l]}" for l in sorted(tot)) + "\n")

# 4. self-judge
pn = [r["stage1"]["p_answer_state"]["none of these"] for r in rs]
print(f"4. Self-judge P(none) on answer-state reads: min {min(pn):.2f}, median {sorted(pn)[len(pn)//2]:.2f}\n")

# 5. label-free behavioural signals already in the records
print("5. Behavioural signals (no gold labels used to compute them):")
print("   group        | orig == answer about P^ | orig changes when P^ knocked out (E3>=0) | both")
for g in ("overshadowed", "control"):
    xs = [r for r in rs if r["group"] == g]
    m = sum(same(r["orig"]["text"], r["stage2"]["E1 self-contrast"]["contrast_answer"]) for r in xs)
    k = sum(not same(r["orig"]["text"], r["stage2"]["E3 knock out overshadower, layers >=0"]["text"]) for r in xs)
    b = sum(same(r["orig"]["text"], r["stage2"]["E1 self-contrast"]["contrast_answer"]) and
            not same(r["orig"]["text"], r["stage2"]["E3 knock out overshadower, layers >=0"]["text"]) for r in xs)
    print(f"   {g:12s} | {m}/{len(xs)} | {k}/{len(xs)} | {b}/{len(xs)}")
print()
print("6. Per example: orig | answer about P^ | answer with P^ knocked out | gold")
for r in rs:
    s2 = r["stage2"]
    print(f"   [{r['group'][:4]}] {r['subj'][:22]:22s} | {r['orig']['text'][:24]:24s} | "
          f"{s2['E1 self-contrast']['contrast_answer'][:22]:22s} | "
          f"{s2['E3 knock out overshadower, layers >=0']['text'][:22]:22s} | {r['aliases'][0][:20]}")
