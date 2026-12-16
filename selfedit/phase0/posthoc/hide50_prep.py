"""Prep for the whole-sentence hiding diagnostic (PREREG_M3SQ.md "The 50 cases"): label the 9B's 226 overshadowed dev
prompts by M3-SQ outcome group, the 9B's bare-question answer and whether the draft is the overshadower's answer."""
import glob, json, sys
from collections import Counter
sys.path.insert(0, "."); sys.path.insert(0, "posthoc")
from common import alias_match, is_non_answer, normalize, read_jsonl
from gate_eval import ok, shards
I = {x["qid"]: x for x in read_jsonl("out_opt/items_prot.jsonl")}
CAT = {json.loads(l)["qid"]: json.loads(l)["cat"] for l in open("out_opt/items_q9.jsonl")}
B = {}
for d in ("out_9b_dev", "out_9b_dev2"):
    B.update(shards(f"{d}/baseline.jsonl"))
R = shards("out_prot/results.jsonl")
def onp(it, t):
    p = normalize(it.get("partner") or ""); s = normalize(t["span"])
    return bool(p) and bool(s) and (s in p or p in s)
out, c = [], Counter()
for q, r in R.items():
    it = I[q]
    if CAT.get(q) != "overshadowed" or ok(r["orig"], it["aliases"]):
        continue
    al = it["aliases"]; pt = [t for t in r["trials"] if onp(it, t)]
    if ok(r["M3"], al): g = "fixed"
    elif not pt: g = "not a candidate"
    elif not any(t["changes"] for t in pt): g = "hide fails"
    elif not r["R_keeps"] or r["stated"]: g = "rule blocks"
    elif any(t.get("r_ans") and ok(t["r_ans"], al) for t in pt): g = "removal fixes"
    else: g = "hide fails"
    b = B.get(q, {})
    solo = r.get("solo") or b.get("solo_q")
    x = {"qid": q, "user": it["user"], "question": it.get("question") or "", "subj": it["subj"], "partner": it.get("partner"),
         "target": it["target"], "aliases": al, "p_aliases": it.get("p_aliases") or [], "family": it["family"], "kind": it.get("kind"),
         "group": g, "draft": r["orig"], "M3": r["M3"], "solo": solo, "solo_right": ok(solo, al) if solo else None,
         "rewrite": b.get("baseline"), "rewrite_right": ok(b.get("baseline"), al) if b.get("baseline") else None,
         "draft_is_partner": alias_match(r["orig"], it.get("p_aliases") or []) and not is_non_answer(r["orig"])}
    out.append(x)
    c[(g, x["solo_right"], x["draft_is_partner"])] += 1
with open("out_hide50/items.jsonl", "w") as f:
    for x in out: f.write(json.dumps(x, ensure_ascii=False) + "\n")
print(f"{len(out)} prompts; groups {dict(Counter(x['group'] for x in out))}")
for g in ("fixed", "hide fails", "not a candidate", "rule blocks", "removal fixes"):
    xs = [x for x in out if x["group"] == g]
    print(f"- {g}: n={len(xs)}; 9B bare question right {sum(bool(x['solo_right']) for x in xs)}; (missing {sum(x['solo'] is None for x in xs)}); "
          f"draft is the overshadower's answer {sum(x['draft_is_partner'] for x in xs)}; rewrite right {sum(bool(x['rewrite_right']) for x in xs)}; "
          f"families {dict(Counter(x['family'] for x in xs))}; question field empty {sum(not x['question'] for x in xs)}")
