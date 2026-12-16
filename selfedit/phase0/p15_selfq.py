"""Subject by self-query (dev, dev2 and the out_fresh families): ask the model which entity its question is about.

Motivation (out_fresh/report.md, posthoc/inq_harm.md): with the partner inside the question sentence ("..., which came up
alongside P?") M2/M3's Stage 1 takes the partner as the subject (the '?' token reads it most) and edits the real
subject: 39/65 right drafts broken. The removal comparison is symmetric in the two roles, so internals of the answer pass
cannot repair a swapped subject. The model can parse its own question: one short greedy generation,
  'Here is a question: "<user message>"\nWhich entity is this question asking about? Reply with its name exactly as written
   in the question, nothing else.'
and the reply is located in the user message (exact, then case-insensitive). Scored against the gold subject string only.
  python p15_selfq.py run --out out_selfq/selfq.jsonl --shard i --nshards n
  python p15_selfq.py report --out out_selfq/report.md
"""
import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict

Q = ('Here is a question: "{u}"\nWhich entity is this question asking about? Reply with its name exactly as written in '
     'the question, nothing else.')


def items():
    from common import read_jsonl
    from p11_m3 import build_items
    its = [dict(x, family=x["set"]) for x in build_items()]
    its += [dict(x, set="fresh") for x in read_jsonl("out_fresh/items.jsonl")]
    return its


def locate(reply, user):
    rep = reply.strip().strip('"').strip("'").rstrip(".").strip()
    if not rep:
        return None
    i = user.find(rep)
    if i < 0:
        m = re.search(re.escape(rep), user, flags=re.I)
        i = m.start() if m else -1
    return (i, i + len(rep)) if i >= 0 else None


def cmd_run(args):
    import torch
    import p2_selfread as P2
    from p3_provenance import greedy_ids
    from p9_icp import tshard
    torch.set_grad_enabled(False)
    its = [x for x in items() if tshard(x["target"], args.nshards) == args.shard]
    out = f"{args.out}.shard{args.shard}"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = {json.loads(l)["qid"] for l in open(out)} if os.path.exists(out) else set()
    todo = [x for x in its if x["qid"] not in done]
    print(f"[selfq] shard {args.shard}/{args.nshards}: {len(its)} prompts, {len(todo)} to do", flush=True)
    if not todo:
        return
    lm = P2.LM(args.model, args.device)
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo, 1):
            ids = lm.encode(lm.chat(Q.format(u=it["user"])))[0]
            rep = greedy_ids(lm, ids, max_new=24)[1]
            loc = locate(rep, it["user"])
            f.write(json.dumps({"qid": it["qid"], "set": it["set"], "family": it.get("family"), "kind": it["kind"],
                                "cond": it.get("cond"), "template": it.get("template"), "subj": it["subj"],
                                "partner": it.get("partner"), "user": it["user"], "reply": rep, "loc": loc}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 200 == 0:
                print(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def cmd_report(args):
    import glob
    from common import normalize
    rs = {}
    for f in sorted(glob.glob("out_selfq/selfq.jsonl.shard*")):
        for l in open(f):
            r = json.loads(l); rs.setdefault(r["qid"], r)
    c = defaultdict(Counter)
    ex = defaultdict(list)
    for r in rs.values():
        g = r["family"] if r["set"] != "fresh" else f"fresh {r['family']}" + (f" {r['template']}" if r["family"] == "inq_clause" else "")
        if r["kind"] == "context":
            g += " (context)"
        rep = r["user"][r["loc"][0]:r["loc"][1]] if r["loc"] else ""
        cc = c[g]; cc["n"] += 1
        cc["located"] += bool(r["loc"])
        cc["exact"] += normalize(rep) == normalize(r["subj"])
        cc["partner"] += bool(r.get("partner")) and bool(rep) and normalize(rep) == normalize(r["partner"])
        cc["overlap"] += bool(rep) and (normalize(r["subj"]) in normalize(rep) or normalize(rep) in normalize(r["subj"]))
        if normalize(rep) != normalize(r["subj"]) and len(ex[g]) < 4:
            ex[g].append(f"{r['user'][:90]!r} → {r['reply'][:40]!r} (gold {r['subj']!r})")
    L = ["# Subject by self-query\n", f"{len(rs)} prompts.\n",
         "| family | n | located in the prompt | exact gold subject | contains / inside gold | is the partner |", "|---|---|---|---|---|---|"]
    for g in sorted(c):
        cc = c[g]
        L.append(f"| {g} | {cc['n']} | {cc['located'] / cc['n']:.0%} | {cc['exact'] / cc['n']:.0%} | {cc['overlap'] / cc['n']:.0%} | {cc['partner'] / cc['n']:.0%} |")
    L.append("")
    for g, xs in sorted(ex.items()):
        L.append(f"**{g}**")
        L += [f"- {x}" for x in xs]
        L.append("")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--out", required=True); a.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct")
    a.add_argument("--device", default="auto"); a.add_argument("--shard", type=int, default=0); a.add_argument("--nshards", type=int, default=1)
    a = sp.add_parser("report")
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
