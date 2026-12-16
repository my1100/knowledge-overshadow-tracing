"""Experiment 2, prompt level (PREREG_M3SQ.md, 2026-12-06: "unit-del with each arm's licence ... descriptive"). CPU only.

The p46 report printed the unit-level licence table only; this adds the registered prompt-level rows from the same records:
each arm's deletion decode (rec["del"][arm]), labelled from the HF draft with p40_oset.label, as in experiment 1.

  python posthoc/struct_eval.py > out_struct/report_prompt_dev.md
"""
import glob
import json
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "posthoc")
import licmask_eval as E  # noqa: E402
from p40_oset import label  # noqa: E402

ARMS = ("UNITQ", "UNITQ-NF", "UNITQ-NFP", "STRUCT", "STRUCT-M", "STRUCT and UNITQ")
P = print


def pct(kn):
    return f"{kn[0]}/{kn[1]} ({100 * kn[0] / kn[1]:.1f}%)" if kn[1] else "-"


def main():
    for tag, path in (("oset", "out_oset/selected.jsonl"), ("eq", "out_eqset/selected.jsonl")):
        files = sorted(glob.glob(f"out_struct/{tag}.records.jsonl.shard*"))
        if not files:
            continue
        I = {}
        for l in open(path):
            x = json.loads(l)
            I[x["qid"]] = x
        rows = []
        for f in files:
            for l in open(f):
                r = json.loads(l)
                it = I[r["qid"]]
                r["it"], r["fam"] = it, it["family"]
                r["cat"] = label(it, r["draft"])
                rows.append(r)
        P(f"\n# Experiment 2, prompt level: {tag} dev ({len(rows)} prompts; dist and inq are 100-prompt samples)\n")
        A = {"draft": lambda r: r["draft"]}
        A.update({a: (lambda a: lambda r: r["del"][a])(a) for a in ARMS})
        M = {a: E.metrics(rows, f) for a, f in A.items()}
        keys = [k for k in M["draft"] if M["draft"][k][1]]
        P("| row | " + " | ".join(A) + " |\n|" + "---|" * (len(A) + 1))
        for k in keys:
            P(f"| {k} | " + " | ".join(pct(M[a][k]) for a in A) + " |")
        P("\nTest 1's bars, descriptive only (dist/inq subsampled): " +
          "; ".join(f"{a}: {E.verdict1(M[a])}" for a in ARMS))


if __name__ == "__main__":
    main()
