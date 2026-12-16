"""Dataset check (PREREG_M3SQ.md "Dataset check: is the dev set overshadowing?"), 2026-12-02.
For one model: (1) the answer each PopQA question template gets for six made-up subject names (the relation's default
guess); (2) the greedy answer and its first-token probability for every bare question of the dev distractor prompts.
  python p37_nonce.py --model allenai/Olmo-3-7B-Instruct --out out_dataset_check/olmo7.jsonl
"""
import argparse, csv, json, os, sys
from collections import Counter, defaultdict

NONCE = ["Velmarra Quist", "Torvesk", "Ondrell Pask", "Kizzerine", "Halvo Trenmark", "Seblorn"]
POPQA = "../.hf_cache/hub/datasets--akariasai--PopQA/snapshots/098765c79ea10a2cb19c828324e33281b8336ec0/test.tsv"


def templates():
    c = defaultdict(Counter)
    with open(POPQA) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            q, s = row["question"], row["subj"]
            if s and s in q:
                c[row["prop"]][q.replace(s, "{X}")] += 1
    return {p: cc.most_common(1)[0][0] for p, cc in c.items()}


def main():
    sys.path.insert(0, ".")
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True); a.add_argument("--out", required=True)
    a.add_argument("--items", default="out_olmo32_dev/items.jsonl")
    args = a.parse_args()
    import torch
    import p2_selfread as P2
    from common import read_jsonl
    from p3_provenance import greedy_ids
    torch.set_grad_enabled(False)
    lm = P2.LM(args.model, "auto")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    def ask(q):
        ids, text, first, _ = greedy_ids(lm, lm.encode(lm.answer_prompt(q))[0])
        p = float(first.float().softmax(-1)[ids[0]]) if ids else float("nan")
        return text, round(p, 4)

    with open(args.out, "w") as fo:
        for prop, t in sorted(templates().items()):
            for name in NONCE:
                q = t.replace("{X}", name)
                ans, p = ask(q)
                fo.write(json.dumps({"type": "nonce", "prop": prop, "template": t, "name": name, "question": q, "answer": ans, "p": p},
                                    ensure_ascii=False) + "\n")
        qs = sorted({x["question"] for x in read_jsonl(args.items) if x["kind"] != "context" and x["family"] != "MIXED_DEV"})
        for n, q in enumerate(qs, 1):
            ans, p = ask(q)
            fo.write(json.dumps({"type": "bare", "question": q, "answer": ans, "p": p}, ensure_ascii=False) + "\n")
            fo.flush()
            if n % 100 == 0:
                print(f"[nonce] {n}/{len(qs)}", flush=True)


if __name__ == "__main__":
    main()
