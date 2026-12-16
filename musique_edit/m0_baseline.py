"""Step 0 of PREREG_MUSIQUE.md: gpt-oss-120b baseline on 300 MuSiQue dev items, no edits.

  python m0_baseline.py sample            # CPU, seconds: writes pilot_ids.json
  python m0_baseline.py gen  [--limit N]  # GPU: greedy answers -> out_m0/gen.jsonl (resumes)
  python m0_baseline.py score             # CPU: out_m0/report.md
  python m0_baseline.py devset            # CPU: drop rule (pred inside gold) -> dev_ids.json, dropped_ids.json
"""
import argparse, collections, json, os, random, re, string, sys, time, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data_dl", "musique_ans_v1.0_dev.jsonl")
IDS = os.path.join(HERE, "pilot_ids.json")
OUT = os.path.join(HERE, "out_m0")
MODEL = "openai/gpt-oss-120b"
N_PILOT, SEED = 300, 0
INSTR = ("Answer the question using the documents below. Reply with only the answer, as a short phrase, "
         "with no explanation.")


def load():
    return [json.loads(l) for l in open(DATA)]


def hop(r):
    return r["id"].split("__")[0]


def build_prompt(r):
    docs = "\n\n".join(f"Document {i + 1}: {p['title']}\n{p['paragraph_text']}" for i, p in enumerate(r["paragraphs"]))
    return f"{INSTR}\n\n# Documents\n\n{docs}\n\n# Question\n\n{r['question']}"


def cmd_sample_test(a):
    """Test pool (PREREG steps 1-3): 1,000 items, seed 1, stratified by hop type, from the 2,117 not in the pilot."""
    pilot = set(json.load(open(IDS)))
    rows = [r for r in load() if r["id"] not in pilot]
    by = collections.defaultdict(list)
    for r in rows:
        by[hop(r)].append(r["id"])
    n = 1000
    quota = {h: round(n * len(v) / len(rows)) for h, v in by.items()}
    diff = n - sum(quota.values())
    for h in sorted(by, key=lambda h: -len(by[h]))[:abs(diff)]:
        quota[h] += 1 if diff > 0 else -1
    rng = random.Random(1)
    ids = []
    for h in sorted(by):
        ids += rng.sample(sorted(by[h]), quota[h])
    json.dump(sorted(ids), open(os.path.join(HERE, "testpool_ids.json"), "w"), indent=0)
    print(len(ids), quota)


def cmd_sample(_):
    rows = load()
    by = collections.defaultdict(list)
    for r in rows:
        by[hop(r)].append(r["id"])
    rng = random.Random(SEED)
    quota = {h: round(N_PILOT * len(v) / len(rows)) for h, v in by.items()}
    diff = N_PILOT - sum(quota.values())
    for h in sorted(by, key=lambda h: -len(by[h]))[:abs(diff)]:
        quota[h] += 1 if diff > 0 else -1
    ids = []
    for h in sorted(by):
        ids += rng.sample(sorted(by[h]), quota[h])
    json.dump(sorted(ids), open(IDS, "w"), indent=0)
    print(len(ids), quota)


# ---------------------------------------------------------------- generation (GPU)
FINAL_RE = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", re.S)
ANAL_RE = re.compile(r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|$)", re.S)


def cmd_gen(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    OUT = os.path.join(HERE, a.out)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "gen.jsonl")
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    want = set(json.load(open(os.path.join(HERE, a.ids))))
    rows = [r for r in load() if r["id"] in want and r["id"] not in done]
    if a.limit:
        rows = rows[:a.limit]
    print(f"{len(done)} done, {len(rows)} to go", flush=True)
    if not rows:
        return
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype="auto", device_map="cuda:0",
                                                 attn_implementation="eager").eval()
    print(f"loaded in {time.time() - t0:.0f}s; quantization: {getattr(model.config, 'quantization_config', None)}",
          flush=True)
    print(f"GPU mem after load: {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    # bf16 fallback (wrong `kernels` version) takes ~146 GiB and leaves no room for eager attention: stop, don't burn GPU
    if getattr(model.config, "quantization_config", None) is None:
        sys.exit("MXFP4 not active (bf16 fallback): check the kernels version against transformers' KERNELS_*_VERSION")

    def enc(r):
        msgs = [{"role": "user", "content": build_prompt(r)}]
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                       reasoning_effort="low", strftime_now=lambda f: "2026-12-10")

    texts = {r["id"]: enc(r) for r in rows}
    lens = {i: len(tok(t, add_special_tokens=False).input_ids) for i, t in texts.items()}
    rows.sort(key=lambda r: lens[r["id"]])
    # batches bounded by b * L^2 (eager prefill builds b x 64 heads x L x L fp32 scores per layer)
    batches, cur = [], []
    for r in rows:
        L = lens[r["id"]]
        if cur and (len(cur) + 1) * L * L > a.budget or len(cur) == a.max_bs:
            batches.append(cur); cur = []
        cur.append(r)
    batches.append(cur)
    with open(path, "a") as f:
        for bi, b in enumerate(batches):
            t1 = time.time()
            x = tok([texts[r["id"]] for r in b], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            with torch.no_grad():
                y = model.generate(**x, do_sample=False, max_new_tokens=a.max_new, pad_token_id=tok.pad_token_id)
            new = y[:, x.input_ids.shape[1]:]
            for r, row in zip(b, new):
                ids = row.tolist()
                while ids and ids[-1] == tok.pad_token_id:
                    ids.pop()
                raw = tok.decode(ids, skip_special_tokens=False)
                m, an = FINAL_RE.search(raw), ANAL_RE.search(raw)
                f.write(json.dumps({"id": r["id"], "hop": hop(r), "question": r["question"], "gold": r["answer"],
                                    "aliases": r["answer_aliases"], "prompt_tokens": lens[r["id"]],
                                    "gen_tokens": len(ids), "final": m.group(1).strip() if m else None,
                                    "analysis": an.group(1).strip() if an else None, "raw": raw}) + "\n")
            f.flush()
            print(f"batch {bi + 1}/{len(batches)} bs={len(b)} L<={lens[b[-1]['id']]} new<={new.shape[1]} "
                  f"{time.time() - t1:.0f}s peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB", flush=True)


# ---------------------------------------------------------------- scoring (CPU)
PUNCT = set(string.punctuation)
DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")


def norm(s):
    # gpt-oss writes U+202F (narrow no-break space) and U+2011 (non-breaking hyphen): NFKC + dash map first (bug fix
    # 2026-12-10, logged in PREREG_MUSIQUE.md)
    s = unicodedata.normalize("NFKC", s).translate(DASHES).lower()
    s = "".join(" " if ch in PUNCT else ch for ch in s)  # punctuation -> space, so "K-League" == "K League" (fix 2)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(p, g):
    pt, gt = norm(p).split(), norm(g).split()
    c = sum((collections.Counter(pt) & collections.Counter(gt)).values())
    if not pt or not gt or c == 0:
        return float(pt == gt)
    pr, rc = c / len(pt), c / len(gt)
    return 2 * pr * rc / (pr + rc)


def contains(p, g):
    g = norm(g)
    return bool(g) and f" {g} " in f" {norm(p)} "


def correct(pred, golds):
    """A/B scoring (user ruling 2026-12-10): Contains, or the normalised prediction inside a gold as whole words."""
    if pred is None:
        return False, False
    c = any(contains(pred, g) for g in golds)
    p = norm(pred)
    inside = bool(p) and any(f" {p} " in f" {norm(g)} " for g in golds)
    return c or inside, (inside and not c)


def cmd_devset(a):
    rs = [json.loads(l) for l in open(os.path.join(HERE, a.out, "gen.jsonl"))]
    keep, drop = [], []
    for r in rs:
        golds = [r["gold"]] + r["aliases"]
        ok, only_inside = correct(r["final"], golds)
        (drop if only_inside else keep).append(r["id"])
    pre = a.prefix
    json.dump(sorted(keep), open(os.path.join(HERE, f"{pre}_ids.json"), "w"), indent=0)
    json.dump(sorted(drop), open(os.path.join(HERE, f"{pre}_dropped_ids.json" if pre != "dev" else "dropped_ids.json"), "w"), indent=0)
    print(f"{pre} {len(keep)}, dropped {len(drop)}")


def cmd_score(a):
    OUT = os.path.join(HERE, a.out)
    rs = [json.loads(l) for l in open(os.path.join(OUT, "gen.jsonl"))]
    for r in rs:
        golds = [r["gold"]] + r["aliases"]
        p = r["final"] or ""
        r["em"] = float(r["final"] is not None and any(norm(p) == norm(g) for g in golds))
        r["f1"] = max(f1(p, g) for g in golds) if r["final"] is not None else 0.0
        r["contains"] = float(r["final"] is not None and any(contains(p, g) for g in golds))
    json.dump([{k: r[k] for k in ("id", "hop", "em", "f1", "contains")} for r in rs],
              open(os.path.join(OUT, "scores.json"), "w"))
    n = len(rs)
    acc = sum(r["contains"] for r in rs) / n
    verdict = ("IN RANGE: MuSiQue stays" if 0.40 <= acc <= 0.75 else "OUT OF RANGE: report to user") \
        if a.out == "out_m0" and n == N_PILOT else f"descriptive ({n} items)"
    L = ["# Step 0 baseline: gpt-oss-120b on MuSiQue dev pilot", "",
         f"Items {n}. Contains {acc:.3f} -> **{verdict}** (pre-registered range 0.40-0.75).", "",
         "| group | n | Contains | EM | F1 | no final | median gen tokens |", "|---|---|---|---|---|---|---|"]
    groups = [("all", rs)] + [(h, [r for r in rs if r["hop"] == h]) for h in sorted({r["hop"] for r in rs})]
    for name, g in groups:
        k = len(g)
        L.append(f"| {name} | {k} | {sum(r['contains'] for r in g) / k:.3f} | {sum(r['em'] for r in g) / k:.3f} | "
                 f"{sum(r['f1'] for r in g) / k:.3f} | {sum(r['final'] is None for r in g)} | "
                 f"{sorted(r['gen_tokens'] for r in g)[k // 2]} |")
    pt = sorted(r["prompt_tokens"] for r in rs)
    L += ["", f"Prompt tokens: min {pt[0]}, median {pt[n // 2]}, max {pt[-1]}.", "",
          "Wrong by Contains but F1 >= 0.5 (possible scoring misses), first 15:", ""]
    for r in [r for r in rs if not r["contains"] and r["f1"] >= 0.5][:15]:
        L.append(f"- {r['question']} | gold {r['gold']!r} | pred {r['final']!r}")
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "sample_test", "gen", "score", "devset"])
    ap.add_argument("--ids", default="pilot_ids.json")
    ap.add_argument("--out", default="out_m0")
    ap.add_argument("--prefix", default="dev")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_new", type=int, default=2048)
    ap.add_argument("--max_bs", type=int, default=8)
    ap.add_argument("--budget", type=float, default=6e7)
    a = ap.parse_args()
    {"sample": cmd_sample, "sample_test": cmd_sample_test, "gen": cmd_gen, "score": cmd_score,
     "devset": cmd_devset}[a.cmd](a)
