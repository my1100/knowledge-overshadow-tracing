"""K5 judge for the OLMo MuSiQue cause-label review sheet (PREREG_MUSIQUE.md, "K5 review of the cause labels",
pre-registered 2026-12-12 before any judge call). OpenRouter, the user's key in ~/.config/openrouter/key (never printed).

  python m2_judge.py run [--limit N]   # judge calls (resumes; stops before the running cost would pass the budget)
  python m2_judge.py report            # K5 section -> out_m0_olmo/cause_report.md, final labels -> labels_final.jsonl
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m1_olmo_cause as M      # noqa: E402

OUT = M.OUT
MODEL = "openai/gpt-6.3-astra"
BUDGET = 4.50
URL = "https://openrouter.ai/api/v1/chat/completions"
PROMPT = """You are checking labels in a multi-hop question-answering benchmark (MuSiQue). The benchmark composes each question from a chain of simpler sub-questions; the chain and the paragraphs that support it are given below.

Question: {question}

Intended chain (sub-question = answer):
{chain}

Supporting paragraphs:
{paras}

Benchmark gold answer: {gold}
Accepted aliases: {aliases}

A model answered: {answer}

Judge three things:
1. gold_valid: is the gold answer a correct answer to the question, given the supporting paragraphs and the intended chain? ("yes", "no" or "unclear")
2. question_ok: is the question well formed, with one intended reading? ("yes" or "no")
3. answer_acceptable: is the model's answer an acceptable answer to the question: the gold, a paraphrase or different granularity of it that a careful grader would accept, or a different but also correct answer? ("yes", "no" or "partial")

Reply with only a JSON object: {{"gold_valid": "...", "question_ok": "...", "answer_acceptable": "...", "reason": "one or two sentences"}}"""


def sheet():
    """The review-sheet items (wrong; strict or loose overshadowing, or near-miss flag), minus user overrides."""
    ov = json.load(open(os.path.join(OUT, "k5_overrides.json")))
    rows = {r["id"]: (r, g, a) for r, g, a in M.load_dev()}
    C = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(OUT, "cause.jsonl"))}
    out = []
    for i, c in C.items():
        r, g, a = rows[i]
        lab, loose = M.label(a, c)
        if lab == "right":
            continue
        if lab == "overshadowing by a distractor" or loose or a["near"]:
            out.append({"r": r, "g": g, "a": a, "c": c, "label": lab, "loose": bool(loose), "override": ov.get(i)})
    return out, ov


def prompt(x):
    r = x["r"]
    chain = "\n".join(f"- {h['question']} = {h['answer']}" for h in r["question_decomposition"])
    paras = "\n\n".join(f"{p['title']}: {p['paragraph_text']}" for p in r["paragraphs"] if p["is_supporting"])
    return PROMPT.format(question=r["question"], chain=chain, paras=paras, gold=r["answer"],
                         aliases=", ".join(r.get("answer_aliases") or []) or "(none)", answer=x["g"]["final"])


def call(key, text):
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}], "reasoning": {"effort": "low"},
            "max_tokens": 1500, "response_format": {"type": "json_object"}, "seed": 0, "usage": {"include": True}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(10 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {e.code}: {msg}") from None
        except urllib.error.URLError:
            if attempt < 3:
                time.sleep(10 * (attempt + 1))
                continue
            raise


def parse(content):
    s = (content or "").strip()
    if s.startswith("```"):
        s = s.strip("`").split("\n", 1)[-1]
    try:
        j = json.loads(s[s.index("{"): s.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        return None
    return {k: str(j.get(k, "")).strip().lower() if k != "reason" else str(j.get(k, "")) for k in
            ("gold_valid", "question_ok", "answer_acceptable", "reason")}


def cmd_run(a):
    key = open(os.path.expanduser("~/.config/openrouter/key")).read().strip()
    items, _ = sheet()
    items = [x for x in items if not x["override"]]
    out = os.path.join(OUT, "judge.jsonl")
    done = [json.loads(l) for l in open(out)] if os.path.exists(out) else []
    seen = {d["id"] for d in done}
    spent = sum(d.get("cost") or 0.0 for d in done)
    todo = [x for x in items if x["r"]["id"] not in seen][: a.limit or None]
    print(f"[judge] {len(items)} items, {len(done)} done (${spent:.3f}), {len(todo)} to do", flush=True)
    per = spent / len(done) if done else None
    with open(out, "a") as f:
        for x in todo:
            if per is not None and spent + 2 * per > BUDGET:
                print(f"[judge] stop: spent ${spent:.3f}, next item could pass ${BUDGET}", flush=True)
                break
            res = call(key, prompt(x))
            msg = res["choices"][0]["message"]
            u = res.get("usage") or {}
            cost = u.get("cost")
            rec = {"id": x["r"]["id"], "model": res.get("model"), "verdict": parse(msg.get("content")),
                   "content": msg.get("content"), "cost": cost, "prompt_tokens": u.get("prompt_tokens"),
                   "completion_tokens": u.get("completion_tokens")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done.append(rec)
            spent += cost or 0.0
            per = spent / len(done)
            v = rec["verdict"] or {}
            print(f"  {x['r']['id']} gold_valid={v.get('gold_valid')} question_ok={v.get('question_ok')} "
                  f"acceptable={v.get('answer_acceptable')} ${cost} (total ${spent:.3f})", flush=True)
    print(f"[judge] done {len(done)}/{len(items)}; spent ${spent:.3f}; projected for all ${per * len(items) if per else 0:.2f}")


def k5(v):
    if v is None:
        return "unparsed"
    if v["answer_acceptable"] == "yes":
        return "scoring artefact"
    if v["gold_valid"] == "no" or v["question_ok"] == "no":
        return "bad gold"
    return "stands"


def cmd_report(a):
    items, ov = sheet()
    J = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(OUT, "judge.jsonl"))}
    strict = "overshadowing by a distractor"
    L = ["\n## K5 review (judge: %s via OpenRouter; user overrides first)\n" % MODEL]
    P = L.append
    from collections import Counter
    res = []
    for x in items:
        i = x["r"]["id"]
        if x["override"]:
            k, v = x["override"]["label"], None
        elif i in J:
            v = J[i]["verdict"]
            k = k5(v)
        else:
            k, v = "not judged", None
        res.append((x, k, v))
    c = Counter((("strict" if x["label"] == strict else "loose" if x["loose"] else "near-miss flag"), k) for x, k, v in res)
    P("| sheet group | stands | scoring artefact | bad gold | unparsed / not judged |\n|---|---|---|---|---|")
    for g in ("strict", "loose", "near-miss flag"):
        P(f"| {g} | {c[(g, 'stands')]} | {c[(g, 'scoring artefact')]} | {c[(g, 'bad gold')]} | "
          f"{c[(g, 'unparsed')] + c[(g, 'not judged')]} |")
    cost = sum(j.get("cost") or 0 for j in J.values())
    P(f"\nJudge calls {len(J)}, cost ${cost:.3f}. Partial or unclear verdicts (label stands): "
      f"{sum(1 for x, k, v in res if v and (v['answer_acceptable'] == 'partial' or v['gold_valid'] == 'unclear'))}.\n")
    conf = [(x, v) for x, k, v in res if x["label"] == strict and k == "stands"]
    P(f"**Confirmed overshadowing cases: {len(conf)}** "
      f"({len({x['r']['id'].split('__')[1].split('_')[-1] for x, v in conf})} final-hop families).\n")
    P("| question | gold | OLMo's answer | competitor paragraph(s) | judge reason |\n|---|---|---|---|---|")
    for x, v in conf:
        P(f"| {x['r']['question'][:80]} | {x['r']['answer'][:24]} | {x['g']['final'][:24]} | "
          f"{'; '.join(x['c'].get('borrowed_titles', []))[:36]} | {(v or {}).get('reason', '')[:110]} |")
    P("\n### Items whose label changed\n\n| sheet group | question | gold | answer | K5 | reason |\n|---|---|---|---|---|---|")
    for x, k, v in res:
        if k in ("scoring artefact", "bad gold"):
            g = "strict" if x["label"] == strict else "loose" if x["loose"] else "near-miss"
            P(f"| {g} | {x['r']['question'][:70]} | {x['r']['answer'][:22]} | {x['g']['final'][:22]} | {k} | "
              f"{(v or {}).get('reason', x['override'] and x['override'].get('note', ''))[:100]} |")
    with open(os.path.join(OUT, "cause_report.md"), "a") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(OUT, "labels_final.jsonl"), "w") as f:
        for x, k, v in res:
            f.write(json.dumps({"id": x["r"]["id"], "label": x["label"], "loose": x["loose"], "k5": k,
                                "verdict": v}, ensure_ascii=False) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--limit", type=int, default=0)
    sp.add_parser("report")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
