"""Offline: item-level gates (skip the whole edit, or reject the edited answer) on all 254 items, gold-free signals only.
Option 2 λ1 attention (out_global) and the paragraph-level outlier rule (out_outlier, hard z3.5 unreq)."""
import collections, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import m0_baseline as m0, m3_olmo_e2e as E, m7_olmo_outlier as M7
items = {x["r"]["id"]: x for x in E.load_items()}
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
Gl, Oh, Ou = ld("out_global/records.part*.jsonl"), ld("out_o2heads/records.part*.jsonl"), ld("out_outlier/records.part*.jsonl")
ALL = [i for i in items if i in Gl and i in Ou]
RIGHT = [i for i in ALL if items[i]["base_right"]]; WRONG = [i for i in ALL if not items[i]["base_right"]]
P = print
golds = lambda i: [items[i]["r"]["answer"]] + list(items[i]["r"].get("answer_aliases") or [])
draft = lambda i: m0.norm(items[i]["g"]["final"])
def right(i, a):
    return items[i]["base_right"] if m0.norm(a) == draft(i) else bool(m0.correct(a, golds(i))[0])
ent = lambda i: Oh[i]["subject"].strip() if Oh[i]["subject_src"] == "selfq" else None
ptxt = lambda i, k: items[i]["r"]["paragraphs"][k]["title"] + " " + items[i]["r"]["paragraphs"][k]["paragraph_text"]
inc = lambda a, t: bool(a) and bool(m0.norm(a)) and m0.norm(a) in m0.norm(t)
def score(name, ans, accept):
    """ans(i) = edited answer; accept(i) = gate lets the edit through (else the draft stands)."""
    fx = sum(accept(i) and right(i, ans(i)) for i in WRONG)
    ch = sum(accept(i) and m0.norm(ans(i)) != draft(i) and not right(i, ans(i)) for i in WRONG)
    br = sum(accept(i) and not right(i, ans(i)) for i in RIGHT)
    P(f"| {name} | {sum(accept(i) for i in RIGHT)} / {sum(accept(i) for i in WRONG)} | {fx} | {ch} | {br} | {fx - br:+d} |")
HDR = "| gate | edits let through: right / wrong items | fixed (of 128) | changed, still wrong | broken (of 126) | net |\n|---|---|---|---|---|---|"
def auc(f, pos=WRONG, neg=RIGHT):
    a, b = np.array([f(i) for i in pos], float), np.array([f(i) for i in neg], float)
    return float(np.mean([(x > b).mean() + 0.5 * (x == b).mean() for x in a]))

P("## A. Option 2, λ 1, attention (all 254 items)\n")
a1 = lambda i: Gl[i]["arms"]["o2 l1 attn"]["answer"]
an = lambda i, k: m0.norm(Gl[i]["arms"][k]["answer"])
pm = lambda i: Gl[i]["stats"]["o2 l1"]["para_mean"]
top = lambda i: int(np.argmin(pm(i)))                       # most suppressed paragraph
P(HDR)
score("none", a1, lambda i: True)
score("edited answer is short (<= 8 words)", a1, lambda i: len(m0.norm(a1(i)).split()) <= 8)
score("same answer at λ 0.3 and λ 1", a1, lambda i: an(i, "o2 l0.3 attn") == an(i, "o2 l1 attn"))
score("same answer at λ 0.1, 0.3 and 1", a1, lambda i: an(i, "o2 l0.1 attn") == an(i, "o2 l0.3 attn") == an(i, "o2 l1 attn"))
score("attention and MLP (0.25) edits agree at λ 1", a1, lambda i: an(i, "o2 l1 attn") == an(i, "o2 l1 mlp0.25"))
score("all heads and 64 heads agree at λ 1", a1, lambda i: m0.norm(Oh[i]["arms"]["o2 l1 | all heads"]["answer"]) == m0.norm(Oh[i]["arms"]["o2 l1 | 64 heads"]["answer"]))
score("skip if the most suppressed paragraph contains the named entity", a1, lambda i: not inc(ent(i), ptxt(i, top(i))))
score("skip if it contains the named entity and the draft answer", a1, lambda i: not (inc(ent(i), ptxt(i, top(i))) and inc(items[i]["g"]["final"], ptxt(i, top(i)))))
score("skip if the draft answer's paragraph(s) contain the named entity", a1, lambda i: not any(inc(ent(i), ptxt(i, k)) and inc(items[i]["g"]["final"], ptxt(i, k)) for k in range(len(items[i]["r"]["paragraphs"]))))
score("skip if the draft answer is in the most suppressed paragraph", a1, lambda i: not inc(items[i]["g"]["final"], ptxt(i, top(i))))
P("\nSignal strength as a gate (AUC for telling wrong items from right ones; 0.5 = no information):\n")
feats = {"mean α over the prompt (lower = more suppression)": lambda i: -Gl[i]["stats"]["o2 l1"]["mean"],
         "strongest paragraph suppression (1 - min paragraph mean α)": lambda i: 1 - min(pm(i)),
         "tokens edited (λ 0.3)": lambda i: Oh[i]["n_edited_tokens"] if not isinstance(Oh[i]["n_edited_tokens"], dict) else list(Oh[i]["n_edited_tokens"].values())[0],
         "concentration: share of suppression in one paragraph": lambda i: (lambda v: v.max() / max(v.sum(), 1e-9))(1 - np.array(pm(i))),
         "prompt length (tokens)": lambda i: Gl[i]["T"],
         "largest paragraph reliance (o3, nats)": lambda i: max(Gl[i]["reliance"])}
for k, f in feats.items():
    P(f"- {k}: AUC {auc(f):.2f}")

P("\n## B. Paragraph-level outlier rule (hard z3.5 unreq; all 254 items)\n")
ARM = "hard z3.5 unreq"
ao = lambda i: Ou[i]["arms"][ARM]["answer"]
def OE(i):
    r = Ou[i]
    return M7.select(r["r"], r["z"], r["req"], 3.5, True)
P(HDR)
edited = lambda i: bool(OE(i)[0] or OE(i)[1])
score("none", ao, lambda i: True)
score("edited answer is short (<= 8 words)", ao, lambda i: len(m0.norm(ao(i)).split()) <= 8)
score("skip if a suppressed paragraph contains the named entity", ao, lambda i: not any(inc(ent(i), ptxt(i, k)) for k in OE(i)[0]))
score("skip if a suppressed paragraph contains the named entity and the draft", ao, lambda i: not any(inc(ent(i), ptxt(i, k)) and inc(items[i]["g"]["final"], ptxt(i, k)) for k in OE(i)[0]))
score("skip if the draft answer's paragraph(s) contain the named entity", ao, lambda i: not any(inc(ent(i), ptxt(i, k)) and inc(items[i]["g"]["final"], ptxt(i, k)) for k in range(len(items[i]["r"]["paragraphs"]))))
score("skip if a suppressed paragraph contains the draft answer", ao, lambda i: not any(inc(items[i]["g"]["final"], ptxt(i, k)) for k in OE(i)[0]))
score("same answer as option 2 λ 1", ao, lambda i: m0.norm(ao(i)) == an(i, "o2 l1 attn"))
P("\nOutlier presence and strength (AUC, wrong vs right):\n")
P(f"- prompts with any outlier paragraph: right {sum(edited(i) for i in RIGHT)}/{len(RIGHT)}, wrong {sum(edited(i) for i in WRONG)}/{len(WRONG)}")
P(f"- prompts with a suppressed paragraph: right {sum(bool(OE(i)[0]) for i in RIGHT)}, wrong {sum(bool(OE(i)[0]) for i in WRONG)}; with an amplified one: right {sum(bool(OE(i)[1]) for i in RIGHT)}, wrong {sum(bool(OE(i)[1]) for i in WRONG)}")
P(f"- largest z: AUC {auc(lambda i: max(Ou[i]['z'])):.2f}; most negative z: AUC {auc(lambda i: -min(Ou[i]['z'])):.2f}; largest r: AUC {auc(lambda i: max(Ou[i]['r'])):.2f}")
P("\nWhat the suppressed paragraph is (prompts with one):\n")
P("| items | prompts | it is a supporting paragraph | contains the draft answer | contains the named entity | contains both |\n|---|---|---|---|---|---|")
for name, ii in (("right", RIGHT), ("wrong", WRONG)):
    xs = [(i, k) for i in ii for k in OE(i)[0][:1]]
    P(f"| {name} | {len(xs)} | {sum(items[i]['r']['paragraphs'][k]['is_supporting'] for i, k in xs)} | {sum(inc(items[i]['g']['final'], ptxt(i, k)) for i, k in xs)} | "
      f"{sum(inc(ent(i), ptxt(i, k)) for i, k in xs)} | {sum(inc(ent(i), ptxt(i, k)) and inc(items[i]['g']['final'], ptxt(i, k)) for i, k in xs)} |")
P("\n## C. The named entity as an item-level signal (all 254)\n")
P("| items | n | entity found | entity = draft answer | draft's paragraph contains the entity | entity appears in the question |\n|---|---|---|---|---|---|")
for name, ii in (("right", RIGHT), ("wrong", WRONG)):
    P(f"| {name} | {len(ii)} | {sum(bool(ent(i)) for i in ii)} | {sum(bool(ent(i)) and m0.norm(ent(i)) == draft(i) for i in ii)} | "
      f"{sum(any(inc(ent(i), ptxt(i, k)) and inc(items[i]['g']['final'], ptxt(i, k)) for k in range(len(items[i]['r']['paragraphs']))) for i in ii)} | "
      f"{sum(inc(ent(i), items[i]['r']['question']) for i in ii)} |")

P("\n## D. Fragility under a mild edit, and an oracle upper bound for a relevance gate\n")
chg = lambda i, k: an(i, k) != draft(i)
for k in ("o2 l0.1 attn", "o2 l0.1 mlp0.25", "o3 t2 attn", "o2 l0.3 attn", "o2 l1 attn"):
    P(f"- answer changes under {k}: right {sum(chg(i, k) for i in RIGHT)}/{len(RIGHT)}, wrong {sum(chg(i, k) for i in WRONG)}/{len(WRONG)}")
nch = lambda i: sum(chg(i, k) for k in Gl[i]["arms"])
P(f"- number of the 18 stored global arms that change the answer: AUC {auc(nch):.2f}; median right {np.median([nch(i) for i in RIGHT]):.0f}, wrong {np.median([nch(i) for i in WRONG]):.0f}")
P("\n" + HDR)
sup = lambda i, k: items[i]["r"]["paragraphs"][k]["is_supporting"]
score("option 2 λ1: edit only if a mild edit (λ 0.1) already changes the answer", a1, lambda i: chg(i, "o2 l0.1 attn"))
score("option 2 λ1: edit only if >= 9 of 18 arms change the answer", a1, lambda i: nch(i) >= 9)
score("option 2 λ1, ORACLE: skip if the most suppressed paragraph is supporting", a1, lambda i: not sup(i, top(i)))
score("outlier, ORACLE: skip if a suppressed paragraph is supporting", ao, lambda i: not any(sup(i, k) for k in OE(i)[0]))
score("outlier, ORACLE: skip if suppressed is supporting or an amplified one is not", ao, lambda i: not any(sup(i, k) for k in OE(i)[0]) and all(sup(i, k) for k in OE(i)[1]))
P(f"\nOption 2 λ1: the most suppressed paragraph is supporting on {sum(sup(i, top(i)) for i in RIGHT)}/{len(RIGHT)} right and {sum(sup(i, top(i)) for i in WRONG)}/{len(WRONG)} wrong items.")
