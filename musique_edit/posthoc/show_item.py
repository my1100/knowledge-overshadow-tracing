import glob, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import m0_baseline as m0, m3_olmo_e2e as E, m8_olmo_combo as C8, m6_olmo_target as M6
ID = sys.argv[1]
x = {y["r"]["id"]: y for y in E.load_items()}[ID]; r = x["r"]
print("Q:", r["question"]); print("gold:", r["answer"], "aliases:", r.get("answer_aliases"))
print("decomposition:", json.dumps(r["question_decomposition"], ensure_ascii=False, indent=1))
print("draft:", x["g"]["final"]); print("cause:", x["cause"], "| c:", json.dumps(x["c"], ensure_ascii=False)[:1500])
print("a:", json.dumps(x["a"], ensure_ascii=False)[:600]); print("k5:", x["k5"])
for k, p in enumerate(r["paragraphs"]):
    print(f"\n[{k + 1}] {'SUP ' if p['is_supporting'] else ''}{p['title']}: {p['paragraph_text'][:500 if p['is_supporting'] else 120]}")
ld = lambda pat: {json.loads(l)["id"]: json.loads(l) for f in sorted(glob.glob(os.path.join(HERE, pat))) for l in open(f)}
S = C8.signals()[ID]; C = M6.stored()[ID]
z = C8.robust_z([u["r"] for u in S["units"]])
print("\nstage-1 outlier selection:")
cb = ld("out_combo/records*.jsonl")[ID]
for u, (d, w) in cb["sel"]["outlier"].items():
    u = int(u); print(f"  {d} unit {u} doc {S['units'][u]['doc'] + 1} z {z[u]:.1f} r {S['units'][u]['r']:.3f}: {C['classes'][u]['text'][:160]!r}")
for run in ("out_combo/records*.jsonl", "out_strength/records.part*.jsonl", "out_amprules/records.part*.jsonl", "out_global/records.part*.jsonl", "out_o2heads/records.part*.jsonl", "out_filter/records.part*.jsonl"):
    R = ld(run)[ID]
    print(f"\n{run.split('/')[0]}: plain {R['plain']['answer']!r}" + (f" subject {R.get('subject')!r}" if 'subject' in R else ""))
    for a, v in R["arms"].items():
        print(f"  {a}: {v['answer'][:90]!r}{' RIGHT' if m0.correct(v['answer'], [r['answer']] + list(r.get('answer_aliases') or []))[0] else ''}")
