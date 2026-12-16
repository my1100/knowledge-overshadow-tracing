"""Offline, out_global (B200): option 2 attention vs MLP arms at matched lambda; paired fixes and breaks."""
import glob, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import m0_baseline as m0
import m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
G = {json.loads(l)["id"]: json.loads(l) for f in glob.glob(os.path.join(HERE, "out_global/records.part*.jsonl")) for l in open(f)}
def right(it, a):
    return it["base_right"] if m0.norm(a) == m0.norm(it["g"]["final"]) else bool(m0.correct(a, [it["r"]["answer"]] + list(it["r"].get("answer_aliases") or []))[0])
fx = lambda a: {i for i, r in G.items() if not items[i]["base_right"] and right(items[i], r["arms"][a]["answer"])}
br = lambda a: {i for i, r in G.items() if items[i]["base_right"] and not right(items[i], r["arms"][a]["answer"])}
ch = lambda a: {i for i, r in G.items() if m0.norm(r["arms"][a]["answer"]) != m0.norm(items[i]["g"]["final"])}
print("| λ | arm | fixed | broken | fixed / broken | changed | fixes shared with attn | breaks shared with attn |\n|---|---|---|---|---|---|---|---|")
for l in ("0.1", "0.3", "1"):
    A = f"o2 l{l} attn"
    for v in ("attn", "mlp0", "mlp0.25"):
        a = f"o2 l{l} {v}"
        print(f"| {l} | {v} | {len(fx(a))} | {len(br(a))} | {len(fx(a)) / len(br(a)):.2f} | {len(ch(a))} | {len(fx(a) & fx(A))} | {len(br(a) & br(A))} |")
u = set().union(*[fx(f"o2 l{l} mlp{b}") for l in ("0.1", "0.3", "1") for b in ("0", "0.25")])
ua = set().union(*[fx(f"o2 l{l} attn") for l in ("0.1", "0.3", "1")])
print(f"\nunion of fixes: attention arms {len(ua)}, MLP arms {len(u)}, shared {len(u & ua)}, MLP-only {len(u - ua)}")
