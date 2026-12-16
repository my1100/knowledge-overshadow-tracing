import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import m8_olmo_combo as C8
import m3_olmo_e2e as E
items = {x["r"]["id"]: x for x in E.load_items()}
R = {json.loads(l)["id"]: json.loads(l) for f in glob.glob(os.path.join(HERE, "out_combo/records*.jsonl")) for l in open(f)}
S = C8.signals()
n = [len(r["sel"]["outlier"]) for r in R.values()]
d = [sum(v[0] == "down" for v in r["sel"]["outlier"].values()) for r in R.values()]
u = [sum(v[0] == "up" for v in r["sel"]["outlier"].values()) for r in R.values()]
nu = [len(S[i]["units"]) for i in R]
print(f"outlier rule, 128 wrong: clauses per item mean {np.mean(n):.2f}, median {np.median(n):.0f}, max {max(n)}; suppressed mean {np.mean(d):.2f}, amplified mean {np.mean(u):.2f}; "
      f"clauses per prompt mean {np.mean(nu):.0f}; share edited {np.sum(n) / np.sum(nu):.2%}")
O = {json.loads(l)["id"]: json.loads(l) for f in glob.glob(os.path.join(HERE, "out_o2heads/records.part*.jsonl")) for l in open(f)}
t = [O[i]["n_edited_tokens"] for i in R]
T = [O[i]["T"] for i in R]
print(f"option 2 (any α < 1), 128 wrong: tokens per item mean {np.mean(t):.0f}, median {np.median(t):.0f}; prompt tokens mean {np.mean(T):.0f}")
