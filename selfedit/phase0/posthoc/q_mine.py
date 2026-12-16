import csv, json, re, sys, collections
import numpy as np
sys.path.insert(0, ".")
from common import normalize, alias_match
csv.field_size_limit(10**8)
rows = list(csv.DictReader(open("data_context/popQA.tsv"), delimiter="\t"))
print(len(rows), collections.Counter(r["prop"] for r in rows))
by = collections.defaultdict(list)
for r in rows: by[r["prop"]].append(r)
hits = []
for prop, rs in by.items():
    names = {}
    for c in rs:
        n = normalize(c["subj"])
        if len(n) >= 3: names.setdefault(n, []).append(c)
    for r in rs:
        nr = normalize(r["subj"]); words = nr.split()
        al = json.loads(r["possible_answers"])
        for i in range(len(words)):
            for j in range(i + 1, len(words) + 1):
                sub = " ".join(words[i:j])
                if sub == nr or sub not in names: continue
                for c in names[sub]:
                    ratio = np.log10(max(1, int(c["s_pop"])) / max(1, int(r["s_pop"])))
                    cal = json.loads(c["possible_answers"])
                    if ratio < 1.0 or any(alias_match(a, al) for a in cal) or any(alias_match(a, cal) for a in al): continue
                    hits.append((prop, r["subj"], c["subj"], round(ratio, 2), r["obj"], c["obj"], r["question"]))
print(len(hits), collections.Counter(h[0] for h in hits))
import random; random.seed(0)
for h in random.sample(hits, 30): print(h)
