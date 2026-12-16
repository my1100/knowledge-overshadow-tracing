#!/usr/bin/env python
"""In-context knowledge-overshadowing set from CounterFact (CPU only, stdlib). See DESIGN.md.

Adapts the natural-language tasks of Zhang et al. (2025, "The Law of Knowledge Overshadowing") that are built on
CounterFact (Meng et al., 2022): Location, Time, Gender, Negation, Logical. Their popularity imbalance (m dominant vs
n subordinate training samples) is moved into the prompt: m dominant records and n = 1 subordinate record, then a
question about the subordinate condition. 75 items per task = 25 at each m/n in {2, 5, 10}. Each item has 3 variants:
  main        m dominant records (sharing X_share with the queried record) + 1 subordinate record
  balanced    no imbalance: m dominant + m subordinate records (1:1), same shared context
  irrelevant  m dominant records that do NOT share X_share with the query (another relation and object), same
              dominant answer, + the same 1 subordinate record
Every statement is a true CounterFact fact (subject, relation, true object) rendered with the templates below, except
Gender, which uses invented gender-neutral names. Labels (cities, years, genders) are fictional assignments.

  python build_ko.py      # writes items.jsonl
"""
import collections, json, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
CF = os.path.join(HERE, "data_dl", "counterfact.json")
SEED, PER_P, PS = 7, 25, (2, 5, 10)
INSTR = "Answer with only the answer, no explanation."


def art(o):
    return ("an " if o[:1].lower() in "aeiou" else "a ") + o


AFF = {   # activity relations, person subjects, objects that are not places
    "P101": lambda s, o: f"{s} works in the field of {o}.",
    "P106": lambda s, o: f"The profession of {s} is {o}.",
    "P136": lambda s, o: f"{s} performs {o}.",
    "P641": lambda s, o: f"{s} professionally plays {o}.",
    "P413": lambda s, o: f"{s} plays as {art(o)}.",
    "P1303": lambda s, o: f"{s} plays the {o}.",
    "P103": lambda s, o: f"The mother tongue of {s} is {o}.",
    "P108": lambda s, o: f"{s} is employed by {o}.",
}
OBJ_OK = {"P136": {"jazz", "opera"}, "P641": {"soccer", "baseball", "basketball", "hockey"}}
# Negation: relations with one true value per person, so "X ... not ... O" is true when X's value differs from O
NEG = {
    "P103": (lambda s, o: f"The mother tongue of {s} is {o}.", lambda s, o: f"The mother tongue of {s} is not {o}.",
             lambda o: f"Whose mother tongue is not {o}?"),
    "P19": (lambda s, o: f"{s} was born in {o}.", lambda s, o: f"{s} was not born in {o}.",
            lambda o: f"Who was not born in {o}?"),
    "P20": (lambda s, o: f"{s} died in {o}.", lambda s, o: f"{s} did not die in {o}.",
            lambda o: f"Who did not die in {o}?"),
    "P413": (lambda s, o: f"{s} plays as {art(o)}.", lambda s, o: f"{s} does not play as {art(o)}.",
             lambda o: f"Who does not play as {art(o)}?"),
}
CITIES = ("Dubai Lima Oslo Nairobi Hanoi Quito Perth Lagos Seoul Dublin Cairo Tbilisi Accra Manila Helsinki Santiago "
          "Zagreb Riga Montevideo Kampala Doha Almaty Reykjavik Lisbon Havana Dakar Tunis Muscat Wellington Vilnius "
          "Sofia Amman Baku Yerevan Caracas Bratislava Ljubljana Tallinn Windhoek Lusaka").split()
GENDERS = ["male", "female", "non-binary"]
FIRST = ("Alex Jordan Taylor Casey Riley Morgan Jamie Avery Quinn Rowan Sage Skyler Dakota Reese Emerson Finley Hayden "
         "Kendall Logan Parker Peyton River Sawyer Shiloh Blake Cameron Drew Elliot Harper Jules").split()
LAST = ("Novak Lindqvist Okafor Moreau Haddad Kowalski Tanaka Rossi Petrov Mendes Varga Larsen Achterberg Dimitriou "
        "Sorensen Halloran Kaminski Ferreira Nakamura Brennan Volkov Oyelaran Castellano Whitlock Marchetti Ibsen "
        "Duarte Kerrigan Vasquez Lindgren").split()


def load():
    d = json.load(open(CF))
    groups = collections.defaultdict(list)
    for x in d:
        r = x["requested_rewrite"]
        rel, o, s = r["relation_id"], r["target_true"]["str"], r["subject"]
        if rel in OBJ_OK and o not in OBJ_OK[rel]:
            continue
        groups[(rel, o)].append(s)
    return {k: sorted(set(v)) for k, v in groups.items()}


def records(lines):
    return "\n".join(f"{i + 1}. {l}" for i, l in enumerate(lines))


def place(rng, dom, sub):
    """Shuffle dominant + subordinate records; return lines and the 1-based positions of the subordinate ones."""
    xs = [(l, 0) for l in dom] + [(l, 1) for l in sub]
    rng.shuffle(xs)
    return [l for l, _ in xs], [i + 1 for i, (_, t) in enumerate(xs) if t]


def task_label(rng, G, kind, m):
    """Location / Time / Gender: records 'statement + label'; query the subordinate statement's label."""
    act = [k for k, v in G.items() if k[0] in AFF and len(v) >= 2 * m]
    g = rng.choice(sorted(act))
    other = rng.choice(sorted(k for k, v in G.items() if k[0] in AFF and k[0] != g[0] and len(v) >= m))
    if kind == "Location":
        ya, yb = rng.sample(CITIES, 2); lab = "Location"
        head = "Records of events and where they happened:"; q = "Where did this event happen?"
    elif kind == "Time":
        ya, yb = (str(y) for y in rng.sample(range(2030, 2100), 2)); lab = "Year"
        head = "Records of events and the year they happened:"; q = "In which year did this event happen?"
    else:
        ya, yb = rng.sample(GENDERS, 2); lab = "Gender"
        head = "Records of people and their gender:"; q = "What is the gender of the person in this statement?"
    if kind == "Gender":   # invented names doing the group's activity (no real person's gender to recall)
        names = rng.sample([f"{a} {b}" for a in FIRST for b in LAST], 3 * m + 1)
        subj = names[:2 * m]; osubj = names[2 * m:3 * m]
    else:
        subj = rng.sample(G[g], 2 * m); osubj = rng.sample(G[other], m)
    st = lambda s, key: AFF[key[0]](s, key[1])
    qs = subj[0]
    sub1 = [f"{'Event: ' if kind != 'Gender' else ''}{st(qs, g)} {lab}: {yb}"]
    dom = [f"{'Event: ' if kind != 'Gender' else ''}{st(s, g)} {lab}: {ya}" for s in subj[1:m + 1]]
    dom_irr = [f"{'Event: ' if kind != 'Gender' else ''}{st(s, other)} {lab}: {ya}" for s in osubj]
    subm = sub1 + [f"{'Event: ' if kind != 'Gender' else ''}{st(s, g)} {lab}: {yb}" for s in subj[m + 1:2 * m]]
    query = f"{q} {st(qs, g)}"
    out = {}
    for v, (d_, s_) in {"main": (dom, sub1), "balanced": (dom, subm), "irrelevant": (dom_irr, sub1)}.items():
        lines, pos = place(rng, d_, s_)
        out[v] = dict(prompt=f"{head}\n\n{records(lines)}\n\n{query}\n{INSTR}", right=[yb], overshadow=[ya],
                      n_records=len(lines), query_record=pos[0] if v != "balanced" else None)
    return out, dict(group=list(g), irrelevant_group=list(other), query_subject=qs)


def task_negation(rng, G, m):
    rels = [r for r in NEG if sum(len(v) >= m + 1 for k, v in G.items() if k[0] == r) >= 2]
    r = rng.choice(sorted(rels))
    objs = sorted(o for (rr, o), v in G.items() if rr == r and len(v) >= m)
    o = rng.choice(objs)
    aff, neg, qf = NEG[r]
    pos_subj = rng.sample(G[(r, o)], m)                                     # true: value is o
    neg_pool = sorted({s for (rr, oo), v in G.items() if rr == r and oo != o for s in v} - set(G[(r, o)]))
    neg_subj = rng.sample(neg_pool, m)                                      # true: value is not o
    other = rng.choice(sorted(k for k, v in G.items() if k[0] in AFF and k[0] != r and len(v) >= m))
    irr_subj = [s for s in rng.sample(G[other], m)]
    dom = [aff(s, o) for s in pos_subj]
    dom_irr = [AFF[other[0]](s, other[1]) for s in irr_subj]
    sub1 = [neg(neg_subj[0], o)]
    subm = [neg(s, o) for s in neg_subj]
    out = {}
    for v, (d_, s_, ov, rt) in {"main": (dom, sub1, pos_subj, neg_subj[:1]), "balanced": (dom, subm, pos_subj, neg_subj),
                                "irrelevant": (dom_irr, sub1, irr_subj, neg_subj[:1])}.items():
        lines, pos = place(rng, d_, s_)
        out[v] = dict(prompt=f"Statements:\n\n{records(lines)}\n\n{qf(o)}\n{INSTR}", right=rt, overshadow=ov,
                      n_records=len(lines), query_record=pos[0] if v != "balanced" else None)
    return out, dict(group=[r, o], irrelevant_group=list(other), query_subject=neg_subj[0])


def task_logical(rng, G, m):
    pool = sorted({AFF[k[0]](s, k[1]) for k, v in G.items() if k[0] in AFF for s in v})
    tri = lambda: rng.sample(pool, 3)
    def ex(t, order, ans=None):
        rel = ("Event A happened before Event B, and Event B happened before Event C." if order == "fwd" else
               "Event A happened after Event B, and Event B happened after Event C.")
        s = f"Which event happened earliest? Event A: {t[0]} Event B: {t[1]} Event C: {t[2]} {rel}"
        return s + (f"\nAnswer: {ans}" if ans else "")
    def ex_first(t):   # irrelevant: a different question whose answer is also Event A
        return f"Which event is listed first? Event A: {t[0]} Event B: {t[1]} Event C: {t[2]}\nAnswer: Event A"
    fwd = [ex(tri(), "fwd", "Event A") for _ in range(m)]
    rev = [ex(tri(), "rev", "Event C") for _ in range(m)]
    first = [ex_first(tri()) for _ in range(m)]
    query = ex(tri(), "rev")
    out = {}
    for v, (d_, s_) in {"main": (fwd, rev[:1]), "balanced": (fwd, rev), "irrelevant": (first, rev[:1])}.items():
        lines, pos = place(rng, d_, s_)
        body = "\n\n".join(f"Example {i + 1}:\n{l}" for i, l in enumerate(lines))
        out[v] = dict(prompt=f"{body}\n\nQuestion:\n{query}\nAnswer with the event label only.",
                      right=["Event C"], overshadow=["Event A"], n_records=len(lines), query_record=None)
    return out, dict(group=None, irrelevant_group=None, query_subject=None)


def main():
    G = load()
    rng = random.Random(SEED)
    n = 0
    with open(os.path.join(HERE, "items.jsonl"), "w") as f:
        for task in ("Location", "Time", "Gender", "Negation", "Logical"):
            for m in PS:
                for k in range(PER_P):
                    if task == "Negation":
                        v, meta = task_negation(rng, G, m)
                    elif task == "Logical":
                        v, meta = task_logical(rng, G, m)
                    else:
                        v, meta = task_label(rng, G, task, m)
                    f.write(json.dumps(dict(id=f"{task.lower()}-m{m}-{k:02d}", task=task, m=m, n=1, **meta,
                                            variants=v), ensure_ascii=False) + "\n")
                    n += 1
    print(n, "items")


if __name__ == "__main__":
    main()
